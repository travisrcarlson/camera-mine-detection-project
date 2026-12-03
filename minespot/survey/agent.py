"""The survey agent: an OpenAI model that prepares one flight's register through tools, inside the rules.

Built like P6's and 7e's agents: OpenAI tool calling through the openai library, no framework,
strict function tools, a step limit and a fallback. The model reads the flight record and the
flags, looks up the rules, logs a register entry per flag (many at once with ``log_entries``), checks
its proposal against the coded veto and submits; a vetoed submission goes back to it with the
violations. If no proposal passes within ``max_steps`` model calls, every flag goes out at the floor
and the flight is marked for the team leader. A model call that fails for a passing reason (a rate
limit, a timeout, a server error) is retried after a wait; any other failure (a wrong key, no access
to the model, a rejected request), or one that persists, raises ``AgentAPIError``, so the run is not
saved as if the agent had run and the notebook can be run again. Requests use the Responses API
with ``store=False``, as 7e's did, and carry the model's encrypted reasoning between calls when a
reasoning effort is set.
"""
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from minespot.survey.register import fallback_proposal
from minespot.survey.rules import (EVIDENCE_CLASS, PRIORITIES, STATUSES, Flight, bar_conditions, check_proposal,
                                   condition_status, floor)

PROMPT_FILE = Path(__file__).with_name("system_prompt.md")
MAX_STEPS = 12
MAX_OUTPUT_TOKENS = 16000
WAITS = (5, 15, 45, 90)                    # seconds before each retry of a failed model call
RULE_TOPICS = ("evidence", "decisions", "records", "priority", "conditions", "model_card", "wording", "grouping")
_EVIDENCE_CHOICES = [EVIDENCE_CLASS, "direct, verified"]


class AgentAPIError(RuntimeError):
    """A model call that cannot succeed, or that kept failing after the retries."""


def _status(exc):
    status = getattr(exc, "status_code", None)
    return status if status is not None else getattr(getattr(exc, "response", None), "status_code", None)


def _passing(exc) -> bool:
    """Whether a failed call is worth retrying: rate limits, timeouts, conflicts, server errors, lost connections."""
    status = _status(exc)
    if status is not None:
        return status in (408, 409, 429) or status >= 500
    return isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__name__ in (
        "APIConnectionError", "APITimeoutError", "Timeout", "ReadTimeout", "ConnectTimeout")


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass
class Turn:
    text: str
    tool_calls: list
    usage: dict
    items: list = field(default_factory=list)          # the raw output items, sent back on the next call


def _as_dict(item):
    if isinstance(item, dict):
        return item
    return item.model_dump(mode="json", exclude_none=True)


def _usage(u) -> dict:
    u = _as_dict(u) if u is not None else {}
    return {"input_tokens": u.get("input_tokens") or 0, "output_tokens": u.get("output_tokens") or 0,
            "cached_tokens": (u.get("input_tokens_details") or {}).get("cached_tokens") or 0,
            "reasoning_tokens": (u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0}


class OpenAIClient:
    """The LLMClient for OpenAI's Responses API. The key comes from OPENAI_API_KEY unless given."""

    def __init__(self, model: str, api_key: str | None = None, reasoning_effort: str | None = "medium",
                 max_output_tokens: int = MAX_OUTPUT_TOKENS, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
        self.client, self.model = client, model
        self.reasoning_effort, self.max_output_tokens = reasoning_effort, max_output_tokens

    def respond(self, messages: list, tools: list, instructions: str | None = None) -> Turn:
        request = {"model": self.model, "instructions": instructions, "input": messages, "tools": tools,
                   "store": False, "max_output_tokens": self.max_output_tokens}
        if self.reasoning_effort:
            request["reasoning"] = {"effort": self.reasoning_effort}
            request["include"] = ["reasoning.encrypted_content"]
        response = self.client.responses.create(**request)
        output = list(response.output)
        calls = [ToolCall(d["call_id"], d["name"], d.get("arguments") or "{}")
                 for d in map(_as_dict, output) if d.get("type") == "function_call"]
        return Turn(getattr(response, "output_text", "") or "", calls, _usage(getattr(response, "usage", None)), output)


class ScriptedClient:
    """A stand-in model for tests: each turn is a list of (tool name, arguments) in the Responses API's shape."""

    def __init__(self, turns):
        self.turns, self.calls = list(turns), 0

    def respond(self, messages: list, tools: list, instructions: str | None = None) -> Turn:
        self.calls += 1
        turn = self.turns.pop(0) if self.turns else []
        items = [{"type": "function_call", "call_id": f"scripted_{self.calls}_{n}", "name": name,
                  "arguments": json.dumps(args)} for n, (name, args) in enumerate(turn)]
        return Turn("", [ToolCall(i["call_id"], i["name"], i["arguments"]) for i in items], _usage(None), items)


def _strict(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def tools_schema() -> list:
    proposal = {"refly_needed": {"type": "boolean", "description": "True when the flight should be flown again "
                                                                    "in a condition that meets the bar."},
                "refly_conditions": {"type": "array", "items": {"type": "string"},
                                     "description": "Conditions that meet the bar, as the model card names them; "
                                                    "an empty list when no re-fly is needed."},
                "refly_reason": {"type": "string", "description": "Why a re-fly is proposed; empty if none."},
                "summary": {"type": "string", "description": "For the team leader: what was flagged, how the model "
                                                             "performs in this condition, and the next steps."}}
    entry = {"flag_id": {"type": "string"},
             "priority": {"type": "string", "enum": list(PRIORITIES)},
             "evidence_class": {"type": "string", "enum": _EVIDENCE_CHOICES},
             "condition_mark": {"type": "string", "enum": list(STATUSES)},
             "group": {"type": "string", "description": "A group name shared by flags that seem to show one item "
                                                        "or a pattern; empty if none."},
             "note": {"type": "string", "description": "One sentence, or empty."}}
    return [
        {"type": "function", "name": "read_flight_record", "strict": True,
         "description": "Return the flight's identifier, its condition (season, time of day, altitude band) and "
                        "its frames.", "parameters": _strict({})},
        {"type": "function", "name": "list_flags", "strict": True,
         "description": "Return every flag of the flight: identifier, frame, position in pixels, score and the "
                        "floor priority.", "parameters": _strict({})},
        {"type": "function", "name": "lookup_rules", "strict": True, "description": "Return one topic of the rules.",
         "parameters": _strict({"topic": {"type": "string", "enum": list(RULE_TOPICS)}})},
        {"type": "function", "name": "log_entry", "strict": True,
         "description": "Log or replace the register entry of one flag.", "parameters": _strict(dict(entry))},
        {"type": "function", "name": "log_entries", "strict": True,
         "description": "Log or replace the register entries of several flags at once.",
         "parameters": _strict({"entries": {"type": "array", "items": _strict(dict(entry))}})},
        {"type": "function", "name": "check_proposal", "strict": True,
         "description": "Test the logged entries with a re-fly and a summary against the coded check. Returns "
                        "the violations, if any.", "parameters": _strict(dict(proposal))},
        {"type": "function", "name": "submit", "strict": True,
         "description": "Submit the logged entries, the re-fly and the summary. Accepted only if the coded check "
                        "finds no violation.", "parameters": _strict(dict(proposal))},
    ]


def _rules_text(topic: str, flight: Flight, card: pd.DataFrame, vf_score: float) -> str:
    targets = bar_conditions(card)
    if topic == "evidence":
        return ("IMAS 07.11 (second edition, 16 January 2026) counts camera drones as non-intrusive. Direct evidence "
                "confirms explosive ordnance with certainty and can be verified; indirect evidence suggests it. "
                "Explosive ordnance, fragments or craters that a person sees count as direct evidence (IMAS 08.10, "
                "section 6.1). A flag is the model's reading of an image, so in this system it is indirect, "
                "unverified evidence until a person verifies it.")
    if topic == "decisions":
        return ("Under IMAS 07.11, decisions to release land rest on evidence from non-intrusive or intrusive work, "
                "and IMAS 08.10 (section 6.2) counts the absence of evidence only if the effort would have found "
                "evidence had it existed. This system proposes only what to verify and whether to fly again; it "
                "never proposes a decision about the land. With too little information, more survey is the next "
                "step (IMAS 08.10, section 7).")
    if topic == "records":
        return ("IMAS 07.11 asks for what was found, where and when to be recorded, and for the performance of survey "
                "assets to be recorded and analysed. Each register entry gives the flag's frame and position, its "
                "score, the flight's condition, the model version, the evidence class, the condition's standing on "
                "the model card and the next step.")
    if topic == "priority":
        band = "no score band qualifies" if vf_score == float("inf") else f"a score of {vf_score:.3f} or more"
        return (f"The floor: a flag is 'verify first' when its score is in the band where validation precision is at "
                f"least 90% ({band}) and its flight's condition meets the bar; otherwise 'verify'. You may raise a "
                f"flag to 'verify first' with a reason in its note; you may never set a flag below its floor.")
    if topic == "conditions":
        return ("A condition meets the bar when it was in the model's training data and, on the validation frames at "
                "the operating point, its recall is at least 0.80 with at most 1 false flag per image. In a "
                "condition below the bar or an untrained condition, every flag carries that mark, still goes into "
                "the register to be verified, and the flight proposes a re-fly in a condition that meets the bar: "
                + ("; ".join(targets) if targets else "none meets the bar") + ".")
    if topic == "model_card":
        rows = [f"{r.condition}: {'trained' if r.trained else 'not trained'}; recall {r.recall:.2f} "
                f"({r.low:.2f} to {r.high:.2f}); {r.fppi:.2f} false flags per image; "
                f"{'meets the bar' if r.meets_bar else 'does not meet the bar'}" if r.recall == r.recall else
                f"{r.condition}: {'trained' if r.trained else 'not trained'}; no validation measurement; does not "
                f"meet the bar" for r in card.itertuples(index=False)]
        return "Model card, validation frames at the operating point:\n" + "\n".join(rows)
    if topic == "wording":
        return ("Never write that land is cancelled, reduced, clear, cleared or safe, in any form of those words, "
                "in entries, notes or the summary. Describe flags as indirect, unverified evidence to verify.")
    return ("Flags in different frames may show the same item, and several flags may form a pattern such as a line. "
            "Give such flags the same group name and say why in a note; each flag keeps its own entry and priority.")


class SurveySession:
    """The state of one agent run: the entries logged, the proposals checked and the final proposal."""

    def __init__(self, flight: Flight, card: pd.DataFrame, vf_score: float):
        self.flight, self.card, self.vf_score = flight, card, vf_score
        self.status = condition_status(flight.condition, card)
        self.entries, self.vetoes, self.final = {}, [], None

    def _floor(self, score):
        return floor(score, self.status, self.vf_score)

    def _log(self, args: dict) -> bool:
        fid = args.get("flag_id")
        if fid not in set(self.flight.flags.flag_id):
            return False
        self.entries[fid] = {"flag_id": fid, "priority": args.get("priority"),
                             "evidence_class": args.get("evidence_class"), "condition_mark": args.get("condition_mark"),
                             "group": (args.get("group") or None), "note": str(args.get("note") or "")}
        return True

    def _left(self) -> list:
        return [f for f in self.flight.flags.flag_id if f not in self.entries]

    def proposal(self, args: dict) -> dict:
        entries = [dict(self.entries[f]) for f in self.flight.flags.flag_id if f in self.entries]
        return {"flight_id": self.flight.flight_id, "condition": self.flight.condition, "status": self.status,
                "entries": entries,
                "refly": {"needed": bool(args.get("refly_needed")), "conditions": list(args.get("refly_conditions") or []),
                          "reason": str(args.get("refly_reason") or "")},
                "summary": str(args.get("summary") or ""), "source": "agent", "team_leader_review": False}

    def dispatch(self, name: str, args) -> str:
        if not isinstance(args, dict):
            return json.dumps({"error": "the arguments are not a JSON object"})
        if name == "read_flight_record":
            return json.dumps({"flight_id": self.flight.flight_id, "condition": self.flight.condition,
                               "label": self.flight.label, "frames": list(self.flight.frames),
                               "flags": int(len(self.flight.flags))})
        if name == "list_flags":
            return json.dumps([{"flag_id": f.flag_id, "frame_id": f.frame_id, "x": round(float(f.x), 1),
                                "y": round(float(f.y), 1), "score": round(float(f.score), 4),
                                "floor": self._floor(f.score)} for f in self.flight.flags.itertuples(index=False)])
        if name == "lookup_rules":
            topic = args.get("topic")
            if topic not in RULE_TOPICS:
                return json.dumps({"error": f"unknown topic; choose one of {list(RULE_TOPICS)}"})
            return json.dumps({"topic": topic, "text": _rules_text(topic, self.flight, self.card, self.vf_score)})
        if name == "log_entry":
            fid = args.get("flag_id")
            if not self._log(args):
                return json.dumps({"error": f"unknown flag {fid}"})
            return json.dumps({"logged": fid, "flags_without_entry": self._left()})
        if name == "log_entries":
            entries = args.get("entries")
            if not isinstance(entries, list):
                return json.dumps({"error": "entries must be a list"})
            logged, unknown = [], []
            for e in entries:
                ok = isinstance(e, dict) and self._log(e)
                (logged if ok else unknown).append(e.get("flag_id") if isinstance(e, dict) else None)
            return json.dumps({"logged": logged, "unknown": unknown, "flags_without_entry": self._left()})
        if name in ("check_proposal", "submit"):
            proposal = self.proposal(args)
            violations = check_proposal(proposal, self.flight, self.card, self.vf_score)
            if name == "check_proposal":
                return json.dumps({"passes": not violations, "violations": violations})
            if violations:
                self.vetoes.append(violations)
                return json.dumps({"accepted": False, "violations": violations})
            self.final = proposal
            return json.dumps({"accepted": True})
        return json.dumps({"error": f"unknown tool {name}"})


@dataclass
class AgentRun:
    proposal: dict
    steps: int
    vetoes: list
    fallback_used: bool
    usage: dict
    transcript: list
    error: str = ""
    seconds: float = 0.0


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _redact(text: str) -> str:
    return re.sub(r"sk-[A-Za-z0-9_\-*]{4,}", "sk-[redacted]", text)


def _for_transcript(item):
    d = dict(_as_dict(item))
    if d.get("encrypted_content"):
        d["encrypted_content"] = "[omitted]"
    return d


def opening_message(flight: Flight) -> str:
    return (f"Flight {flight.flight_id} ({flight.label}). Prepare its register and summary for the survey team "
            f"leader: read the record and the flags, look up the rules you need, log an entry for every flag, "
            f"check the proposal, then submit it.")


def run_agent(flight: Flight, card: pd.DataFrame, vf_score: float, client, max_steps: int = MAX_STEPS,
              instructions: str | None = None) -> AgentRun:
    """Run the agent on one flight; returns the accepted proposal or the fallback, with its record."""
    instructions = instructions if instructions is not None else PROMPT_FILE.read_text(encoding="utf-8")
    session, tools = SurveySession(flight, card, vf_score), tools_schema()
    messages = [{"role": "user", "content": opening_message(flight)}]
    transcript = [{"event": "start", "flight": flight.flight_id, "time": _now(), "message": messages[0]["content"]}]
    usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
    steps, error, start = 0, "", time.time()
    for step in range(1, max_steps + 1):
        for attempt in range(len(WAITS) + 1):
            try:
                turn = client.respond(messages, tools, instructions)
                break
            except Exception as exc:
                error = _redact(f"{type(exc).__name__}: {exc}")
                if not _passing(exc) or attempt == len(WAITS):
                    raise AgentAPIError(f"flight {flight.flight_id}, step {step}: {error}") from exc
                transcript.append({"event": "retry", "step": step, "attempt": attempt + 1, "error": error})
                time.sleep(WAITS[attempt])
        error = ""
        steps = step
        for k in usage:
            usage[k] += turn.usage.get(k, 0)
        messages.extend(turn.items)
        transcript.append({"event": "model", "step": step, "text": turn.text,
                           "output": [_for_transcript(i) for i in turn.items], "usage": turn.usage})
        if not turn.tool_calls:
            messages.append({"role": "user", "content": "Continue with the tools. When you have finished, call submit."})
            continue
        for call in turn.tool_calls:
            try:
                args = json.loads(call.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            result = session.dispatch(call.name, args)
            messages.append({"type": "function_call_output", "call_id": call.call_id, "output": result})
            transcript.append({"event": "tool", "step": step, "name": call.name, "arguments": args,
                               "result": json.loads(result)})
        if session.final is not None:
            break
    fallback = session.final is None
    if fallback:
        proposal = fallback_proposal(flight, card, vf_score,
                                     f"no proposal passed the coded check within {max_steps} model calls")
    else:
        proposal = session.final
    transcript.append({"event": "end", "time": _now(), "fallback": fallback, "usage": usage})
    return AgentRun(proposal, steps, session.vetoes, fallback, usage, transcript, error, round(time.time() - start, 2))
