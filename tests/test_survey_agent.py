import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

from minespot.survey.agent import OpenAIClient, ScriptedClient, Turn, run_agent, tools_schema
from minespot.survey.rules import Flight, check_proposal, condition_key, floor

MEETS, BELOW = condition_key("May", "noon", "5-10 m"), condition_key("May", "noon", "15-20 m")
CARD = pd.DataFrame({"condition": [MEETS, BELOW], "trained": [True, True], "recall": [0.9, 0.6],
                     "low": [0.85, 0.5], "high": [0.95, 0.7], "fppi": [0.5, 0.9], "meets_bar": [True, False]})


def _flight(condition=MEETS):
    flags = pd.DataFrame({"frame_id": ["f1", "f1", "f2"], "x": [10.0, 50.0, 30.0], "y": [5.0, 5.0, 9.0],
                          "score": [0.97, 0.6, 0.4]})
    return Flight("F01", condition, ["f1", "f2"], flags, label="May, noon, 5 m")


def _log(fid, priority, group="", note=""):
    return ("log_entry", {"flag_id": fid, "priority": priority, "evidence_class": "indirect, unverified",
                          "condition_mark": "meets bar", "group": group, "note": note})


def _submit(summary="Three flags; one to verify first.", needed=False, conditions=()):
    return ("submit", {"refly_needed": needed, "refly_conditions": list(conditions), "refly_reason": "",
                       "summary": summary})


def test_scripted_agent_submits_valid_proposal():
    turns = [[("read_flight_record", {}), ("list_flags", {})], [("lookup_rules", {"topic": "evidence"})],
             [_log("F01-01", "verify first"), _log("F01-02", "verify", "G1", "same place as F01-03"),
              _log("F01-03", "verify", "G1")],
             [("check_proposal", {"refly_needed": False, "refly_conditions": [], "refly_reason": "",
                                  "summary": "draft"})],
             [_submit()]]
    run = run_agent(_flight(), CARD, 0.9, ScriptedClient(turns), max_steps=12)
    assert not run.fallback_used and run.steps == 5 and run.vetoes == []
    assert run.proposal["source"] == "agent" and check_proposal(run.proposal, _flight(), CARD, 0.9) == []
    assert [e["group"] for e in run.proposal["entries"]] == [None, "G1", "G1"]
    events = [e["event"] for e in run.transcript]
    assert events[0] == "start" and events[-1] == "end" and events.count("tool") == 8


def test_vetoed_proposal_goes_back_then_passes():
    turns = [[_log("F01-01", "verify first"), _log("F01-02", "verify"), _log("F01-03", "verify")],
             [_submit("The lane looks safe apart from one flag.")],
             [_submit("Three flags; one to verify first; all indirect until verified.")]]
    run = run_agent(_flight(), CARD, 0.9, ScriptedClient(turns))
    assert len(run.vetoes) == 1 and any("safe" in v for v in run.vetoes[0])
    assert not run.fallback_used and check_proposal(run.proposal, _flight(), CARD, 0.9) == []
    veto_result = [e for e in run.transcript if e["event"] == "tool" and e["name"] == "submit"][0]["result"]
    assert veto_result["accepted"] is False and veto_result["violations"]


def test_step_limit_falls_back_to_floor():
    run = run_agent(_flight(BELOW), CARD, 0.9, ScriptedClient([[("read_flight_record", {})]] * 20), max_steps=4)
    assert run.fallback_used and run.steps == 4
    assert run.proposal["team_leader_review"] is True and run.proposal["source"] == "fallback"
    assert check_proposal(run.proposal, _flight(BELOW), CARD, 0.9) == []
    assert run.proposal["refly"]["needed"] is True and run.proposal["refly"]["conditions"] == [MEETS]


def test_agent_never_lowers_floor():
    lowered = [[_log("F01-01", "verify"), _log("F01-02", "verify"), _log("F01-03", "verify")], [_submit()]]
    run = run_agent(_flight(), CARD, 0.9, ScriptedClient(lowered), max_steps=3)
    assert run.vetoes and any("floor" in v for v in run.vetoes[0])
    flight = _flight()
    for e in run.proposal["entries"]:                          # whatever happened, nothing ends below the floor
        score = float(flight.flags.set_index("flag_id").loc[e["flag_id"], "score"])
        if floor(score, "meets bar", 0.9) == "verify first":
            assert e["priority"] == "verify first"


def test_tool_errors_do_not_crash():
    turns = [[("no_such_tool", {}), ("log_entry", {"flag_id": "F01-99", "priority": "verify",
                                                   "evidence_class": "indirect, unverified",
                                                   "condition_mark": "meets bar", "group": "", "note": ""})]]
    run = run_agent(_flight(), CARD, 0.9, ScriptedClient(turns), max_steps=2)
    results = [e["result"] for e in run.transcript if e["event"] == "tool"]
    assert all("error" in r for r in results) and run.fallback_used


def test_tools_are_strict_and_named_as_designed():
    tools = tools_schema()
    assert [t["name"] for t in tools] == ["read_flight_record", "list_flags", "lookup_rules", "log_entry",
                                          "log_entries", "check_proposal", "submit"]
    for t in tools:
        p = t["parameters"]
        assert t["strict"] is True and p["additionalProperties"] is False and set(p["required"]) == set(p["properties"])
    item = [t for t in tools if t["name"] == "log_entries"][0]["parameters"]["properties"]["entries"]["items"]
    single = [t for t in tools if t["name"] == "log_entry"][0]["parameters"]
    assert item == single                                   # the same strict entry, one or many at a time


def test_openai_client_builds_responses_request():
    seen = {}

    class Fake:
        def __init__(self):
            self.responses = self

        def create(self, **request):
            seen.update(request)
            out = [{"type": "reasoning", "id": "r1", "encrypted_content": "x"},
                   {"type": "function_call", "call_id": "c1", "name": "list_flags", "arguments": "{}"}]
            return SimpleNamespace(output=out, output_text="", usage={"input_tokens": 10, "output_tokens": 5,
                                                                      "output_tokens_details": {"reasoning_tokens": 3}})

    client = OpenAIClient("gpt-6-luna", reasoning_effort="medium", client=Fake())
    turn = client.respond([{"role": "user", "content": "hi"}], tools_schema(), instructions="rules")
    assert isinstance(turn, Turn) and [(c.name, c.call_id) for c in turn.tool_calls] == [("list_flags", "c1")]
    assert seen["model"] == "gpt-6-luna" and seen["store"] is False and seen["instructions"] == "rules"
    assert seen["reasoning"] == {"effort": "medium"} and seen["include"] == ["reasoning.encrypted_content"]
    assert turn.usage["reasoning_tokens"] == 3 and len(turn.items) == 2


class _Status(Exception):
    def __init__(self, code):
        super().__init__(f"error code {code}")
        self.status_code = code


class APIConnectionError(Exception):                 # named as the openai library names it, with no status
    pass


class _Failing:
    """Raises the given errors on its first calls, then answers as ``then`` does."""

    def __init__(self, errors, then=None):
        self.errors, self.then, self.calls = list(errors), then, 0

    def respond(self, messages, tools, instructions=None):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.then.respond(messages, tools, instructions)


def _valid_turns():
    return [[_log("F01-01", "verify first"), _log("F01-02", "verify"), _log("F01-03", "verify")], [_submit()]]


def test_api_errors_stop_the_notebook_or_are_retried(monkeypatch):
    import pytest
    from minespot.survey import agent as A
    waits = []
    monkeypatch.setattr(A.time, "sleep", waits.append)
    with pytest.raises(A.AgentAPIError, match="401"):                 # a bad key or no access: stop, save nothing
        run_agent(_flight(), CARD, 0.9, _Failing([_Status(401)]))
    with pytest.raises(A.AgentAPIError, match="404"):
        run_agent(_flight(), CARD, 0.9, _Failing([_Status(404)]))
    ok = _Failing([_Status(429), APIConnectionError("reset"), _Status(503)], then=ScriptedClient(_valid_turns()))
    run = run_agent(_flight(), CARD, 0.9, ok)                          # rate limits and outages are retried
    assert not run.fallback_used and run.steps == 2 and ok.calls == 5 and len(waits) == 3
    assert [e["event"] for e in run.transcript].count("retry") == 3
    with pytest.raises(A.AgentAPIError, match="429"):
        run_agent(_flight(), CARD, 0.9, _Failing([_Status(429)] * 20))


def test_log_entries_logs_many_flags_in_one_call():
    batch = ("log_entries", {"entries": [
        {"flag_id": "F01-01", "priority": "verify first", "evidence_class": "indirect, unverified",
         "condition_mark": "meets bar", "group": "", "note": ""},
        {"flag_id": "F01-02", "priority": "verify", "evidence_class": "indirect, unverified",
         "condition_mark": "meets bar", "group": "G1", "note": "same place as F01-03"},
        {"flag_id": "F01-03", "priority": "verify", "evidence_class": "indirect, unverified",
         "condition_mark": "meets bar", "group": "G1", "note": ""},
        {"flag_id": "F01-99", "priority": "verify", "evidence_class": "indirect, unverified",
         "condition_mark": "meets bar", "group": "", "note": ""}]})
    run = run_agent(_flight(), CARD, 0.9, ScriptedClient([[batch], [_submit()]]), max_steps=3)
    assert not run.fallback_used and run.steps == 2
    result = [e["result"] for e in run.transcript if e["event"] == "tool" and e["name"] == "log_entries"][0]
    assert result["logged"] == ["F01-01", "F01-02", "F01-03"] and result["unknown"] == ["F01-99"]
    assert result["flags_without_entry"] == []
    assert [e["group"] for e in run.proposal["entries"]] == [None, "G1", "G1"]
    names = [t["name"] for t in tools_schema()]
    assert "log_entries" in names and "log_entry" in names
