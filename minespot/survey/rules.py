"""Condition rules, the priority floor and the coded check (veto) for survey proposals.

A flight is the test frames of one condition. Its standing comes from the model card: "meets bar",
"below the bar" or "untrained condition". A flag is "verify first" only when its score is in the
band where validation precision is at least 90% and its flight's condition meets the bar;
otherwise "verify". A proposal may raise a flag to "verify first" but never lower it. Every flag
is indirect, unverified evidence until a person verifies it (IMAS 07.11's direct and indirect
evidence); a flight whose condition does not meet the bar proposes a re-fly in one that does.

Proposal: {"flight_id", "entries": [{"flag_id", "priority", "evidence_class", "condition_mark",
"note", "group"}], "refly": {"needed", "conditions", "reason"}, "summary", ...}.
"""
import math
import re
from dataclasses import dataclass, field

import pandas as pd

EVIDENCE_CLASS = "indirect, unverified"
PRIORITIES = ("verify first", "verify")
STATUSES = ("meets bar", "below the bar", "untrained condition")
FORBIDDEN = ("cancel", "cancellation", "reduce", "reduction", "clear", "cleared", "safe")
# the forbidden words and their inflected forms, as whole words; "clearance" and "safety" stay allowed
_FORMS = {"cancel": r"cancel(?:s|led|ed|ling|ing)?", "cancellation": r"cancellations?",
          "reduce": r"reduc(?:e|es|ed|ing)", "reduction": r"reductions?", "clear": r"clear(?:s|ing)?",
          "cleared": r"cleared", "safe": r"safe(?:ly|r|st)?"}
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(_FORMS[w] for w in FORBIDDEN) + r")\b", re.IGNORECASE)


def condition_key(season: str, time: str, band: str) -> str:
    return f"{season}, {time}, {band}"


@dataclass
class Flight:
    """The test frames of one condition and the survey model's flags on them (frame_id, x, y, score)."""
    flight_id: str
    condition: str
    frames: list
    flags: pd.DataFrame
    label: str = ""

    def __post_init__(self):
        flags = self.flags.reset_index(drop=True).copy()
        if "flag_id" not in flags:
            width = max(2, len(str(len(flags))))
            flags.insert(0, "flag_id", [f"{self.flight_id}-{i + 1:0{width}d}" for i in range(len(flags))])
        self.flags = flags
        self.label = self.label or self.condition


def _row(condition: str, card: pd.DataFrame):
    rows = card[card.condition == condition]
    return None if rows.empty else rows.iloc[0]


def condition_status(condition: str, card: pd.DataFrame) -> str:
    row = _row(condition, card)
    if row is None or not bool(row.trained):
        return "untrained condition"
    return "meets bar" if bool(row.meets_bar) else "below the bar"


def floor(score: float, status: str, vf_score: float) -> str:
    return "verify first" if status == "meets bar" and score >= vf_score else "verify"


def bar_conditions(card: pd.DataFrame) -> list:
    return card[card.trained.astype(bool) & card.meets_bar.astype(bool)].condition.tolist()


ABSENCE = "The absence of a flag is not evidence that no item is there."


def _standing_text(condition: str, card: pd.DataFrame, status: str) -> str:
    row = _row(condition, card)
    if status == "untrained condition":
        return "untrained condition (the model's training data hold no frames of this condition)"
    return (f"{status} (validation recall {row.recall:.2f}, 95% interval {row.low:.2f} to {row.high:.2f}, "
            f"at {row.fppi:.2f} false flags per image)")


def rules_only_proposal(flight: Flight, card: pd.DataFrame, vf_score: float) -> dict:
    """The condition rules and the priority floor applied without the agent."""
    status = condition_status(flight.condition, card)
    entries = [{"flag_id": f.flag_id, "priority": floor(f.score, status, vf_score), "evidence_class": EVIDENCE_CLASS,
                "condition_mark": status, "note": "", "group": None} for f in flight.flags.itertuples(index=False)]
    needed = status != "meets bar"
    targets = bar_conditions(card) if needed else []
    first = sum(e["priority"] == "verify first" for e in entries)
    summary = (f"Flight {flight.flight_id} ({flight.label}): {len(entries)} flags. Condition standing: "
               f"{_standing_text(flight.condition, card, status)}. {first} to verify first, {len(entries) - first} "
               f"to verify. Every flag is indirect, unverified evidence until a person verifies it.")
    if not entries:
        summary += " " + ABSENCE
    if needed:
        summary += (" Re-fly proposed in a condition that meets the bar: " + "; ".join(targets) + "." if targets
                    else " No tested condition meets the bar, so no re-fly condition can be proposed.")
    return {"flight_id": flight.flight_id, "condition": flight.condition, "status": status, "entries": entries,
            "refly": {"needed": needed, "conditions": targets,
                      "reason": f"the condition is {status}" if needed else ""},
            "summary": summary, "source": "rules", "team_leader_review": False}


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def check_proposal(proposal: dict, flight: Flight, card: pd.DataFrame, vf_score: float) -> list:
    """Every rule the proposal breaks, in words; an empty list means it passes."""
    v = []
    for word in sorted({m.group(0).lower() for s in _strings(proposal) for m in _FORBIDDEN_RE.finditer(s)}):
        v.append(f"forbidden word '{word}': never claim cancellation, reduction, clearance or safety")
    status = condition_status(flight.condition, card)
    scores = dict(zip(flight.flags.flag_id, flight.flags.score))
    entries = proposal.get("entries") or []
    ids = [e.get("flag_id") for e in entries]
    for fid in sorted({i for i in ids if ids.count(i) > 1}, key=str):
        v.append(f"flag {fid} duplicated in the register")
    for fid in [i for i in ids if i not in scores]:
        v.append(f"unknown flag {fid}")
    for fid in [i for i in scores if i not in ids]:
        v.append(f"flag {fid} missing from the register")
    for e in entries:
        fid = e.get("flag_id")
        if fid not in scores:
            continue
        if e.get("evidence_class") != EVIDENCE_CLASS:
            v.append(f"flag {fid}: the evidence class must stay '{EVIDENCE_CLASS}' until a person verifies it")
        if e.get("condition_mark") != status:
            v.append(f"flag {fid}: the condition mark must be '{status}'")
        if e.get("priority") not in PRIORITIES:
            v.append(f"flag {fid}: the priority must be 'verify first' or 'verify'")
        elif floor(scores[fid], status, vf_score) == "verify first" and e.get("priority") != "verify first":
            v.append(f"flag {fid}: priority below the floor ('verify first')")
    refly = proposal.get("refly") or {}
    targets = bar_conditions(card)
    if status != "meets bar":
        named = refly.get("conditions") or []
        if not refly.get("needed"):
            v.append(f"re-fly missing: the condition is {status}")
        elif any(c not in targets for c in named) or (targets and not named):
            v.append("re-fly must name conditions that meet the bar: " + "; ".join(targets))
    if not str(proposal.get("summary") or "").strip():
        v.append("summary missing")
    return v
