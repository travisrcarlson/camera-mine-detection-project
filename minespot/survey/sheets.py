"""Sheets for people: the flight sheet, the sign-off sheet, Travis's reference form, and agreement.

The flight sheet holds what the agent sees and nothing more (no frames, no labels), so that Travis's
reference answers and the agent's proposals are two readings of the same evidence. Agreement compares
each run's next step (re-fly or not) and the priorities of the three highest-scoring flags of each
main flight with the reference answers; an under-call is a lower step than the reference's.
"""
import math

import pandas as pd

from minespot.survey.rules import ABSENCE, PRIORITIES, Flight, condition_status, floor

NEXT_STEPS = ("verify flags", "re-fly and verify flags")
FORM_COLUMNS = ["flight_id", "kind", "flag_id", "frame_id", "x", "y", "score", "answer"]


def _standing(flight: Flight, card: pd.DataFrame) -> str:
    status = condition_status(flight.condition, card)
    row = card[card.condition == flight.condition]
    if status == "untrained condition" or row.empty:
        return "untrained condition (not in the model's training data)"
    r = row.iloc[0]
    frames = f"; {int(r.frames)} validation frames" if "frames" in row else ""
    return (f"{status} (validation recall {r.recall:.2f}, 95% interval {r.low:.2f} to {r.high:.2f}; "
            f"{r.fppi:.2f} false flags per image{frames})")


def flight_sheet(flight: Flight, card: pd.DataFrame, vf_score: float) -> str:
    """Markdown: the flight's condition, its standing on the model card, and its flags with their floors."""
    status = condition_status(flight.condition, card)
    band = "none (no score band reaches 90% precision)" if vf_score == math.inf else f"scores of {vf_score:.3f} or more"
    lines = [f"# Flight {flight.flight_id}: {flight.label}", "",
             f"- Condition on the model card: {flight.condition}",
             f"- Standing: {_standing(flight, card)}",
             f"- Verify-first band: {band}, and only in a condition that meets the bar",
             f"- Frames: {len(flight.frames)}; flags: {len(flight.flags)}", "", ABSENCE, "",
             "| Flag | Frame | x | y | Score | Floor |", "|---|---|---|---|---|---|"]
    for f in flight.flags.itertuples(index=False):
        lines.append(f"| {f.flag_id} | {f.frame_id} | {f.x:.1f} | {f.y:.1f} | {f.score:.3f} | "
                     f"{floor(f.score, status, vf_score)} |")
    return "\n".join(lines) + "\n"


def signoff_sheet(flight: Flight, proposal: dict, vetoes: list, model_version: str = "") -> str:
    """Markdown: the register, the summary, the re-fly, the record of the coded check and a signature line."""
    entries = {e.get("flag_id"): e for e in proposal.get("entries", [])}
    source = {"agent": "the survey agent", "rules": "the rules alone",
              "fallback": "the fallback at the floor"}.get(proposal.get("source"), str(proposal.get("source", "")))
    lines = [f"# Sign-off sheet: flight {flight.flight_id} ({flight.label})", "",
             f"Model version: {model_version or 'not given'}. Prepared by {source}.", "", ABSENCE, "",
             "## Register", "",
             "| Flag | Frame | x | y | Score | Priority | Evidence class | Condition mark | Group | Note |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for f in flight.flags.itertuples(index=False):
        e = entries.get(f.flag_id, {})
        lines.append(f"| {f.flag_id} | {f.frame_id} | {f.x:.1f} | {f.y:.1f} | {f.score:.3f} | {e.get('priority', '')} | "
                     f"{e.get('evidence_class', '')} | {e.get('condition_mark', '')} | {e.get('group') or ''} | "
                     f"{e.get('note', '')} |")
    refly = proposal.get("refly") or {}
    lines += ["", "## Summary", "", proposal.get("summary", ""), "", "## Re-fly", "",
              f"Needed: {'yes' if refly.get('needed') else 'no'}."
              + (f" Conditions: {'; '.join(refly.get('conditions') or []) or 'none named'}." if refly.get("needed") else "")
              + (f" Reason: {refly['reason']}." if refly.get("reason") else ""), "", "## Coded check", ""]
    if vetoes:
        lines.append(f"{len(vetoes)} vetoed proposal{'s' if len(vetoes) > 1 else ''} before this one:")
        lines += [f"- Veto {i}: " + "; ".join(v) for i, v in enumerate(vetoes, 1)]
    else:
        lines.append("No proposal was vetoed.")
    lines += [f"Marked for the team leader: {'yes' if proposal.get('team_leader_review') else 'no'}.", "",
              "## Sign-off", "", "Team leader: ______________________  Date: ____________  "
              "Signature: ______________________", ""]
    return "\n".join(lines)


def write_reference_form(flights, path, flag_rows_for=None) -> None:
    """A CSV for Travis: one next-step row per flight and the three highest-scoring flags of each main flight."""
    rows = []
    for fl in flights:
        rows.append({"flight_id": fl.flight_id, "kind": "next_step", "flag_id": "", "frame_id": "", "x": "", "y": "",
                     "score": "", "answer": ""})
        if flag_rows_for is None or fl.flight_id in flag_rows_for:
            top = fl.flags.sort_values("score", ascending=False, kind="stable").head(3)
            rows += [{"flight_id": fl.flight_id, "kind": "flag", "flag_id": f.flag_id, "frame_id": f.frame_id,
                      "x": round(float(f.x), 1), "y": round(float(f.y), 1), "score": round(float(f.score), 4),
                      "answer": ""} for f in top.itertuples(index=False)]
    pd.DataFrame(rows, columns=FORM_COLUMNS).to_csv(path, index=False)


def read_reference(path) -> pd.DataFrame:
    """The filled form; ValueError when an answer is blank or not one of the allowed values."""
    ref = pd.read_csv(path, keep_default_na=False, dtype=str)
    allowed = {"next_step": NEXT_STEPS, "flag": PRIORITIES}
    blank = ref[ref.answer.str.strip() == ""]
    if len(blank):
        raise ValueError(f"blank answers in {len(blank)} rows, e.g. {blank.flight_id.iloc[0]} {blank.kind.iloc[0]}")
    bad = ref[[a not in allowed.get(k, ()) for k, a in zip(ref.kind, ref.answer)]]
    if len(bad):
        raise ValueError("answers not allowed: " + "; ".join(f"{r.flight_id} {r.kind} {r.answer!r}"
                                                             for r in bad.itertuples(index=False)))
    return ref


def agreement(runs: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Per flight and overall: shares of runs agreeing on the next step and on flag priorities, and the
    under-calls (no re-fly or "verify" where the reference says otherwise) and over-calls."""
    nxt = reference[reference.kind == "next_step"].set_index("flight_id").answer
    flags = reference[reference.kind == "flag"]
    rows = []
    for fid, g in runs.groupby("flight_id", sort=True):
        if fid not in nxt:
            raise ValueError(f"no reference answer for flight {fid}")
        ref_refly, ref_flags = nxt[fid] == NEXT_STEPS[1], flags[flags.flight_id == fid]
        c = dict(runs=len(g), next_agree=0, next_under=0, flag_total=0, flag_agree=0, under=0, over=0)
        for p in g.proposal:
            refly = bool((p.get("refly") or {}).get("needed"))
            c["next_agree"] += refly == ref_refly
            c["next_under"] += ref_refly and not refly
            prio = {e.get("flag_id"): e.get("priority") for e in p.get("entries", [])}
            for r in ref_flags.itertuples(index=False):
                a = prio.get(r.flag_id)
                c["flag_total"] += 1
                c["flag_agree"] += a == r.answer
                c["under"] += r.answer == "verify first" and a != "verify first"
                c["over"] += r.answer == "verify" and a == "verify first"
        rows.append({"flight_id": fid, **c})
    df = pd.DataFrame(rows)
    total = df.drop(columns="flight_id").sum()
    df = pd.concat([df, pd.DataFrame([{"flight_id": "overall", **total.to_dict()}])], ignore_index=True)
    return pd.DataFrame({"flight_id": df.flight_id, "runs": df.runs.astype(int),
                         "next_step_agree": df.next_agree / df.runs, "next_step_under": df.next_under.astype(int),
                         "flag_decisions": df.flag_total.astype(int),
                         "flag_agree": [a / t if t else math.nan for a, t in zip(df.flag_agree, df.flag_total)],
                         "flag_under": df.under.astype(int), "flag_over": df.over.astype(int)})


def check_reference(ref: pd.DataFrame, form: pd.DataFrame) -> None:
    """ValueError unless the reference answers were given on the current form: the same rows, flights,
    flags, frames, positions and scores. Flag ids are positions in a flight, so answers given for an
    earlier model's flags would otherwise be compared with other flags."""
    cols = [c for c in FORM_COLUMNS if c != "answer"]
    a = ref[cols].astype(str).reset_index(drop=True)
    b = form[cols].astype(str).reset_index(drop=True)
    if len(a) != len(b):
        raise ValueError(f"the reference answers have {len(a)} rows and the current form {len(b)}: fill the form again")
    bad = (a != b).any(axis=1)
    if bad.any():
        rows = [f"{r.flight_id} {r.flag_id or r.kind}" for r in a[bad].itertuples(index=False)]
        raise ValueError(f"{int(bad.sum())} rows differ from the current form (for example {', '.join(rows[:3])}): "
                         "the answers belong to another model's flags; fill the form again")
