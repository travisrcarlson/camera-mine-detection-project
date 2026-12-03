"""The evidence register for a flight, and the fallback when the agent runs out of steps."""
import pandas as pd

from minespot.survey.rules import EVIDENCE_CLASS, Flight, condition_status, rules_only_proposal


def fallback_proposal(flight: Flight, card: pd.DataFrame, vf_score: float, reason: str) -> dict:
    """Every flag at the floor and the flight marked for the team leader, as in 7e."""
    p = rules_only_proposal(flight, card, vf_score)
    p["source"], p["team_leader_review"] = "fallback", True
    p["summary"] += f" Marked for the team leader: {reason}."
    return p


def register_rows(flight: Flight, proposal: dict, card: pd.DataFrame, model_version: str) -> pd.DataFrame:
    """One register entry per flag: where, score, the flight's condition and standing, model version,
    evidence class and the proposed next step."""
    entries = {e.get("flag_id"): e for e in proposal.get("entries", [])}
    status = condition_status(flight.condition, card)
    rows = []
    for f in flight.flags.itertuples(index=False):
        e = entries.get(f.flag_id, {})
        rows.append({"flight_id": flight.flight_id, "flag_id": f.flag_id, "frame_id": f.frame_id, "x": float(f.x),
                     "y": float(f.y), "score": float(f.score), "condition": flight.condition,
                     "flight_label": flight.label, "condition_status": status,
                     "evidence_class": e.get("evidence_class", EVIDENCE_CLASS), "priority": e.get("priority"),
                     "group": e.get("group"), "note": e.get("note", ""), "model_version": model_version,
                     "source": proposal.get("source", ""), "team_leader_review": bool(proposal.get("team_leader_review"))})
    return pd.DataFrame(rows)
