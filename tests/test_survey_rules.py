import copy
import math

import numpy as np
import pandas as pd
import pytest

from minespot.scoring import flag_outcomes
from minespot.survey.modelcard import model_card, verify_first_score
from minespot.survey.register import fallback_proposal, register_rows
from minespot.survey.rules import (EVIDENCE_CLASS, FORBIDDEN, Flight, check_proposal, condition_key,
                                   condition_status, floor, rules_only_proposal)

MEETS, BELOW, UNTRAINED = (condition_key("May", "noon", "5-10 m"), condition_key("May", "noon", "15-20 m"),
                           condition_key("January", "noon", "5-10 m"))


def _card():
    return pd.DataFrame({"condition": [MEETS, BELOW, UNTRAINED], "trained": [True, True, False],
                         "recall": [0.9, 0.6, np.nan], "low": [0.85, 0.5, np.nan], "high": [0.95, 0.7, np.nan],
                         "fppi": [0.5, 0.9, np.nan], "meets_bar": [True, False, False]})


def _flight(condition=MEETS, scores=(0.97, 0.6, 0.4)):
    flags = pd.DataFrame({"frame_id": ["f1", "f1", "f2"], "x": [10.0, 50.0, 30.0], "y": [5.0, 5.0, 9.0],
                          "score": list(scores)})
    return Flight("F01", condition, ["f1", "f2"], flags, label="May, noon, 5 m")


def test_condition_key_and_flag_ids():
    assert MEETS == "May, noon, 5-10 m"
    assert _flight().flags.flag_id.tolist() == ["F01-01", "F01-02", "F01-03"]
    assert FORBIDDEN == ("cancel", "cancellation", "reduce", "reduction", "clear", "cleared", "safe")


def test_condition_status_three_ways():
    card = _card()
    assert condition_status(MEETS, card) == "meets bar"
    assert condition_status(BELOW, card) == "below the bar"
    assert condition_status(UNTRAINED, card) == "untrained condition"
    assert condition_status(condition_key("May", "pre-sunset", "5-10 m"), card) == "untrained condition"


def test_floor_needs_score_and_condition():
    assert floor(0.95, "meets bar", 0.9) == "verify first"
    assert floor(0.90, "meets bar", 0.9) == "verify first"
    assert floor(0.95, "below the bar", 0.9) == "verify"
    assert floor(0.95, "untrained condition", 0.9) == "verify"
    assert floor(0.50, "meets bar", 0.9) == "verify"
    assert floor(0.99, "meets bar", math.inf) == "verify"


def test_rules_only_proposal_passes_veto():
    card = _card()
    good = rules_only_proposal(_flight(), card, 0.9)
    assert check_proposal(good, _flight(), card, 0.9) == []
    assert [e["priority"] for e in good["entries"]] == ["verify first", "verify", "verify"]
    assert all(e["evidence_class"] == EVIDENCE_CLASS == "indirect, unverified" for e in good["entries"])
    assert good["refly"]["needed"] is False and good["summary"]
    below = rules_only_proposal(_flight(BELOW), card, 0.9)
    assert below["refly"]["needed"] is True and below["refly"]["conditions"] == [MEETS]
    assert check_proposal(below, _flight(BELOW), card, 0.9) == []
    assert all(e["priority"] == "verify" and e["condition_mark"] == "below the bar" for e in below["entries"])


def test_veto_catches_duplicate_unknown_and_wording():
    card, flight = _card(), _flight()
    p = rules_only_proposal(flight, card, 0.9)
    bad = copy.deepcopy(p)
    bad["entries"].append(dict(bad["entries"][1]))                              # a flag twice
    bad["entries"].append(dict(bad["entries"][2], flag_id="F01-99"))            # a flag that does not exist
    del bad["entries"][2]                                                       # a flag left out
    bad["summary"] = "Area is SAFE; the lane was Cleared and the task can be reduced."
    v = " | ".join(check_proposal(bad, flight, card, 0.9))
    for word in ("duplicated", "unknown", "missing", "safe", "cleared", "reduced"):
        assert word in v.lower(), word                                          # inflected forms count too
    ok = copy.deepcopy(p)
    ok["summary"] = "Safety note: one unclear flag; clearance of the lane is not claimed."
    assert check_proposal(ok, flight, card, 0.9) == []                          # whole words only


def test_veto_holds_floor_marks_and_evidence():
    card, flight = _card(), _flight()
    p = rules_only_proposal(flight, card, 0.9)
    lowered = copy.deepcopy(p)
    lowered["entries"][0]["priority"] = "verify"                                # below the floor
    assert any("floor" in v for v in check_proposal(lowered, flight, card, 0.9))
    raised = copy.deepcopy(p)
    raised["entries"][2]["priority"] = "verify first"                           # raising is allowed
    assert check_proposal(raised, flight, card, 0.9) == []
    other = copy.deepcopy(p)
    other["entries"][1]["evidence_class"] = "direct"
    other["entries"][2]["condition_mark"] = "below the bar"
    v = check_proposal(other, flight, card, 0.9)
    assert any("evidence" in x for x in v) and any("condition" in x for x in v)


def test_veto_requires_refly_below_bar():
    card, flight = _card(), _flight(UNTRAINED)
    p = rules_only_proposal(flight, card, 0.9)
    no_refly = copy.deepcopy(p)
    no_refly["refly"] = {"needed": False, "conditions": [], "reason": ""}
    assert any("re-fly" in v for v in check_proposal(no_refly, flight, card, 0.9))
    wrong = copy.deepcopy(p)
    wrong["refly"]["conditions"] = [BELOW]
    assert any("re-fly" in v for v in check_proposal(wrong, flight, card, 0.9))


def test_fallback_and_register():
    card, flight = _card(), _flight()
    fb = fallback_proposal(flight, card, 0.9, reason="the agent ran out of steps")
    assert fb["team_leader_review"] is True and check_proposal(fb, flight, card, 0.9) == []
    reg = register_rows(flight, fb, card, model_version="amlid-b20-seed0")
    assert reg.columns.tolist()[:6] == ["flight_id", "flag_id", "frame_id", "x", "y", "score"]
    assert set(reg.evidence_class) == {"indirect, unverified"} and set(reg.model_version) == {"amlid-b20-seed0"}
    assert reg.condition.tolist() == [MEETS] * 3 and reg.priority.tolist() == ["verify first", "verify", "verify"]


def test_verify_first_score_precision():
    v = pd.DataFrame({"score": [0.99, 0.97, 0.95, 0.9, 0.8, 0.7, 0.6],
                      "hit": [True, True, True, True, True, False, False]})
    assert verify_first_score(v, 0.90) == 0.8                                   # 5 of 5 at or above 0.8
    assert verify_first_score(v, 0.75) == 0.7                                   # 5 of 6 = 0.83
    assert verify_first_score(v.assign(hit=False), 0.9) == math.inf
    assert verify_first_score(v.iloc[:0], 0.9) == math.inf


def test_flag_outcomes_marks_hits():
    items = pd.DataFrame({"frame_id": ["a", "a"], "x1": [0, 40], "y1": [0, 0], "x2": [10, 50], "y2": [10, 10],
                          "category": ["AP", "AT"]})
    flags = pd.DataFrame({"frame_id": ["a", "a", "a", "b"], "x": [5, 6, 45, 3], "y": [5, 5, 5, 3],
                          "score": [0.9, 0.8, 0.7, 0.6]})
    out = flag_outcomes(flags, items, pd.DataFrame({"frame_id": ["a", "b"]}), 4)
    assert out.hit.tolist() == [True, False, True, False] and len(out) == 4


def test_model_card_meets_bar_at_operating_point():
    rng = np.random.default_rng(0)
    good = pd.DataFrame({"frame_id": [f"g{i}" for i in range(40)], "frames": 1, "items": 10,
                         "hits": rng.integers(8, 11, 40), "false_flags": rng.integers(0, 2, 40)})
    noisy = good.assign(false_flags=3)
    weak = good.assign(hits=5)
    card = model_card({MEETS: good, BELOW: weak, condition_key("May", "post-sunrise", "5-10 m"): noisy},
                      trained_conditions={MEETS, BELOW, condition_key("May", "post-sunrise", "5-10 m")}, bar=0.80,
                      fppi=1.0)
    assert {"condition", "trained", "recall", "low", "high", "fppi", "meets_bar"} <= set(card.columns)
    row = card.set_index("condition")
    assert bool(row.loc[MEETS, "meets_bar"]) and row.loc[MEETS, "low"] <= row.loc[MEETS, "recall"] <= row.loc[MEETS, "high"]
    assert not bool(row.loc[BELOW, "meets_bar"])
    assert not bool(row.loc[condition_key("May", "post-sunrise", "5-10 m"), "meets_bar"])   # 3 false flags per image
    card2 = model_card({MEETS: good}, trained_conditions=set())
    assert not bool(card2.set_index("condition").loc[MEETS, "trained"])
    assert not bool(card2.set_index("condition").loc[MEETS, "meets_bar"])


def test_no_flags_is_never_read_as_absence():
    from minespot.survey.rules import Flight, check_proposal, condition_key, rules_only_proposal
    from minespot.survey.sheets import ABSENCE, flight_sheet, signoff_sheet
    cond = condition_key("May", "noon", "5-10 m")
    card = pd.DataFrame({"condition": [cond], "trained": [True], "recall": [0.9], "low": [0.85], "high": [0.95],
                         "fppi": [0.5], "meets_bar": [True]})
    empty = Flight("F09", cond, ["f1"], pd.DataFrame(columns=["frame_id", "x", "y", "score"]), label="May, noon, 5 m")
    p = rules_only_proposal(empty, card, 0.9)
    assert ABSENCE in p["summary"] and check_proposal(p, empty, card, 0.9) == []
    assert ABSENCE in flight_sheet(empty, card, 0.9) and ABSENCE in signoff_sheet(empty, p, [])
