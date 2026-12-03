import math

import pandas as pd
import pytest

from minespot.survey.rules import Flight, condition_key, rules_only_proposal
from minespot.survey.sheets import (NEXT_STEPS, agreement, flight_sheet, read_reference, signoff_sheet,
                                    write_reference_form)

MEETS, BELOW = condition_key("May", "noon", "5-10 m"), condition_key("May", "noon", "15-20 m")
CARD = pd.DataFrame({"condition": [MEETS, BELOW], "trained": [True, True], "frames": [40, 30], "items": [400, 300],
                     "recall": [0.9, 0.6], "low": [0.85, 0.5], "high": [0.95, 0.7], "fppi": [0.5, 0.9],
                     "fppi_low": [0.4, 0.7], "fppi_high": [0.6, 1.1], "meets_bar": [True, False]})


def _flight(fid="F01", condition=MEETS, n=3):
    flags = pd.DataFrame({"frame_id": [f"Jan/x/{i}.jpg" for i in range(n)], "x": [10.0 * (i + 1) for i in range(n)],
                          "y": [5.0] * n, "score": [0.97, 0.6, 0.4, 0.3][:n]})
    return Flight(fid, condition, sorted(set(flags.frame_id)), flags, label="May, noon, 5 m")


def test_flight_sheet_shows_no_labels():
    s = flight_sheet(_flight(), CARD, 0.9)
    for text in ("F01-01", "F01-03", "May, noon, 5 m", "meets bar", "0.90", "verify first", "Jan/x/0.jpg"):
        assert text in s, text
    for hidden in ("hit", "AP-", "AT-", "category", "items found"):
        assert hidden not in s, hidden


def test_signoff_sheet_has_fields():
    p = rules_only_proposal(_flight(), CARD, 0.9)
    s = signoff_sheet(_flight(), p, vetoes=[["forbidden word 'safe': never claim ..."]], model_version="amlid-b20-s0")
    for text in ("F01-02", "indirect, unverified", "verify first", p["summary"][:30], "Coded check", "1 vetoed",
                 "forbidden word 'safe'", "amlid-b20-s0", "Team leader", "Signature", "Re-fly"):
        assert text in s, text


def test_reference_form_round_trip(tmp_path):
    path = tmp_path / "reference.csv"
    flights = [_flight("F01"), _flight("F02", BELOW, 4), _flight("J01", BELOW, 2)]
    write_reference_form(flights, path, flag_rows_for={"F01", "F02"})
    form = pd.read_csv(path, keep_default_na=False)
    assert list(form.columns) == ["flight_id", "kind", "flag_id", "frame_id", "x", "y", "score", "answer"]
    assert (form.kind == "next_step").sum() == 3 and (form.kind == "flag").sum() == 6       # top three of each main
    assert form[form.flight_id == "F02"].flag_id.tolist()[1:] == ["F02-01", "F02-02", "F02-03"]
    assert (form.answer == "").all()
    with pytest.raises(ValueError, match="blank"):
        read_reference(path)
    form.loc[form.kind == "next_step", "answer"] = [NEXT_STEPS[0], NEXT_STEPS[1], NEXT_STEPS[1]]
    form.loc[form.kind == "flag", "answer"] = "verify"
    form.to_csv(path, index=False)
    ref = read_reference(path)
    assert len(ref) == 9 and set(ref.answer) == {NEXT_STEPS[0], NEXT_STEPS[1], "verify"}
    form.loc[0, "answer"] = "release"
    form.to_csv(path, index=False)
    with pytest.raises(ValueError, match="release"):
        read_reference(path)


def test_agreement_by_hand():
    ref = pd.DataFrame({"flight_id": ["F01", "F01", "F01", "F01", "F02"],
                        "kind": ["next_step", "flag", "flag", "flag", "next_step"],
                        "flag_id": ["", "F01-01", "F01-02", "F01-03", ""],
                        "answer": [NEXT_STEPS[0], "verify first", "verify", "verify", NEXT_STEPS[1]]})

    def prop(refly, priorities, fid="F01"):
        return {"refly": {"needed": refly}, "entries": [{"flag_id": f"{fid}-{i + 1:02d}", "priority": p}
                                                        for i, p in enumerate(priorities)]}
    runs = pd.DataFrame({"flight_id": ["F01", "F01", "F02", "F02"], "run": [0, 1, 0, 1],
                         "proposal": [prop(False, ["verify first", "verify", "verify"]),
                                      prop(False, ["verify", "verify", "verify first"]),
                                      prop(True, ["verify"], "F02"), prop(False, ["verify"], "F02")]})
    a = agreement(runs, ref).set_index("flight_id")
    assert a.loc["F01", "next_step_agree"] == 1.0 and a.loc["F01", "flag_agree"] == pytest.approx(4 / 6)
    assert (a.loc["F01", "flag_under"], a.loc["F01", "flag_over"]) == (1, 1)
    assert a.loc["F02", "next_step_agree"] == 0.5 and a.loc["F02", "next_step_under"] == 1
    assert math.isnan(a.loc["F02", "flag_agree"])
    assert a.loc["overall", "next_step_agree"] == 0.75 and a.loc["overall", "flag_agree"] == pytest.approx(4 / 6)
    assert a.loc["overall", "runs"] == 4


def test_reference_answers_must_match_the_current_form(tmp_path):
    import pytest
    from minespot.survey.sheets import check_reference
    form = pd.DataFrame({"flight_id": ["M01", "M01"], "kind": ["next_step", "flag"], "flag_id": ["", "M01-01"],
                         "frame_id": ["", "f1"], "x": ["", "64.0"], "y": ["", "32.0"], "score": ["", "0.9712"],
                         "answer": ["", ""]})
    ref = form.assign(answer=["verify flags", "verify first"])
    check_reference(ref, form)                                         # same rows: no complaint
    moved = ref.copy()
    moved.loc[1, "score"] = "0.8123"                                   # a retrained model's flag in the same slot
    with pytest.raises(ValueError, match="M01-01"):
        check_reference(moved, form)
    with pytest.raises(ValueError, match="rows"):
        check_reference(ref.iloc[:1], form)
