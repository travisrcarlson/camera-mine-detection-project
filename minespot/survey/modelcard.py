"""The survey model's card: how it performs, by condition, on the validation frames.

Each condition's recall and false flags per image are measured at the survey model's operating
point (its threshold frozen at 1 false flag per image on validation), with 95% intervals from
resampling frames. A condition meets the bar when it was in the training data, its recall is at
least ``bar`` and its own false flags per image do not exceed ``fppi``.
"""
import math

import numpy as np
import pandas as pd

from minespot.stats import bootstrap_rate

CARD_COLUMNS = ["condition", "trained", "frames", "items", "recall", "low", "high", "fppi", "fppi_low",
                "fppi_high", "meets_bar"]


def model_card(val_eval_by_condition: dict, trained_conditions, bar: float = 0.80, fppi: float = 1.0,
               B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per condition from per-frame evaluations (frame_id, items, hits, false_flags) at the operating point."""
    rows = []
    for c in sorted(set(val_eval_by_condition) | set(trained_conditions)):
        ev = val_eval_by_condition.get(c)
        trained = c in set(trained_conditions)
        n_frames = 0 if ev is None else len(ev)
        n_items = 0 if ev is None else int(ev["items"].sum())
        if n_items == 0:
            rec = lo = hi = fp = flo = fhi = math.nan
        else:
            ev = ev if "frames" in ev else ev.assign(frames=1)
            rec, lo, hi = bootstrap_rate(ev, "hits", "items", B, seed)
            fp, flo, fhi = bootstrap_rate(ev, "false_flags", "frames", B, seed)
        meets = bool(trained and n_items > 0 and rec >= bar and fp <= fppi)
        rows.append([c, trained, n_frames, n_items, rec, lo, hi, fp, flo, fhi, meets])
    return pd.DataFrame(rows, columns=CARD_COLUMNS)


def verify_first_score(val_flags_scored: pd.DataFrame, precision: float = 0.90) -> float:
    """The lowest score s such that validation flags scoring s or more are at least ``precision`` hits;
    infinity when no such band exists. ``val_flags_scored`` needs score and hit (from flag_outcomes)."""
    if len(val_flags_scored) == 0:
        return math.inf
    s = val_flags_scored.sort_values("score", ascending=False)
    scores, hits = s.score.to_numpy(float), s.hit.to_numpy(bool)
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    last_of_tie = np.r_[scores[1:] != scores[:-1], True]
    ok = np.flatnonzero(last_of_tie & (prec >= precision))
    return float(scores[ok[-1]]) if len(ok) else math.inf
