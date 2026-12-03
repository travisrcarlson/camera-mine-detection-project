"""The experiments: what each model trains on and which test sets score it.

Headline (three seeds each, never cut): AMLID's RGB, 20% and thermal blends, and SULAND Italy;
the RGB models also cross between drone and ground, once as filmed and once rescaled so that the
items' median size matches the training data. Shift pairs: a model trained away from the test
condition against one trained in it, at the survey model's blend (``fill_blend``). Exploratory: the
four-channel stack. GAN: real plus generated tiles, compared with the headline at the same blend.
Training filters name frame columns; "band" is the altitude band (labelled for test frames,
inferred from item size for training and validation frames).
"""
from dataclasses import dataclass, field, replace

import pandas as pd

ROLES = ("headline", "shift", "exploratory", "gan")


@dataclass(frozen=True)
class TestSet:
    __test__ = False                     # not a pytest test class
    name: str
    dataset: str
    split: str
    filters: dict = field(default_factory=dict)
    blend: object = 0                    # AMLID: 0-100 or "stack4"; None = the survey blend; SULAND: None
    rescale: bool = False


@dataclass(frozen=True)
class Config:
    name: str
    dataset: str
    blend: object
    train_filters: dict
    role: str
    tests: tuple
    seeds: tuple = (0, 1, 2)


def _amlid(blend, name="amlid-test", filters=None, rescale=False):
    return TestSet(name + ("-rescaled" if rescale else ""), "amlid", "test", filters or {}, blend, rescale)


def _suland(split, rescale=False):
    base = {"test": "suland-ita", "usa": "suland-usa"}[split]
    return TestSet(base + ("-rescaled" if rescale else ""), "suland", split, {}, None, rescale)


_DRONE_TO_GROUND = (_suland("test"), _suland("test", True), _suland("usa"), _suland("usa", True))
_SHIFTS = {  # name: (train filters, the shifted test set)
    "amlid-low": ({"band": "5-10 m"}, _amlid(None, "amlid-test-15-20m", {"altitude": [15, 20]})),
    "amlid-high": ({"band": "15-20 m"}, _amlid(None, "amlid-test-15-20m", {"altitude": [15, 20]})),
    "amlid-may": ({"season": "May"}, _amlid(None, "amlid-test-january", {"season": "January"})),
    "amlid-january": ({"season": "January"}, _amlid(None, "amlid-test-january", {"season": "January"})),
    "amlid-noon": ({"time": "noon"}, _amlid(None, "amlid-test-pre-sunset", {"time": "pre-sunset"})),
    "amlid-presunset": ({"time": "pre-sunset"}, _amlid(None, "amlid-test-pre-sunset", {"time": "pre-sunset"})),
}

CONFIGS = {c.name: c for c in [
    Config("amlid-rgb", "amlid", 0, {}, "headline", (_amlid(0),) + _DRONE_TO_GROUND),
    Config("amlid-b20", "amlid", 20, {}, "headline", (_amlid(20),)),
    Config("amlid-thermal", "amlid", 100, {}, "headline", (_amlid(100),)),
    Config("suland-rgb", "suland", None, {}, "headline",
           (_suland("test"), _suland("usa"), _amlid(0), _amlid(0, rescale=True))),
    *[Config(n, "amlid", None, f, "shift", (t,)) for n, (f, t) in _SHIFTS.items()],
    Config("amlid-stack4", "amlid", "stack4", {}, "exploratory", (_amlid("stack4"),)),
    Config("amlid-rgb-guard", "amlid", 0, {"near_eval": False}, "exploratory", (_amlid(0),)),
    Config("amlid-gan", "amlid", None, {}, "gan", (_amlid(None),)),
]}


def fill_blend(configs: dict, blend) -> dict:
    """A copy of ``configs`` with the survey blend in place of every None blend on AMLID."""
    out = {}
    for name, c in configs.items():
        tests = tuple(replace(t, blend=blend) if t.dataset == "amlid" and t.blend is None else t for t in c.tests)
        out[name] = replace(c, blend=blend if (c.dataset == "amlid" and c.blend is None) else c.blend, tests=tests)
    return out


def select(frames: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """The rows matching every filter: a value matches by equality, a list by membership."""
    mask = pd.Series(True, index=frames.index)
    for col, val in filters.items():
        if col not in frames:
            raise KeyError(f"no column {col!r} to filter on")
        mask &= frames[col].isin(list(val)) if isinstance(val, (list, tuple, set)) else frames[col] == val
    return frames[mask]
