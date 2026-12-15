# %% [markdown]
# # 08 Results: the committed outputs, read back (CPU, seconds)
#
# This notebook trains nothing and downloads nothing. It reads the files that Travis's runs of
# notebooks 05 to 07 wrote, which are committed in this repository's `outputs/`, and shows the tables
# and figures that the paper and its supplement quote. Recall is the share of test items found at the
# threshold frozen at one false flag per validation image; three seeds give the mean and, in
# brackets, the range. Set the environment variable `MINESPOT_OUT` to read another outputs folder;
# in smoke mode it reads `outputs/smoke/`.

# %%
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
if "google.colab" in sys.modules:                      # Colab: clone the repository once per session
    _here = Path("/content/camera-mine-detection-project")
    if not _here.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/travisrcarlson/camera-mine-detection-project",
                        str(_here)], check=True)
    os.chdir(_here)
_root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "minespot").is_dir())
import pandas as pd

SMOKE = os.environ.get("SMOKE") == "1"
if os.environ.get("MINESPOT_OUT"):
    OUT = Path(os.environ["MINESPOT_OUT"])
else:
    OUT = _root / "outputs" / "smoke" if SMOKE else _root / "outputs"
pd.set_option("display.width", 200)
_shown = OUT.relative_to(_root).as_posix() if OUT.is_relative_to(_root) else OUT
print(f"python {platform.python_version()}, pandas {pd.__version__}; reading {_shown}")


def read_csv(name):
    """The table at OUT/name, or None (and a line saying so) when the run did not write it."""
    path = OUT / name
    if not path.exists():
        print(f"not found: {name}")
        return None
    return pd.read_csv(path)


def recall_span(df):
    """'mean (min–max)' over the seeds, or the single value for one seed."""
    return [f"{m:.3f}" if n == 1 else f"{m:.3f} ({lo:.3f}–{hi:.3f})"
            for m, lo, hi, n in zip(df.recall_mean, df.recall_min, df.recall_max, df.seeds)]


def show(title, df, columns):
    print(title)
    print(df[columns].to_string(index=False))
    print()


def at_one_false_flag(df, systems=("cnn", "yolo26", "baseline")):
    """Rows at the threshold frozen at one false flag per validation image, CNN first."""
    rows = df[(df.target_fppi == 1.0) & df.system.isin(systems)].copy()
    rows["order"] = rows.system.map({s: i for i, s in enumerate(systems)})
    rows = rows.sort_values(["order", "model", "config", "test_set"])
    rows["recall"] = recall_span(rows)
    rows["false flags per image"] = rows.fppi_mean.map("{:.2f}".format)
    return rows


SUMMARY_COLUMNS = ["system", "model", "config", "test_set", "seeds", "recall", "false flags per image"]

# %% [markdown]
# ## The survey detector on AMLID's test frames
#
# One flag at the centre of every tile at or above the threshold; an item is found when a flag falls
# within its halo, at most once. `config` is the input: RGB, the 20% blend, thermal, or RGB with
# thermal as four channels. YOLO26 is the external comparison, pretrained; the baselines are logistic
# regression and boosted trees on simple tile features.

# %%
blends = read_csv("tables/blends.csv")
if blends is not None:
    head = at_one_false_flag(blends[blends.test_set == "amlid-test"])
    show("Survey detector: recall at one false flag per validation image (AMLID test frames)", head,
         ["system", "model", "config", "seeds", "recall", "false flags per image"])

# %% [markdown]
# ## Checks on the headline
#
# AMLID's test frames sit inside its training sequences. The guard-band run leaves out training frames
# within two frame numbers of a test or validation frame (`amlid-rgb-guard`); the near-duplicate check
# drops the test frames closest to training frames; `amlid-gan` adds generated anti-personnel tiles.

# %%
guard = read_csv("tables/guard_band.csv")
if guard is not None:
    show("Guard band (AMLID test frames)", at_one_false_flag(guard, ("cnn",)), SUMMARY_COLUMNS)
near = read_csv("tables/headline_without_near_duplicates.csv")
if near is not None:
    rows = near[(near.target_fppi == 1.0) & (near.model == "own CNN") & (near.config == "amlid-rgb")]
    show("Without the near-duplicate test frames: own CNN, RGB, by seed",
         rows.assign(recall=rows.recall.map("{:.3f}".format)), ["seed", "dropped_frames", "recall"])
gan = read_csv("tables/gan.csv")
if gan is not None:
    show("Generated tiles (AMLID test frames)", at_one_false_flag(gan, ("cnn",)), SUMMARY_COLUMNS)

# %% [markdown]
# ## Shifts in altitude, time of day and season
#
# Each pair compares a model trained outside the test condition with one trained in it, on the same
# test frames.

# %%
shifts = read_csv("tables/shifts.csv")
if shifts is not None:
    show("Shifts: trained on (config) and tested on (test_set)", at_one_false_flag(shifts, ("cnn", "yolo26")),
         SUMMARY_COLUMNS)

# %% [markdown]
# ## The camera move, both ways
#
# Drone-trained models (`amlid-rgb`) on SULAND's ground-level frames, as filmed and rescaled to the
# training sizes, and ground-trained models (`suland-rgb`) on AMLID's drone frames.

# %%
move = read_csv("tables/camera_move.csv")
if move is not None:
    show("Camera move: trained on (config) and tested on (test_set)", at_one_false_flag(move, ("cnn", "yolo26")),
         SUMMARY_COLUMNS)

# %% [markdown]
# ## The vehicle STOP rule
#
# The rule's operating point was chosen on Italy's validation sequences at no more than one false
# stop per 1,000 frames; detection is counted per item encounter.

# %%
vehicle = read_csv("vehicle/vehicle_results.csv")
if vehicle is not None:
    show("Vehicle STOP rule on SULAND's test sequences",
         vehicle.assign(false_per_1000=vehicle.false_per_1000.map("{:.2f}".format)),
         ["scorer", "seed", "test_set", "meets_cap_on_validation", "stops", "false_stops", "encounters",
          "detected", "false_per_1000"])

# %% [markdown]
# ## The survey model card
#
# By condition (season, time of day and altitude band), on validation frames at the frozen threshold.
# A condition meets the bar when the model trained on it, its recall is at least 0.80 and it makes at
# most one false flag per image; a flight outside the bar has every flag marked and a re-fly proposed.
# Frames with no altitude band are listed apart, as in the supplement's Table S8.

# %%
for name in ("survey/model_card_survey.csv", "survey/model_card_may.csv"):
    card = read_csv(name)
    if card is None:
        continue
    card = card.assign(recall=card.recall.map("{:.3f}".format), fppi=card.fppi.map("{:.2f}".format))
    no_band = card.condition.str.contains("unknown band")
    known = card[~no_band]
    show(f"{name}: meets the bar in {int(known.meets_bar.sum())} of {len(known)} conditions", known,
         ["condition", "trained", "frames", "items", "recall", "fppi", "meets_bar"])
    for row in card[no_band & (card["items"] > 0)].itertuples():
        print(f"left out, no altitude band: {row.condition}, {row.frames} frame(s), {row.items} items\n")

# %% [markdown]
# ## The survey agent
#
# Three runs per flight. The cost uses gpt-6-luna's list prices in US dollars per million tokens, from
# OpenAI's pricing page as read on 2026-12-14: input 0.10, cached input 0.01, output 0.50 (reasoning
# tokens are part of the output).

# %%
PRICE = {"input": 0.10, "cached_input": 0.01, "output": 0.50}
summary_path = OUT / "survey" / "agent_summary.json"
if not summary_path.exists():
    print("not found: survey/agent_summary.json")
else:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    a, r, tok = s["agent_overall"], s["rules_overall"], s["tokens"]
    print(f"Survey agent: {s['model']}, {s['runs']} runs over {s['flights']} flights")
    print(f"vetoes: {s['vetoes']}; fallbacks: {s['fallbacks']}; flights whose three runs gave the same "
          f"priorities and re-fly decision: {s['flights_with_identical_runs']} of {s['flights']}")
    print(f"agreement with the reference answers, agent / rules alone: next step {a['next_step_agree']:.0%} / "
          f"{r['next_step_agree']:.0%}; flags {a['flag_agree']:.0%} / {r['flag_agree']:.0%}")
    print(f"tokens: input {tok['input_tokens']:,}, output {tok['output_tokens']:,} (reasoning "
          f"{tok['reasoning_tokens']:,}); time {s['seconds']:,.0f} s")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "survey" / "runs").glob("*.json"))]
    if runs:
        used = pd.DataFrame([{**x["usage"], "steps": x["steps"], "seconds": x["seconds"]} for x in runs])
        cached = int(used.get("cached_tokens", pd.Series([0])).sum())
        cost = ((used.input_tokens.sum() - cached) * PRICE["input"] + cached * PRICE["cached_input"]
                + used.output_tokens.sum() * PRICE["output"]) / 1e6
        print(f"cost at these prices: ${cost:.4f} in all, ${cost / len(runs):.5f} a run "
              f"(cached input tokens {cached:,})")
        print(f"steps a run: {used.steps.min()} to {used.steps.max()}, median {used.steps.median():g}; "
              f"seconds a run: median {used.seconds.median():.1f}")
    print()

# %% [markdown]
# ## Figures
#
# Each figure has a written description beside it (`.alt.txt`), printed above it.

# %%
FIGURES = ["figures/recall_fppi_cnn_vs_yolo.png", "figures/camera_move_cnn.png", "figures/camera_move_yolo26.png",
           "figures/survey_breakdown.png", "figures/failure_case.png", "vehicle/tradeoff_own-CNN_Italy-trained.png",
           "vehicle/tradeoff_yolo26s_Italy-trained.png"]
try:
    from IPython import get_ipython
    from IPython.display import Image, display
    IN_NOTEBOOK = get_ipython() is not None
except ImportError:
    IN_NOTEBOOK = False
for name in FIGURES:
    path = OUT / name
    if not path.exists():
        print(f"not found: {name}")
        continue
    alt = path.with_suffix(".alt.txt")
    print(f"{name}: " + (alt.read_text(encoding="utf-8").strip() if alt.exists() else "(no description)"))
    if IN_NOTEBOOK:
        display(Image(filename=str(path)))
