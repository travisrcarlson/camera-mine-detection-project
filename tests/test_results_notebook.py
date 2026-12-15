"""Notebook 08 shows the files the runs wrote; it reads them from MINESPOT_OUT when that is set."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notebooks" / "src" / "08_results.py"

COLUMNS = ["system", "model", "config", "test_set", "target_fppi", "seeds", "recall_mean", "recall_min",
           "recall_max", "fppi_mean", "seed0_low", "seed0_high"]


def _run(out: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, MINESPOT_OUT=str(out), PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    env.pop("SMOKE", None)
    return subprocess.run([sys.executable, str(SOURCE)], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=120)


def test_results_notebook_shows_the_headline_and_the_agent(tmp_path):
    (tmp_path / "tables").mkdir()
    pd.DataFrame([["cnn", "own CNN", "amlid-rgb", "amlid-test", 1.0, 3, 0.8601, 0.8551, 0.8662, 1.594, 0.8, 0.9],
                  ["baseline", "hgb", "amlid-rgb", "amlid-test", 1.0, 1, 0.0937, 0.0937, 0.0937, 0.658, 0.06, 0.12],
                  ["cnn", "own CNN", "amlid-rgb", "amlid-test", 0.1, 3, 0.5, 0.4, 0.6, 0.1, 0.4, 0.6]],
                 columns=COLUMNS).to_csv(tmp_path / "tables" / "blends.csv", index=False)
    (tmp_path / "survey").mkdir()
    (tmp_path / "survey" / "agent_summary.json").write_text(json.dumps(
        {"model": "gpt-6-luna", "flights": 36, "runs": 108, "flights_with_identical_runs": 36, "vetoes": 0,
         "fallbacks": 0, "seconds": 3081.39,
         "tokens": {"input_tokens": 4820057, "output_tokens": 555216, "reasoning_tokens": 75741},
         "agent_overall": {"next_step_agree": 0.2222, "flag_agree": 0.3333},
         "rules_overall": {"next_step_agree": 0.2222, "flag_agree": 0.3333}}), encoding="utf-8")
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert "own CNN" in done.stdout and "0.860" in done.stdout          # the survey headline, at 1 false flag
    assert "0.5" not in done.stdout.split("Survey detector")[1].split("\n\n")[0]   # the 0.1 operating point is not shown there
    assert "108 runs" in done.stdout and "vetoes: 0" in done.stdout


def test_results_notebook_says_what_is_missing(tmp_path):
    done = _run(tmp_path)
    assert done.returncode == 0, done.stderr
    assert "not found: tables/blends.csv" in done.stdout
    assert "not found: survey/agent_summary.json" in done.stdout


def test_results_notebook_names_the_folder_from_the_repository():
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    env.pop("SMOKE", None)
    env.pop("MINESPOT_OUT", None)
    done = subprocess.run([sys.executable, str(SOURCE)], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr
    first = done.stdout.splitlines()[0]
    assert first.endswith("reading outputs") and str(ROOT) not in first
