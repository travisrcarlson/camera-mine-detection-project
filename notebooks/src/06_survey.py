# %% [markdown]
# # 06 The survey use: model card, flights, agent and register (Travis's computer, his OpenAI key)
#
# A survey team flies a drone over an area already suspected of contamination. Each flight is the
# test frames of one condition: the 24 flights of AMLID's test split through the survey model, and
# the 12 January flights again through the May-only model, so the agent also meets conditions its
# model never trained on.
#
# 1. The operating point: each model's threshold frozen at 1 false flag per image on its validation
#    frames, and the "verify first" score band (validation precision of at least 90%).
# 2. The model card: by season, time of day and altitude band, on validation frames (the band is
#    inferred from item size for frames without a labelled altitude).
# 3. Flight sheets, and the reference form: Travis sets each flight's next step and the priority of
#    the three highest-scoring flags of each main flight from the sheets alone, before the agent runs.
#    The notebook stops until `survey/reference.csv` exists.
# 4. The agent, three runs per flight (OpenAI's `gpt-6-luna` at medium reasoning effort, as P6), the
#    rules alone, sign-off sheets, the register, and agreement with Travis's answers.
#
# The key is read from the `OPENAI_API_KEY` environment variable, never written here. On Travis's
# computer the notebook reads, from Drive's outputs: `splits/`, `tile_specs.json`, `survey_blend.json` and
# the tile scores of the survey model and the May-only model (seed 0) on their validation frames and
# flights; it lists any that are missing.

# %%
import os, sys, subprocess
from pathlib import Path
if "google.colab" in sys.modules:                      # Colab: clone the repository once per session
    _here = Path("/content/camera-mine-detection-project")
    if not _here.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/travisrcarlson/camera-mine-detection-project",
                        str(_here)], check=True)
    os.chdir(_here)
_root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "minespot").is_dir())
sys.path.insert(0, str(_root))
from minespot.pipeline import environment, print_versions
ENV = environment()
SMOKE, DATA, OUT, DEVICE = ENV["SMOKE"], ENV["DATA"], ENV["OUT"], ENV["DEVICE"]
VERSIONS = print_versions()
print(f"smoke: {SMOKE}; data: {DATA}; outputs: {OUT}; device: {DEVICE}")

# %%
import json

import numpy as np
import pandas as pd

from minespot.experiments import CONFIGS, fill_blend
from minespot.flags import flags_for_frames
from minespot.pipeline import (Runner, frames_for_test, frames_for_training, load_json, load_scores, run_name, save_json,
                               score_path, survey_inputs)
from minespot.scoring import curve, evaluate, flag_outcomes, grid_top, threshold_for_fppi, threshold_grid
from minespot.survey.agent import OpenAIClient, ScriptedClient, run_agent
from minespot.survey.modelcard import model_card, verify_first_score
from minespot.survey.register import register_rows
from minespot.survey.rules import Flight, check_proposal, condition_key, rules_only_proposal
from minespot.survey.sheets import (NEXT_STEPS, agreement, check_reference, flight_sheet, read_reference, signoff_sheet,
                                    write_reference_form)

_blend = load_json(OUT / "survey_blend.json")["blend"] if (OUT / "survey_blend.json").exists() else 0
_need = survey_inputs(OUT, run_name({0: "amlid-rgb", 20: "amlid-b20", 100: "amlid-thermal"}[_blend], 0),
                      run_name("amlid-may", 0))
_missing = [p.relative_to(OUT).as_posix() for p in _need if not p.exists()]
if _missing:
    raise FileNotFoundError("copy these from Drive's camera-mine-detection/outputs into " + str(OUT) + ": "
                            + ", ".join(_missing))
R = Runner(OUT, None, None, DEVICE, SMOKE)
SURVEY_BLEND = load_json(OUT / "survey_blend.json")["blend"]
FILLED = fill_blend(CONFIGS, SURVEY_BLEND)
SURVEY = {0: "amlid-rgb", 20: "amlid-b20", 100: "amlid-thermal"}[SURVEY_BLEND]
HALO = R.specs["amlid"]["halo_min_px"]
BAND = {5: "5-10 m", 10: "5-10 m", 15: "15-20 m", 20: "15-20 m"}
SV = OUT / "survey"
for sub in ("", "sheets", "runs", "signoff"):
    (SV / sub).mkdir(parents=True, exist_ok=True)
MODEL_ID, EFFORT, RUNS_PER_FLIGHT = "gpt-6-luna", "medium", 3

# %% [markdown]
# ## Operating points and model cards

# %%
def operating(config, run):
    vs = load_scores(score_path(OUT, run, "val"))
    fv, itv = frames_for_training(config, "val", R.amlid, R.suland)
    grid = threshold_grid(vs.score, 40 if SMOKE else 150, top=grid_top(len(itv), len(fv)))
    cv = curve(lambda t: flags_for_frames(vs, t), grid, itv, fv, HALO)
    th = threshold_for_fppi(cv, 1.0)
    vflags = flags_for_frames(vs, th)
    ev = evaluate(vflags, itv, fv, HALO).merge(fv[["frame_id", "condition"]], on="frame_id")
    trained = set(frames_for_training(config, "train", R.amlid, R.suland)[0].condition)
    card = model_card({c: g for c, g in ev.groupby("condition")}, trained, bar=0.80, fppi=1.0, B=300 if SMOKE else 2000)
    vf = verify_first_score(flag_outcomes(vflags, itv, fv, HALO), 0.90)
    return {"threshold": th, "card": card, "vf_score": vf, "run": run}


MODELS = {"survey": operating(FILLED[SURVEY], run_name(SURVEY, 0)),
          "may": operating(FILLED["amlid-may"], run_name("amlid-may", 0))}
for key, m in MODELS.items():
    m["card"].to_csv(SV / f"model_card_{key}.csv", index=False)
    print(f"{key} ({m['run']}): threshold {m['threshold']:.4f}, verify-first band from {m['vf_score']:.4f}")
    print(m["card"][["condition", "trained", "recall", "low", "high", "fppi", "meets_bar"]].round(3).to_string(index=False))

# %% [markdown]
# ## Flights and flight sheets
# A flight sheet holds what the agent sees: the condition, the model card's row, the threshold's
# flags with scores, positions and floors. No frames and no labels.

# %%
def flights(key, config, test_name, prefix):
    m = MODELS[key]
    test = [t for t in config.tests if t.name == test_name][0]
    f, _ = frames_for_test(test, R.amlid, R.suland)
    flags = flags_for_frames(load_scores(score_path(OUT, m["run"], test_name)), m["threshold"])
    out = []
    for (season, time, alt), g in f.groupby(["season", "time", "altitude"]):
        fl = flags[flags.frame_id.isin(g.frame_id)][["frame_id", "x", "y", "score"]]
        out.append(Flight(f"{prefix}{len(out) + 1:02d}", condition_key(season, time, BAND[int(alt)]),
                          sorted(g.frame_id), fl, label=f"{season}, {time}, {int(alt)} m"))
    return out


MAIN = flights("survey", FILLED[SURVEY], "amlid-test", "M")
JAN = flights("may", FILLED["amlid-may"], "amlid-test-january", "J")
FLIGHTS = {f.flight_id: (f, "survey") for f in MAIN} | {f.flight_id: (f, "may") for f in JAN}
for fid, (fl, key) in FLIGHTS.items():
    (SV / "sheets" / f"{fid}.md").write_text(flight_sheet(fl, MODELS[key]["card"], MODELS[key]["vf_score"]), encoding="utf-8")
print(f"{len(MAIN)} main flights and {len(JAN)} January flights through the May-only model;",
      sum(len(f.flags) for f, _ in FLIGHTS.values()), "flags")

# %% [markdown]
# ## Reference answers (Travis, before the agent runs)
# Fill `survey/reference_form.csv` from the sheets in `survey/sheets/`: for each flight a next step
# ("verify flags" or "re-fly and verify flags"), and "verify first" or "verify" for each listed flag.
# Save it as `survey/reference.csv`. In smoke mode a stand-in from the rules fills it so the rest of
# the notebook runs.

# %%
write_reference_form([f for f, _ in FLIGHTS.values()], SV / "reference_form.csv", flag_rows_for={f.flight_id for f in MAIN})
REF_PATH = SV / "reference.csv"
if not REF_PATH.exists():
    if not SMOKE:
        raise RuntimeError(f"Fill {SV / 'reference_form.csv'} from the sheets in {SV / 'sheets'}, save it as "
                           f"{REF_PATH}, then run the notebook from here.")
    form = pd.read_csv(SV / "reference_form.csv", keep_default_na=False, dtype=str)
    rules = {fid: rules_only_proposal(fl, MODELS[k]["card"], MODELS[k]["vf_score"]) for fid, (fl, k) in FLIGHTS.items()}
    form["answer"] = [NEXT_STEPS[int(rules[r.flight_id]["refly"]["needed"])] if r.kind == "next_step" else
                      {e["flag_id"]: e["priority"] for e in rules[r.flight_id]["entries"]}[r.flag_id]
                      for r in form.itertuples(index=False)]
    form.to_csv(REF_PATH, index=False)
REF = read_reference(REF_PATH)
check_reference(REF, pd.read_csv(SV / "reference_form.csv", keep_default_na=False, dtype=str))   # same flags as now
print(REF.groupby(["kind", "answer"]).size())

# %% [markdown]
# ## The agent: three runs per flight
# Runs already saved in `survey/runs/` are kept, so the notebook can stop and resume. A model call that
# fails for a passing reason (a rate limit, an outage) is retried after a wait; any other failure (the
# key, access to the model) stops the notebook with nothing saved for that run, so running it again
# picks up there. Try one flight first: the first run's record shows the steps and tokens it took.

# %%
def scripted(flight, key):
    """Smoke mode's stand-in model: read, log the floor, submit (no network, no key)."""
    p = rules_only_proposal(flight, MODELS[key]["card"], MODELS[key]["vf_score"])
    logs = [("log_entry", {"flag_id": e["flag_id"], "priority": e["priority"], "evidence_class": e["evidence_class"],
                           "condition_mark": e["condition_mark"], "group": "", "note": ""}) for e in p["entries"]]
    submit = ("submit", {"refly_needed": p["refly"]["needed"], "refly_conditions": p["refly"]["conditions"],
                         "refly_reason": p["refly"]["reason"], "summary": p["summary"]})
    return ScriptedClient([[("read_flight_record", {}), ("list_flags", {})], logs, [submit]])


if not SMOKE:
    import os
    assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY in the environment before the agent runs"
RUNS = []
for fid, (flight, key) in FLIGHTS.items():
    m = MODELS[key]
    for r in range(1, RUNS_PER_FLIGHT + 1):
        path = SV / "runs" / f"{fid}-run{r}.json"
        if not path.exists():
            client = scripted(flight, key) if SMOKE else OpenAIClient(MODEL_ID, reasoning_effort=EFFORT)
            a = run_agent(flight, m["card"], m["vf_score"], client)
            path.write_text(json.dumps({"flight_id": fid, "run": r, "model": "scripted" if SMOKE else MODEL_ID,
                                        "reasoning_effort": None if SMOKE else EFFORT, "proposal": a.proposal,
                                        "steps": a.steps, "vetoes": a.vetoes, "fallback_used": a.fallback_used,
                                        "usage": a.usage, "seconds": a.seconds, "error": a.error,
                                        "transcript": a.transcript}, indent=1, default=str), encoding="utf-8")
        RUNS.append(json.loads(path.read_text(encoding="utf-8")))
bad = [(x["flight_id"], x["run"]) for x in RUNS
       if check_proposal(x["proposal"], FLIGHTS[x["flight_id"]][0], MODELS[FLIGHTS[x["flight_id"]][1]]["card"],
                         MODELS[FLIGHTS[x["flight_id"]][1]]["vf_score"])]
assert not bad, f"a final proposal breaks the rules: {bad}"
print(f"{len(RUNS)} runs; fallbacks at the step limit {sum(x['fallback_used'] for x in RUNS)}; "
      f"vetoed proposals {sum(len(x['vetoes']) for x in RUNS)}; "
      f"tokens in {sum(x['usage']['input_tokens'] for x in RUNS):,}, out {sum(x['usage']['output_tokens'] for x in RUNS):,}")

# %% [markdown]
# ## The rules alone, the register and the sign-off sheets
# The rules alone apply the condition rules and the priority floor without the agent. The register
# and the sign-off sheet come from each flight's first agent run.

# %%
RULES = {fid: rules_only_proposal(fl, MODELS[k]["card"], MODELS[k]["vf_score"]) for fid, (fl, k) in FLIGHTS.items()}
registers = []
for x in RUNS:
    if x["run"] != 1:
        continue
    fl, key = FLIGHTS[x["flight_id"]]
    registers.append(register_rows(fl, x["proposal"], MODELS[key]["card"], model_version=MODELS[key]["run"]))
    (SV / "signoff" / f"{x['flight_id']}.md").write_text(
        signoff_sheet(fl, x["proposal"], x["vetoes"], model_version=MODELS[key]["run"]), encoding="utf-8")
pd.concat(registers, ignore_index=True).to_csv(SV / "register.csv", index=False)

# %% [markdown]
# ## Agreement with Travis's reference answers, and consistency over three runs

# %%
agent_df = pd.DataFrame([{"flight_id": x["flight_id"], "run": x["run"], "proposal": x["proposal"]} for x in RUNS])
rules_df = pd.DataFrame([{"flight_id": fid, "run": 1, "proposal": p} for fid, p in RULES.items()])
A_AGENT, A_RULES = agreement(agent_df, REF), agreement(rules_df, REF)
A_AGENT.to_csv(SV / "agreement_agent.csv", index=False)
A_RULES.to_csv(SV / "agreement_rules.csv", index=False)


def signature(p):
    return (bool(p["refly"]["needed"]), tuple(sorted((e["flag_id"], e["priority"]) for e in p["entries"])))


same = agent_df.groupby("flight_id").proposal.apply(lambda ps: len({signature(p) for p in ps}) == 1)
summary = {"model": "scripted" if SMOKE else MODEL_ID, "flights": len(FLIGHTS), "runs": len(RUNS),
           "agent_overall": A_AGENT[A_AGENT.flight_id == "overall"].iloc[0].to_dict(),
           "rules_overall": A_RULES[A_RULES.flight_id == "overall"].iloc[0].to_dict(),
           "flights_with_identical_runs": int(same.sum()), "fallbacks": int(sum(x["fallback_used"] for x in RUNS)),
           "vetoes": int(sum(len(x["vetoes"]) for x in RUNS)),
           "groups_named": int(sum(1 for x in RUNS for e in x["proposal"]["entries"] if e.get("group"))),
           "tokens": {k: int(sum(x["usage"][k] for x in RUNS)) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
           "seconds": float(sum(x["seconds"] for x in RUNS))}
save_json(summary, SV / "agent_summary.json")
print(json.dumps(summary, indent=1, default=str))
