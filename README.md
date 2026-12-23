# Camera mine detection (Project 7x)

A camera-based detector of surface-laid landmines for two uses, built for the capstone of a Master of
Science in Artificial Intelligence (Udacity Institute of AI & Technology, degree awarded by Woolf).
The design is in [`docs/P7x Design.md`](docs/P7x%20Design.md) and the build plan in
[`docs/superpowers/plans/2026-12-03-p7x-implementation-plan.md`](docs/superpowers/plans/2026-12-03-p7x-implementation-plan.md).

- **Survey (drone).** A survey team flies a drone over an area already suspected of contamination. The
  model's flags become entries in an evidence register as *indirect, unverified* evidence, with a
  priority (*verify first* or *verify*) for the survey team leader, who decides what is verified on the
  ground. An agent prepares each flight's register and summary inside coded rules; it never decides
  anything about the land.
- **Vehicle (camera ahead of a vehicle).** Flags from forward-looking video feed a STOP rule: STOP when a
  flag persists in the same part of the image over several frames. The rule only ever says STOP.

Neither use ever says that ground is clear or safe. A flag is indirect evidence until a person verifies
it, and the absence of flags is not evidence of absence. Scores on these public datasets are not field
performance.

**Start here.** The paper is [`module_summary.pdf`](module_summary.pdf), with its supplement in
[`module_summary_supplement.pdf`](module_summary_supplement.pdf). [Results](#results) gives the headline
numbers, each with the file it comes from, and notebook 08 reads those files and shows their tables and
figures: [`notebooks/executed/08_results.ipynb`](notebooks/executed/08_results.ipynb) is a copy run on the
committed outputs.

```bash
git clone https://github.com/travisrcarlson/camera-mine-detection-project
cd camera-mine-detection-project
python -m pip install pandas
python notebooks/src/08_results.py   # the results from the committed outputs/, in seconds, on CPU
```

## The earlier projects in this one

All six earlier projects of the capstone contribute; P4, P6 and P2 shape the system most (the paper's
Integration Rationale). The code here is written for this project; what each earlier project gives is a
method, a check or a lesson. Each project's number links to its own repository.

| Project | Udacity title | What 7x takes | Where it is here |
|---|---|---|---|
| [P1](https://github.com/travisrcarlson/ai-programming-foundations-project) | AI Programming Foundations Project | Checked data: checksums, manifests and counts before any model | `minespot/data/checks.py`; `01_data_checks` |
| [P2](https://github.com/travisrcarlson/statistical-analysis-project) | Conduct a Statistical Analysis Using Python | Comparisons, tests and intervals fixed before the runs | `minespot/stats.py`; `05_evaluate` |
| [P3](https://github.com/travisrcarlson/applied-machine-learning-project) | Applied Machine Learning: Model Design, Training, and Performance Evaluation | The baseline floor, baseline-first practice and group splits | `minespot/baseline.py`; `03_baseline` |
| [P4](https://github.com/travisrcarlson/deep-learning-systems-project) | Deep Learning Systems | The tile classifier: a CNN written in full in PyTorch, its training practice, resampled intervals and the near-duplicate check | `minespot/model.py`, `minespot/train.py`; `02_train` |
| [P5](https://github.com/travisrcarlson/generative-ai-applications-project) | Generative AI Applications | The GAN for rare anti-personnel tiles, and the check that a classifier can tell generated tiles from real ones | `minespot/gan.py`; `04_gan` |
| [P6](https://github.com/travisrcarlson/agentic-ai-systems-project) | Design of Autonomous and Semi-Autonomous Agentic Workflows | The agent, its tools, the evidence register, the coded veto and the sign-off sheet; and where an agent does not belong, so the vehicle runs a coded rule | `minespot/survey/`; `06_survey` |

## How it works

Figure 1 of the paper, [`figures/architecture.png`](figures/architecture.png), shows the pipeline and its two uses.

1. **Tiles.** Each frame is cut into overlapping square tiles (stride half a tile), sized from the
   items' measured boxes. A tile is positive when an item's centre falls in its central half; tiles that
   hold an item off-centre are negatives, so the classifier learns to score the item centred in it.
2. **Tile classifier.** A CNN written in full in PyTorch, of P4's design (blocks of convolution, batch
   normalisation, ReLU and pooling, then global pooling, dropout and a linear layer), trained from scratch
   with class-weighted loss, a cosine schedule and fixed seeds (0, 1, 2).
3. **Flags.** Every tile at or above a threshold is one flag at its centre, scored by the tile. Tiles
   are not joined: on AMLID's crowded frames, joining touching tiles merged neighbouring items, so that a
   classifier right on every tile would have found about a quarter of the test items
   ([`extras/flag_rule_check.py`](extras/flag_rule_check.py)).
4. **Scoring.** One measure for every system: an item is found when a flag falls within its halo
   (1.5 times its half-diagonal, never less than the tile stride), at most once; other flags are false
   flags. Recall is reported at 0.1 and 1 false flag per image, with thresholds frozen on validation data
   and searched among the highest scores, where those operating points lie.
5. **Survey use.** A model card by condition (season, time of day and altitude band), condition rules,
   a priority floor, a coded veto, the agent (OpenAI tool calling, a step limit and a fallback), the
   register and a sign-off sheet.
6. **Vehicle use.** The STOP rule (k of the last n frames, per coarse image cell of one tile stride),
   with its operating point chosen on the Italian validation sequences at no more than 1 false stop per
   1,000 frames, from thresholds refined among the highest scores. Detection is counted per item
   encounter, items being linked from frame to frame.

A baseline floor (logistic regression and boosted trees on simple tile features), a class-conditional
GAN for extra anti-personnel tiles, and RGB, 20% and thermal inputs complete the comparisons.

## Results

From Travis's runs, as committed in [`outputs/`](outputs/). Recall is the share of test items found at the
threshold frozen at one false flag per validation image, given as the mean and range of three seeds. Notebook
08 prints every row of these tables; the supplement has every test.

| Result | Number | File |
|---|---|---|
| Survey: the CNN on AMLID's test frames (RGB) | recall 0.860 (0.855–0.866), 1.59 false flags per image | [`tables/blends.csv`](outputs/tables/blends.csv) |
| Survey: the two baselines | 0.094 (boosted trees) and 0.027 (logistic regression) | [`tables/baselines.csv`](outputs/tables/baselines.csv) |
| Survey: YOLO26s, pretrained (the comparison) | 0.990, 1.44 false flags per image | [`tables/blends.csv`](outputs/tables/blends.csv) |
| Guard band: training frames within two frame numbers of a test or validation frame left out | 0.823 (0.810–0.841) | [`tables/guard_band.csv`](outputs/tables/guard_band.csv) |
| Camera move, drone to ground: the AMLID model on SULAND's Italian test frames | as filmed 0.857 with 82.3 false flags per image; rescaled 0.460 with 4.68 | [`tables/camera_move.csv`](outputs/tables/camera_move.csv) |
| Camera move, ground to drone: the SULAND Italy model on AMLID's test frames | as filmed 0.011; rescaled 0.434 with 19.3 false flags per image | [`tables/camera_move.csv`](outputs/tables/camera_move.csv) |
| Vehicle STOP rule with the CNN | one seed never stopped; the two others stopped for 11 of Italy's 157 test encounters, and three of their four test runs broke the cap of one false stop per 1,000 frames | [`vehicle/vehicle_results.csv`](outputs/vehicle/vehicle_results.csv) |
| Vehicle STOP rule with YOLO26s | within the cap for every seed; 76 to 78 of Italy's 157 encounters | [`vehicle/vehicle_results.csv`](outputs/vehicle/vehicle_results.csv) |
| Survey model card | 4 of 12 conditions meet the bar | [`survey/model_card_survey.csv`](outputs/survey/model_card_survey.csv) |
| Survey agent (gpt-6-luna) | 108 runs, three for each of 36 flights; $0.42 in all; no veto, no fallback; the next step agrees with the reference answers for 22% of flights, as with the rules alone | [`survey/agent_summary.json`](outputs/survey/agent_summary.json), [`survey/runs/`](outputs/survey/runs) |

Three later additions, made on December 23 with these results known and outside the comparisons fixed in the design:

- **Thermal.** [`extras/thermal_check.py`](extras/thermal_check.py) sets thermal beside RGB by time of day and joins
  the two, on the saved tile scores. Thermal alone found 0.563 of the items after sunrise and 0.147 at noon; joined
  to RGB it found no more than RGB alone (0.861 against 0.860; supplement, S2, and
  [`extras/thermal_check.csv`](extras/thermal_check.csv)).
- **Travis's own runs of December 23.** [`extras/travis_runs/`](extras/travis_runs) holds the notebook he ran, with
  its output, the results and a script that checks them. He trained the survey model again with December 5's settings
  and seeds, and all three models came back exactly, with the same score for every validation and test tile. He also
  had the two altitude models tested in both height bands. In each band the model trained there found more than the
  other, by 0.066 at 5–10 m and 0.085 at 15–20 m; the survey model, trained at every height, found at least as much in
  both (supplement, S8).
- **The flag rule.** [`extras/flag_rule_check.py`](extras/flag_rule_check.py) makes again the check on AMLID's labels
  that led, during the build, to one flag per tile. A classifier right on every tile finds 0.898 of the test items
  that way, and 0.263 with touching tiles joined into one flag (supplement, S1, and
  [`extras/flag_rule_check.csv`](extras/flag_rule_check.csv)).

The figures are in [`outputs/figures/`](outputs/figures) and [`outputs/vehicle/`](outputs/vehicle); each
chart has a written description beside it (`.alt.txt`). The flight sheets, the evidence register and a sign-off
sheet for each flight are in [`outputs/survey/`](outputs/survey).

## How to run

Run notebooks 01 to 07 in order. Each one starts by cloning this repository in Colab (or finding it locally),
printing the versions it uses, and mounting Google Drive in Colab: data are unpacked to the runtime's own
disk each session, and every output goes to `MyDrive/camera-mine-detection/outputs`, so a run resumes
after a disconnect.

| Notebook | Where | What it does |
|---|---|---|
| `01_data_checks` | Colab | Downloads and checks both datasets (MD5 and SHA-256), indexes them, fixes the splits, and runs the checks: blend structure and alignment, item sizes, tile sizes and halos, the altitude band of training frames, near-duplicates |
| `02_train` | Colab, GPU | Trains the CNN for every configuration and seed with checkpoints (the headline, the shift pairs, a guard-band run and the four-channel try), chooses the survey blend on validation, and scores every test set |
| `03_baseline` | Colab or CPU | The baseline floor on the headline configurations |
| `04_gan` | Colab, GPU | The GAN, its generated-against-real check, and the real-plus-generated run at the same number of steps |
| `05_evaluate` | CPU | Every table and figure: the camera move, blends, shifts, GAN, baselines, the survey model's breakdown, paired differences with YOLO26, results without near-duplicates |
| `06_survey` | Travis's computer | Model cards, flights and sheets, the reference form (the notebook stops until it is filled), three agent runs per flight, the rules alone, registers, sign-off sheets and agreement |
| `07_vehicle` | CPU | The STOP rule's operating point and its results on Italy, the US sequences and the drone-trained model |
| `08_results` | CPU, seconds | Reads the committed `outputs/` and shows the tables and figures under [Results](#results); it trains and downloads nothing |

- **GPU check.** Notebook 02 prints the GPU and PyTorch's CUDA build, and asserts that this PyTorch has
  kernels for the GPU's architecture (sm_120 for the RTX PRO 6000 Blackwell). Packages are never
  reinstalled over Colab's own PyTorch.
- **Budget.** Run notebook 02 first with `TIME_ONLY = True` (or the environment variable `TIME_ONLY=1`): it
  trains one epoch of each headline configuration's first seed (kept, so the full run resumes from it),
  estimates the other configurations from their number of training tiles, prints the hours of every run
  and stops. Check the total against the month's Colab compute units, then run it again with
  `TIME_ONLY = False`; each run also prints its first epoch's time. YOLO26's notebook has the same switch.
  If the runs will not fit, parts are cut in this order: the GAN; YOLO26's tiling and P2-head ablations;
  YOLO26m; the CNN's four-channel try; YOLO26's models for AMLID's shifts; then one seed instead of three
  for the side tests. The headline is never cut.
- **The agent** (notebook 06) needs an OpenAI key in the `OPENAI_API_KEY` environment variable; it is
  never written to a file or the repository. The model is set at the top of the notebook (`gpt-6-luna`
  at medium reasoning effort, as in P6). A call that fails for a passing reason is retried; any other
  failure stops the notebook without saving that run. Try one flight first. On Travis's computer it needs
  from Drive's `outputs/`: `splits/`, `tile_specs.json`, `survey_blend.json`, and `scores/<survey run>/`
  (`val` and `amlid-test`) and `scores/amlid-may-seed0/` (`val` and `amlid-test-january`), the survey run
  being `amlid-rgb-seed0`, `amlid-b20-seed0` or `amlid-thermal-seed0` as `survey_blend.json` says; it lists
  any that are missing. Reference answers filled for an earlier model's flags are refused.
- **What to copy back.** From Drive's `outputs/` into this repository's `outputs/`: `tables/`, `figures/`,
  `histories/`, `runs.csv`, `baseline_runs.csv`, `timing.json`, `checks/`, `tile_specs.json`,
  `survey_blend.json`, `gan_summary.json`, `survey/` (model cards, sheets, the reference answers, agent
  runs, registers and sign-off sheets) and `vehicle/`. The CNN's weights (`models/`, 39 files of 18.8 MB,
  733 MB in all) stay on Drive, as do the checkpoints, the tile scores and the datasets. Everything else on
  this list is committed here, from Travis's runs.
- **YOLO26's predictions** come from the comparison repository as gzipped CSV files (`.csv.gz`, one per
  run and head); in Colab its notebook 02 writes them to Drive's `outputs/yolo/`, which notebooks 05 and
  07 read. Elsewhere, put them in `outputs/yolo/` before those notebooks.

**Environments.** `requirements.txt` is `pip freeze` of a Colab CPU runtime, taken on 2026-12-10 in the
runtime that re-ran notebook 07 (Python 3.13.18). It pins Colab's own package (`google-colab`, from a file
inside Colab's runtime) and PyTorch's Linux CPU wheels by URL, so it records that runtime and will not
install outside Colab. The notebooks use the packages Colab provides, and each prints the versions of
Python, PyTorch and its main packages, and the GPU, when it starts; the GPU runtimes' full package lists
were not recorded. `requirements-local.txt` is `pip freeze` of the environment on Travis's computer that
runs notebook 06 (Windows, Python 3.13.5); install that one outside Colab.

### Locally, and the smoke runs

```bash
python -m pip install -r requirements-local.txt  # the environment that runs notebook 06
python -m pytest                               # the package's tests (pyproject.toml adds -q)
SMOKE=1 python tools/run_smoke.py              # every notebook on a few real frames, one epoch, on CPU
python tools/build_notebooks.py                # rebuild notebooks/*.ipynb from notebooks/src/*.py
jupyter nbconvert --to notebook --execute notebooks/08_results.ipynb --output-dir notebooks/executed
```

The last line makes the executed copy of notebook 08 (it needs Jupyter, as in Colab).

Smoke mode reads AMLID from `data/` (or the folder in `MINESPOT_DATA`), reads a few SULAND frames from
Hugging Face by HTTP range requests, and writes to `outputs/smoke/`. It uses stand-ins where a full run
needs something it cannot have: YOLO26 predictions made from the labels with noise, a scripted agent,
and reference answers from the rules. Its numbers mean nothing; it shows that the code runs end to end.

## Data and licences

- **AMLID** (Gallagher and Oughton, [arXiv:2512.18738](https://arxiv.org/abs/2512.18738)), Zenodo record
  [18001447](https://zenodo.org/records/18001447) (DOI 10.5281/zenodo.18001447), file
  `landmine_final - Copy.7z`, 2,023,555,007 bytes, MD5 `2d24d2acc7e67bf55d48a5f5c5d508fb`; CC BY 4.0.
  Drone frames of inert simulants at one site in eleven RGB–thermal blends, with Pascal VOC boxes in four
  classes (anti-personnel and anti-tank, metal and plastic). Only the published test split carries an
  altitude; for training frames the altitude band (5–10 m or 15–20 m) is inferred from item size, and its
  accuracy on the labelled test frames is reported.
- **SULAND v2** (Lekhak et al., [arXiv:2607.28996](https://arxiv.org/abs/2607.28996)), Hugging Face
  [`SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset`](https://huggingface.co/datasets/SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset)
  at revision `36f054cd593804decac44666a7c721b2106b7cff`; CC BY 4.0. Ground-level video frames of PFM-1
  and PMA-2 surrogates; Italy for training, validation and testing, the US sequences as the shifted test.

Downloads are checked by size and checksum. After a passing failure (a server error, a refusal for too many
requests, a dropped or timed-out connection) they wait and try again, up to five times over about 12 minutes,
resuming where they stopped. SULAND's 16.7 GB image archive is copied first from a cache folder when one holds
it: `MINESPOT_CACHE` if set, else `camera-mine-detection/cache/` on Drive in Colab; Hugging Face is the fallback,
and so is a cached copy that fails its SHA-256 check. On 2026-12-07 Hugging Face answered "502 Bad Gateway"
partway through notebook 03's download, so notebook 03 and the comparison's notebook 02 read a checked copy
from Drive's cache: the same archive, by its SHA-256.

The datasets, tiles and checkpoints are not in this repository.

## The comparison: YOLO26

YOLO26 (Ultralytics) is a disclosed external comparison, not part of the system. It lives in its own
public repository, [`camera-mine-detection-yolo26`](https://github.com/travisrcarlson/camera-mine-detection-yolo26), under AGPL-3.0 as Ultralytics requires; this
repository never imports Ultralytics and only reads YOLO26's exported predictions, scored with the same
flags, halo and thresholds rule as the CNN. The comparison is asymmetric, and says so: YOLO26 starts from
COCO-pretrained weights, the CNN from scratch.

## Who did what

Travis Carlson decided what was built and why. The concept is his, from his field background in explosive ordnance
disposal and combat engineering: a survey drone over ground already suspected of mines, a camera ahead of a vehicle,
and a person who checks every flag. From the options set out for him, he chose a CNN trained for the project as the
system, with YOLO26 as a disclosed comparison; what makes a flag "verify first"; the 80% recall bar for a re-fly; and
the vehicle's cap of about one false stop every three minutes. He approved the design, its three changes during the
build, the paper's outline and every push; gave the reference answers for the survey's 36 flights and 72 flags; ran
the agent on his computer with his own key; and on December 23 trained the survey model again himself, with a test of
camera height that was his idea.

He worked with an AI assistant, Claude (Anthropic), which set out the options, wrote the package, the notebooks and the
tests from that design, and drafted the paper and its supplement from his outline, decisions and answers. Every graded
run used Travis's own Colab account and GPU budget and was started at his word, most of them by Claude in his browser.
His runs are the ones committed and reported.

## Limits

- Seeded inert items at one site (AMLID) and two surrogate types (SULAND); surface items only, and AMLID's frames were
  all taken in daylight.
- The two datasets differ in ground and mine types as well as in the camera, so the camera move measures the whole
  move, not the camera's height and angle alone.
- The vehicle use is emulated on ground-level video, not filmed from a vehicle.
- The altitude band of AMLID's training frames is inferred, not labelled; the model card's conditions are
  season, time of day and altitude band.
- AMLID's test frames sit inside the training sequences, about 2 s apart: notebook 01 reports each
  evaluation frame's distance to the nearest training frame, notebook 05 the headline by that distance,
  and a guard-band run leaves out training frames within 2 frames of an evaluation frame.
- The four-channel stack (RGB with thermal) is exploratory: in a check of 40 AMLID frames, the four from
  one sequence had the thermal image offset from the RGB image by 2 to 5 pixels (notebook 01 repeats the
  check and lists offset sequences).
- Scores on these data are not field performance, and nothing here supports a decision to release land.
