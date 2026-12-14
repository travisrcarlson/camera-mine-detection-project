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

## The earlier projects in this one

All six earlier projects of the capstone contribute; P4, P6 and P2 shape the system most (the paper's
Integration Rationale). The code here is written for this project; what each earlier project gives is a
method, a check or a lesson.

| Project | Udacity title | What 7x takes | Where it is here |
|---|---|---|---|
| P1 | AI Programming Foundations Project | Checked data: checksums, manifests and counts before any model | `minespot/data/checks.py`; `01_data_checks` |
| P2 | Conduct a Statistical Analysis Using Python | Comparisons, tests and intervals fixed before the runs | `minespot/stats.py`; `05_evaluate` |
| P3 | Applied Machine Learning: Model Design, Training, and Performance Evaluation | The baseline floor, baseline-first practice and group splits | `minespot/baseline.py`; `03_baseline` |
| P4 | Deep Learning Systems | The tile classifier: a CNN written in full in PyTorch, its training practice, resampled intervals and the near-duplicate check | `minespot/model.py`, `minespot/train.py`; `02_train` |
| P5 | Generative AI Applications | The GAN for rare anti-personnel tiles, and the check that a classifier can tell generated tiles from real ones | `minespot/gan.py`; `04_gan` |
| P6 | Design of Autonomous and Semi-Autonomous Agentic Workflows | The agent, its tools, the evidence register, the coded veto and the sign-off sheet; and where an agent does not belong, so the vehicle runs a coded rule | `minespot/survey/`; `06_survey` |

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
   classifier right on every tile would have found about a quarter of the test items.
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

## How to run

Run the notebooks in order. Each one starts by cloning this repository in Colab (or finding it locally),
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
  `models/` (the CNN's best weights), `histories/`, `runs.csv`, `checks/`, `tile_specs.json`,
  `survey_blend.json`, `gan_summary.json`, `survey/` (model cards, sheets, the reference answers, agent
  runs, registers and sign-off sheets) and `vehicle/`. Checkpoints, tile scores and the datasets stay out.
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
python -m pytest -q                            # the package's tests
SMOKE=1 python tools/run_smoke.py              # every notebook on a few real frames, one epoch, on CPU
python tools/build_notebooks.py                # rebuild notebooks/*.ipynb from notebooks/src/*.py
```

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
public repository, `camera-mine-detection-yolo26`, under AGPL-3.0 as Ultralytics requires; this
repository never imports Ultralytics and only reads YOLO26's exported predictions, scored with the same
flags, halo and thresholds rule as the CNN. The comparison is asymmetric, and says so: YOLO26 starts from
COCO-pretrained weights, the CNN from scratch.

## Who did what

Claude (Anthropic) wrote the package, the notebooks and the tests from Travis Carlson's approved design,
and ran them on small samples on CPU (the smoke runs). Travis runs every GPU notebook in his own Colab and
the agent with his own key on his computer; his runs are the ones committed and reported. The paper's
statement on the use of AI tools says the same.

## Limits

- Seeded inert items at one site (AMLID) and two surrogate types (SULAND); surface items only.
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
