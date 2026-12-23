---
type: synthesis
synthesis_type: decision
project:
  - p7
created: 2026-12-01
updated: 2026-12-02
sources:
  - "[[Source - P7 Project Brief]]"
  - "[[Source - P7 Rubric]]"
  - "[[Source - Academic Integrity and Responsible Use]]"
tags:
  - msc
---

# P7x Design

> [!note] This copy
> The design as it stood on 2026-12-02, before the build, with one line added later: the finer threshold grid of the vehicle's stop rule (2026-12-09).
>
> The build changed three things, each accepted or confirmed by Travis on 2026-12-05. Each tile at or above the threshold is a flag of its own, since joined tiles merged neighbouring items (`extras/flag_rule_check.py`), and tiles that hold an item off-centre are trained as "no item" rather than left out. The model card has 12 conditions, with the altitude in two bands inferred from item size, since AMLID's training frames carry no altitude. And YOLO26 reads AMLID's frames at their own width, `imgsz=640`; its ablations were left out later, at his word, to fit the runs on one L4. Two of its statements were corrected later: P6's saved runs average 32 seconds, not 37, and a few of the largest items lie whole in no tile. The paper and its supplement describe the system as built.
>
> What was then done, and by whom, is in the README's "Who did what": every graded run used Travis's own accounts and was started at his word, most of them by Claude in his browser.

> [!note] Project 7x
> This is the design of Project 7x, an option for P7, defended by Project 8x ([[P7 Industry-Integrated AI Systems Synthesis#Options]]). Its drafts are in `03-outputs/p7-ai-systems-synthesis/drafts/project-7x/`, with Travis's answers in `P7x interview.md`. The research behind it is on [[P7x Research]].

## Question or decision
How is Project 7x built? On 2026-12-01 Travis asked what could be built with the Colab GPUs that come with his Google AI Ultra plan, including the RTX PRO 6000 Blackwell (the "G4", 96 GB), and asked for "project 7x and 8x built around this" (`P7x interview.md`, question 3). From Claude's four proposals he chose the drone survey assistant ("lets do 1", question 5), said where it would be used (question 6), chose to build both uses in full ("lets do 2", question 7), and chose his own model as the system with YOLO26 as a disclosed comparison ("lets do 1 with YOLO26", question 9). A separate Claude session then read the draft as a builder would (an AI reading, not an outside review); Travis answered the four questions it raised that were his to settle (questions 11 to 14), and Claude settled the rest (see Calls made by Claude). This page is the full design, for Travis's approval; the steps go in a P7x Implementation Plan once it is approved.

## Answer

### Intent
- **Why:** a P7 option where the GPU does real work, in the capstone's industry, humanitarian mine action ([[overview]]).
- **What:** a camera system that flags likely surface mines, used two ways, in Travis's words (question 6): when "we deploy the drone in the first place we already suspect a minefield", and as a camera "deployed in front of vehicles", from a drone flying ahead or "something static sitting on top of a vehicle".
- **The question 7x answers:** Travis expects the vehicle use "could use the same kind of setup" (question 6). 7x builds one pipeline for both cameras and measures what moving the camera costs. Claude's research of 2026-12-01 found no published landmine study that moves a model from a drone to a ground-level camera ([[P7x Research]]).

### Goals, non-goals and anti-goals
**Goals**
- Both uses run end to end on public data: the survey use ends in an evidence register that the team leader signs; the vehicle use ends in STOP decisions.
- The cost of moving the camera is measured: drone to ground and ground to drone; AMLID's altitude, season and time-of-day shifts; SULAND's Italy-to-USA shift; for Travis's own model and for YOLO26.
- At least five earlier projects are integrated explicitly (P2 to P6, with P1's data checks); the rubric asks for at least three ([[Source - P7 Rubric]]).
- The GPU is used where it matters: YOLO26 at full frame size, the GAN at 128 × 128, repeated seeds.
- A paper that meets P7's rubric (1,500–2,000 words, seven sections, APA 7), with a supplement for the detail, as in Project 7a.

**Non-goals**
- A product for the field, real-time hardware or a vehicle trial: the vehicle use is emulated on recorded ground-level video.
- Buried mines: both datasets hold surface-laid items only.
- Telling mine types apart beyond the datasets' categories.
- Beating published scores; feeding Project 7a's twin; collecting data; any operator data.

**Anti-goals** (failures even if the code works)
- Any output that says ground or a route is safe or clear.
- A flight with no flags used to cancel or reduce land.
- An unverified flag recorded as direct evidence.
- A threshold or setting chosen on test data, or a camera-move drop left out of the paper.
- YOLO26 becoming part of the system, or Ultralytics code entering the main repository.
- Technical detail on munitions beyond the datasets' categories.

### Constraints
- **Course rule:** "This project uses only the tools, techniques, and frameworks you have already used throughout the capstone. No new technologies are introduced." ([[Source - P7 Project Brief]]). The system uses only what P1 to P6 used: Python; PyTorch without torchvision (P4's `requirements.txt` lists `torch` and no vision library, read on GitHub on 2026-12-01); Pillow, NumPy, pandas, Matplotlib, SciPy, scikit-learn; the OpenAI library. YOLO26 (Ultralytics) is new, so it runs only as a disclosed comparison in its own repository. Colab is a hosted Jupyter runtime for the same kind of notebooks; the paper says so. AMLID ships as a `.7z` file, unpacked with the 7-Zip command-line tool, outside the project's code.
- **Integrity:** "your code, models, agents, and workflows are implemented and run by you" ([[Source - Academic Integrity and Responsible Use]]). Travis makes every graded run (see Work split).
- **Data:** public and openly licensed, downloaded by script, never redistributed; no operator data on consumer Colab. Business level: the datasets' categories only (anti-personnel or anti-tank, metal or plastic; SULAND's two surrogate types by name only, as in P5).
- **Compute:** Colab compute units under Google AI Ultra; users report the G4 at about 9 to 10 units an hour ([[P7x Research]]).
- **Paper length:** 1,500–2,000 words for two uses and a comparison, so the detail goes to a supplement.
- **Vault:** code in repositories outside OneDrive ([[CLAUDE#Projects]]).

> [!question] Is the G4 available on Travis's account?
> In August 2026 a Colab team member wrote that G4 and H100 runtimes were "only available to Pro+ users for the time being"; users have since reported a G4 under AI Pro and AI Ultra ([[P7x Research]]). Travis checks in Colab before the plan's GPU steps. Fallback: an A100 or L4; only YOLO26 at full frame size and the GAN need large memory.

> [!question] Will the examiner accept YOLO26 as a disclosed comparison?
> The course rule above cannot be checked with Udacity in advance. The paper and both READMEs state that YOLO26 is an external comparison, not part of the system, as Project 7a disclosed its application ([[P7 Design]]).

### Approaches considered
| Decision | Options | Chosen | Why |
|---|---|---|---|
| The project (question 5) | 1 drone survey assistant; 2 generated images that help; 3 offline evidence reviewer on an open-weight model; 4 range safety, people and boats in a danger area | 1 | Stays in mine action; uses five earlier projects; the GPU trains on full-size drone frames |
| Scope (question 7) | Drone system plus one vehicle experiment; both uses built in full; vehicle only | Both in full | Covers both uses Travis described; about twice the data work, and a supplement for the paper |
| Detector (question 9) | Own CNN as the system, YOLO26 as a comparison; YOLO26 as the system; no YOLO run, published results only | Own CNN, YOLO26 comparison | Keeps the system inside the course rule; shows whether the camera-move drop also hits a modern detector |
| Thermal (Claude's call) | AMLID's own RGB–thermal blends as an axis for both models; YOLO26 on four-channel images; the own CNN on a four-channel stack | Blends as the headline; the own CNN's stack exploratory | YOLO's four-channel route needs TIFF files and has no documented weight transfer; the blends are the dataset's own fusion ([[P7x Research]]) |
| Vehicle data (Claude's call) | SULAND v2; MineInsight; a forward-looking vehicle dataset | SULAND v2; MineInsight optional | No public labelled forward-looking vehicle dataset was found; SULAND is ground-level video under CC BY 4.0; MineInsight is CC BY-NC-SA 4.0 and filmed sideways from a robot arm ([[P7x Research]]) |
| YOLO26's licence (Claude's call) | A separate AGPL-3.0 repository; a folder in the main repository; YOLO as a dependency of the main repository | Separate repository | Ultralytics reads AGPL-3.0 as covering the "entire project"; a separate repository that exports only predictions keeps the question out of the main repository ([[P7x Research]]) |

### Problem and users
- **Survey use.** A survey team flies a drone over an area already suspected of contamination. IMAS 07.11 (second edition, 16 January 2026) counts camera drones as non-intrusive, and separates direct evidence, which confirms explosive ordnance, from indirect evidence, which suggests it ([[P6 Land Release Sources]]). So a flag from 7x is indirect evidence until a person verifies it: after verification it can help set the area's boundary; it never supports cancellation or reduction. The user is the survey team leader, who decides what to verify. Operators already work this way: HALO's drone images in Ukraine resolve about 1 cm per pixel, and AI output there is backed up by traditional survey ([[P7x Research]]).
- **Vehicle use.** A camera on a vehicle, or on a drone flying ahead, watches the ground in front. A flag means STOP and a person checks; the camera never says the route is clear. Military countermine systems have used forward-looking sensors the same way, as early warning in front of slower detectors, and IMAS 09.50 says routes should be taken by passenger vehicles only if "assessed as safe" ([[P7x Research]]). The user is the vehicle commander.
- **Why AI:** a flight yields hundreds of frames with small items in them; a model reads every frame the same way, and its error rates can be measured by condition before anyone relies on it.

### Data
| Use | Dataset | Licence | What it holds |
|---|---|---|---|
| Survey (drone) | AMLID ([Zenodo record 18001447](https://zenodo.org/records/18001447); [Gallagher and Oughton](https://arxiv.org/abs/2512.18738)) | CC BY 4.0 | 12,078 JPEG images with Pascal VOC boxes in four classes (AP-metal, AP-plastic, AT-metal, AT-plastic); 21 inert simulants, surface-laid, at one site in Kansas; a DJI Inspire 2 at 5, 10, 15 and 20 m, in January and May, after sunrise, at noon and before sunset; each frame in 11 RGB–thermal blends from 0% to 100% thermal; published split of 10,758 training and 1,320 test images; one 2.0 GB `.7z` file (MD5 `2d24d2acc7e67bf55d48a5f5c5d508fb`) |
| Vehicle (proxy) | SULAND v2 ([Hugging Face](https://huggingface.co/datasets/SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset); [Lekhak et al.](https://arxiv.org/abs/2607.28996)) | CC BY 4.0 (checked for P5, [[P5 Generative AI Applications]]) | 33,771 ground-level RGB video frames (1440 × 1920) of PFM-1 and PMA-2 surrogates, filmed with an iPhone 13 Pro mounted on a demining robot at 6 frames per second ([Vivoli et al., 2024](https://mdpi.com/2072-4292/16/4/677)); in sequence folders: Italy for training (22,756 frames), validation (2,836) and test (3,743), and ten US sequences (4,436) held out; 12,433 boxes; about 72% of the Italian training frames hold no item; v2 labels only, since v1's US class IDs were inverted |
| Vehicle (optional stress test) | MineInsight ([GitHub](https://github.com/mariomlz99/MineInsight)) | CC BY-NC-SA 4.0 | RGB from a robot arm on a ground vehicle; 15 inert mines and 20 everyday objects; used or not, decided after the main runs |

Not used: the Demining Research Community's seeded field ([Zenodo record 19100554](https://zenodo.org/records/19100554)), CC BY 4.0, because its record lists no target labels and most of its items are buried ([[P7x Research]]).

Checks before any training, P1's habit of checking data first ([[P1 Design]]):
- Checksums, file counts and AMLID's frame × blend structure. Claude's arithmetic: 12,078 = 1,098 frames × 11 blends, and the published test split = 120 frames × 11; confirmed by grouping file names.
- Alignment: whether each blend equals the 0% and 100% images mixed at its level; if it does, the 0% and 100% images are pixel-aligned.
- Box sizes in pixels per altitude (AMLID) and per sequence (SULAND); they set the tile sizes.
- Near-duplicate frames across splits by image hash, as in P4 ([[P4 Design]]); results also reported without them.
- Splits by frame, never by image: all 11 blends of a frame stay in one split; SULAND splits by sequence folder.
- SULAND's frame order: whether v2 keeps every frame of the 6-per-second videos (gaps in the frame indices), so that warnings can be given in seconds as well as frames. The original paper counts 47 Italian and 11 US videos, the v2 release 45 and 10 folders ([[P7x Research]]); the counts are checked against the files. The paper gives no camera height or angle, only that slopes of three steepness levels were filmed, so the vehicle use is a ground-level proxy, not a measured vehicle geometry.

### How it works
One pipeline, two uses:
1. **Tiles.** Each frame is cut into overlapping tiles, sized from the measured boxes, with a stride of half a tile so every item sits whole in at least one tile. A tile is positive when a box centre falls in its central part; tiles that cut an item without its centre are left out of training.
2. **Tile classifier (P4).** A CNN written in full in PyTorch, of P4's design (blocks of convolution, batch normalisation, ReLU and pooling, then global pooling, dropout and a linear layer), made wider and deeper as the GPU allows, trained from scratch with P4's practice: class-weighted loss, a cosine schedule and fixed seeds, with background tiles sampled as P5 sampled background squares ([[P4 Design]], [[P5 Generative AI Applications]]). It answers "mine or not" for each tile; results are broken down afterwards by the category of each matched item.
3. **Flags.** Tiles above a threshold are joined into groups on the tile grid; each group becomes one flag at its score-weighted centre, scored by its highest tile.
4. **Survey use:** a flight's flags go to the agent and the evidence register (below).
5. **Vehicle use:** each frame's flags go to the stop rule (below).
6. **Baseline floor (P3).** Logistic regression and gradient-boosted trees from scikit-learn, as in P3, on simple features of each tile (colour and contrast statistics, edges, and thermal contrast where there is thermal), through the same flags and the same scoring ([[P3 Design]]). Every model has to beat it.
7. **Generated tiles (P5).** A class-conditional GAN of P5's design at 128 × 128 makes extra anti-personnel tiles, the rare and hard class. A controlled test: real tiles only against real plus generated, at the same number of training steps; generated tiles never in validation or test; colour and JPEG compression matched; and P5's check of whether a small CNN can tell generated from real, reported with the result ([[P5 Generative AI Applications]]). The research expects modest gains at most ([[P7x Research]]). In scope, and the first part dropped if compute or time runs short.
8. **Thermal.** AMLID's blends at 0% (RGB only), 20% (the published sweet spot) and 100% (thermal only), for both models. The own CNN also tries RGB and thermal as four input channels if the alignment check passes, labelled exploratory.

### The survey use: agent and evidence register (P6)
- **Survey model:** the own CNN trained on all of AMLID's training conditions, at the blend with the best validation recall at 1 false flag per image, chosen before any test run.
- **Model card:** for each condition (altitude × season × time of day), whether it was in the training data, and its recall and false flags per image at the operating point, measured on the validation frames, with intervals.
- **Flights:** a flight is the test frames of one condition: the 24 flights of AMLID's test split through the survey model, and the 12 January flights again through the May-only model of the season test, so the agent also meets conditions its model never trained on; 36 flights, three agent runs each.
- **Agent:** one agent built like P6's: OpenAI tool calling through the OpenAI library, no framework, a step limit and a fallback ([[P6 Design]]). Tools: read the flight record (conditions and frames); list the flags with their scores and positions; look up the rules (short paraphrases of IMAS 07.11 and 08.10, and the model card's table of tested conditions with recall and false flags by condition); log a register entry; check a proposal; submit.
- **Register entry for each flag:** where (frame and position), score, the flight's conditions, model version, evidence class "indirect, unverified", the condition's standing on the model card, and a proposed next step: verify first or verify. A summary of the flight for the team leader: what was flagged, how the model performs in this condition, and the next steps, including any re-fly. IMAS 07.11 asks for what was found, where and when to be recorded, and for the performance of survey assets against each kind of item ([[P7x Research]]).
- **Condition rules (per flight):** a condition missing from the model's training data marks every flag "untrained condition"; a trained condition whose validation recall is below the bar marks every flag "below the bar"; either way the flight proposes a re-fly in a condition that meets the bar, and its flags still go into the register to be verified.
- **The bar** (Travis, 2026-12-02; `P7x interview.md`, question 13): a condition meets the bar when its validation recall is at least 80% at 1 false flag per image.
- **Priority floor** (Travis, question 12, "Score and condition"): a flag is "verify first" when its score is in the band where validation precision is at least 90% (Claude's setting) and its flight's condition meets the bar; otherwise "verify". The agent may raise a flag to "verify first", never lower it, as 7e's agent could raise an urgency but not go below the floor ([[P7e Design]]).
- **Coded check (veto):** never cancellation, reduction, "clear" or "safe"; every flag above the threshold appears in the register; the evidence class stays indirect until a person verifies; the condition rules and the priority floor hold. A vetoed proposal goes back to the agent; if it runs out of steps, every flag goes out at the floor and the flight is marked for the team leader, as in 7e.
- **Rules alone:** the same flights through the condition rules and the priority floor without the agent, to show what the agent adds, as in 7e. The agent's own work is what rules cannot do: joining flags that show one item in several frames, noting patterns such as flags in a line, and writing the summary.
- **Reference answers:** once the survey model is frozen and its flags exported, and before the agent runs, Travis sets the next step for each of the 36 flights, and verify first or verify for the three highest-scoring flags of each of the 24 main flights. He sees what the agent sees, the flight's sheet (conditions, the model card's row, the flags with scores and positions), with no frames and no labels, so that agreement compares two readings of the same evidence. Any retraining after that means new reference answers.
- **Sign-off sheet:** the register and summary with the veto record, for the team leader to sign.

### The vehicle use: stop rule
- Each SULAND sequence is played in frame order (frames ordered by the index in the file name, with uneven gaps checked).
- **Rule:** STOP when a flag above the threshold falls in the same coarse image cell in at least k of the last n frames. No language model: in P6 an agent's run took about 37 seconds on average (42 runs in 26 minutes), and a stop has to be immediate and the same every time ([[P6 Design of Autonomous and Semi-Autonomous Agentic Workflows]]). The same rule runs on YOLO26's per-frame outputs, so only the per-frame scorer differs.
- **Operating point** (Travis, 2026-12-02; `P7x interview.md`, question 14): threshold, k and n chosen on the Italian validation sequences only, then frozen for every test: the highest detection rate with at most 1 false stop per 1,000 frames, about one every three minutes at 6 frames per second. The full trade-off curve is reported as well. The threshold grid is refined near the top scores (Travis, 2026-12-09, question 29): the first run's grid, 40 quantiles of all validation scores, left no threshold between the 873rd-highest validation tile and the highest.
- **Stop log:** each STOP with its frame, cell and score, for review after the drive.

### The comparison: YOLO26
- **Where:** a separate public repository under AGPL-3.0 holds every Ultralytics notebook, configuration and any weights; the main repository takes in only its exported predictions as CSV files ([Ultralytics licensing](https://www.ultralytics.com/license); [[P7x Research]]).
- **Version:** one Ultralytics 8.4 release, 8.4.204 or later (built-in tiling), pinned and recorded. YOLO26 was released on 14 January 2026; YOLO27 so far has only a waitlist ([[P7x Research]]).
- **Models and settings:** YOLO26s on both datasets and YOLO26m as a second size on AMLID, trained as one class ("mine") to match the tile classifier; COCO-pretrained, as published, an asymmetry with the from-scratch CNN that the paper states.
  - AMLID: full frames at `imgsz=1920`, since in Ultralytics' tiling benchmark on 1920 × 1080 drone frames it matched or beat every tiling setting; ablations with `tile=640` and with the P2 small-object head ([Ultralytics tiling guide](https://docs.ultralytics.com/guides/high-resolution-tiling)).
  - SULAND v2: first a replication of the published YOLO26s row (`imgsz=640`, 100 epochs, batch 16, seed 42, two classes), then the one-class runs; an optional run at `imgsz=1280`.
  - The default head with NMS for the headline; `nms=False` as a disclosed real-time variant.
- **Published context:** on SULAND v2, YOLO26s scored 0.888 mAP@50 on the Italian test and 0.315 on the US sequences, with a recall of 0.188 there ([Lekhak et al.](https://arxiv.org/abs/2607.28996), via [[P7x Research]]). 7x repeats this, then adds the drone–ground moves and AMLID's shifts.
- **Outputs saved:** predictions at a confidence floor of 0.001 for every evaluation image (image, box, confidence, class, head, tile setting); `args.yaml` and `results.csv`; the versions of Ultralytics, PyTorch and CUDA and the GPU's name.

### Compute plan
- **Never cut (the headline):** the camera-move matrix, the three blends, the survey flights and the stop rule, with three seeds each for the own CNN and YOLO26s.
- Each configuration is timed for one epoch before its full run, and the total is kept within one month's Colab units, which Travis reads in Colab. Users report that units expire 90 days after they are granted ([[P7x Research]]).
- The notebooks loop over configurations and seeds, with checkpoints, so that Travis starts a few sessions, not every run.
- If the timings show the runs will not fit, parts are cut in this order: the GAN; YOLO26's tiling and P2-head ablations; YOLO26m; the own CNN's four-channel try; YOLO26's models for AMLID's shifts; then one seed instead of three for the side tests.

### Evaluation
The comparisons below are fixed in this design before any run.
- **One measure for both systems:** every detection becomes a point flag (a box's centre, or a flag's centre); an item counts as found when a flag falls within a halo around it, with at most one hit per item; other flags are false flags. The halo in pixels is fixed per dataset before any result is seen. Reported as recall against false flags per image, with recall at 0.1 and 1 false flag per image, after the forward-looking landmine detection literature, which reports detection against false alarms with a scoring halo ([[P7x Research]]). False flags per square metre for AMLID only as an approximation, since its camera's lens is very wide.
- **Thresholds** are set on validation data only and frozen for every test, the shifted ones included; the full curves are reported as well.
- **The camera move (the headline):** a train-on, test-on matrix, class-agnostic, for the own CNN and YOLO26s: trained on AMLID RGB or on SULAND Italy; tested on AMLID's test split, SULAND's Italian test and SULAND's US sequences. For the drone–ground moves, a second version rescales the test frames so that the items' median size in pixels matches training, which separates the change in size from the change in look.
- **AMLID shifts:** trained at 5–10 m and tested at 15–20 m; trained on May and tested on January; trained at noon and tested before sunset; each against a model trained in the test condition.
- **Survey use:** recall and false flags by altitude, season, time of day and blend; recall by category (anti-personnel against anti-tank); the agent against Travis's reference answers and against the rules alone, with its vetoes and its consistency over three runs per flight; cost.
- **Vehicle use:** detection rate per item encounter; warning frames (from the first STOP to the item's last labelled frame); the share of items stopped for before they leave view; false stops per 1,000 frames; the k-of-n trade-off; for Italy, the US sequences and the drone-trained model.
- **Uncertainty (P2):** three seeds per configuration (mean and range), and 95% intervals from resampling test frames (AMLID, by frame across its blends) or whole sequences (SULAND), as P4 resampled photos ([[P4 Design]], [[P2 Design]]). Comparisons between the two systems are paired on the same test frames.
- **Failure cases:** at least one discussed in the paper, as the rubric asks ([[Source - P7 Rubric]]); the camera move is the one expected.

### Earlier projects
| Project | What 7x takes |
|---|---|
| P4 | The tile classifier: a CNN written in full in PyTorch, its training practice, resampled intervals and the near-duplicate check ([[P4 Design]]) |
| P5 | The GAN at 128 × 128 for rare tiles, and its finding and check that a classifier can learn "generated against real" ([[P5 Design]]) |
| P6 | The agent, its tools, the evidence register, the coded veto and the sign-off sheet ([[P6 Design]]) |
| P3 | The baseline floor, baseline-first practice and group splits ([[P3 Design]]) |
| P2 | Pre-specified comparisons, tests and intervals ([[P2 Design]]) |
| P1 | Checked data: checksums, manifests and counts before any model ([[P1 Design]]) |

### Artifact, repositories and environment
- **Main repository** (proposed name `camera-mine-detection-project`, public): a small package (tiling, the CNN, flags, scoring, register, stop rule) with tests; notebooks for data and checks, training (Colab GPU), evaluation (CPU), the survey agent (Travis's computer, his key) and the vehicle stop rule (CPU); figures; the registers and sign-off sheets; both systems' predictions; `README.md`; `requirements.txt`; the paper, `module_summary.pdf`, and its supplement.
- **Comparison repository** (proposed name `camera-mine-detection-yolo26`, public, AGPL-3.0): the YOLO26 notebooks, the dataset files for Ultralytics, the label conversion (Pascal VOC to YOLO in the standard library), the run records and the exported predictions.
- Both created in Travis's browser with his OK for the click, and cloned outside OneDrive ([[CLAUDE#Projects]]).
- **Colab:** the first cell prints PyTorch's version and CUDA build and checks that the GPU's architecture is supported (sm_120 for the G4); installing packages never replaces Colab's PyTorch; data are unpacked to the runtime's disk each session; checkpoints and outputs go to Google Drive so that a run resumes after a disconnect; each configuration is timed for one epoch before its full run, and the total is checked against Travis's units.
- **Not shipped:** the datasets and tiles, and any YOLO weights in the main repository; the own CNN's weights are small and are shipped.

### Work split and integrity
As in P6, Project 7a and 7e: Claude writes the package, the notebooks and the tests, and runs them on small samples on CPU in its workspace, which has no GPU. Travis runs every GPU notebook in his own Colab and the agent with his own key on his computer; his runs are the ones committed. Claude does not drive Colab through its MCP server, so the runs stay his. The paper's AI-use statement says who did what, and the defense tests his understanding ([[Source - Academic Integrity and Responsible Use]]).

### Ethics and safety
- Never "clear" or "safe": the survey veto and the STOP-only rule.
- Evidence: a flag is indirect evidence until a person verifies it, and the absence of flags is not evidence ([[P6 Land Release Sources]]).
- Limits stated: seeded inert items at one site (AMLID) and two surrogate types (SULAND); surface items only; the vehicle use emulated on ground-level video, not from a vehicle; scores on these data are not field performance.
- Over-reliance: the sheet shows the tested conditions and the error rates beside each flag.
- Dual use: a mine detector built for survey and protection, on public data, at category level only.
- Generated tiles labelled as generated and used only in the ablation's training.
- Licences: CC BY 4.0 data attributed; MineInsight's NC-SA terms if it is used; YOLO26 under AGPL-3.0 in its own repository.

### Left to the builder
Tile sizes and strides per dataset, from the measured boxes; the CNN's width and depth within P4's family; schedules, batch sizes and epochs; the halo radius in pixels, fixed before results; the defaults for k and n; how flags are joined across overlapping frames of a flight; the form of the reference answers, agreed with Travis; the rescaling method for the camera-move test; the GAN's layers at 128 × 128; reading SULAND by HTTP range, as in P5, or unpacking it; the boundaries between notebooks, and file formats.

### Calls made by Claude
For Travis to check while reading: the survey model (the own CNN on all training conditions, at the blend that scores best on validation); the 12 January flights through the May-only model, so the agent meets untrained conditions; the condition rules applied per flight; precision of at least 90% for the "verify first" score band; reference answers set after the survey model is frozen, from the agent's own sheet, with no frames or labels, for 36 flights and the top three flags of the 24 main flights; the compute plan and its order of cuts; the thermal route, SULAND as the vehicle proxy, and YOLO26 in its own repository (see Approaches considered); the proposed repository names.

## Evidence
Travis's answers in `03-outputs/p7-ai-systems-synthesis/drafts/project-7x/P7x interview.md`, questions 1 to 14; Claude's research of 2026-12-01, kept on [[P7x Research]] with its sources; P4's `requirements.txt` on GitHub, read on 2026-12-01; P1 to P6 from their design pages; the brief and the rubric from [[Source - P7 Project Brief]] and [[Source - P7 Rubric]].

## Implications
- **Submission** (Travis, 2026-12-02; `P7x interview.md`, question 11, "Hold 7a, pick after 7x's results"): Project 7a stays ready and unsubmitted until 7x's headline results are in; then Travis submits the stronger option, since once one P7 option is submitted, no other can be. Project 7e's design stays approved ([[P7 Industry-Integrated AI Systems Synthesis#Options]]).
- Project 8x, the defense, is designed once 7x has results ([[P8 Professional Industry Defense#Options]]).
- A P7x Implementation Plan sets the order and who does each step, once this design is approved.
