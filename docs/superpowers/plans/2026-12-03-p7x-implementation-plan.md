---
type: synthesis
synthesis_type: plan
project:
  - p7
created: 2026-12-03
updated: 2026-12-03
sources:
  - "[[Source - P7 Project Brief]]"
  - "[[Source - P7 Rubric]]"
tags:
  - msc
---

# P7x Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Project 7x as two repositories: a camera mine-spotting system (Travis's own tile classifier, an agent and evidence register for drone survey, a STOP rule for the vehicle use, and the evaluation of the camera move), and a separate YOLO26 comparison, ready for Travis to run in Colab and on his computer.

**Architecture:** One Python package, `minespot`, holds every step that does not need a GPU or a key (indexing, tiling, the CNN, flags, scoring, statistics, the survey rules, register and agent, the stop rule), with pytest tests on synthetic data and on a small real sample. Notebooks generated from plain Python sources run the steps in order: data checks and training in Colab, evaluation, survey and vehicle on any computer. The YOLO26 comparison lives in its own AGPL-3.0 repository and hands over only CSV predictions.

**Tech Stack:** Python 3.12+, PyTorch (torch only), NumPy, pandas, SciPy, scikit-learn, Pillow, Matplotlib, the OpenAI library, pytest; in the comparison repository only, Ultralytics 8.4.226 (YOLO26).

**Spec:** [[P7x Design]] (vault `02-wiki/syntheses/P7x Design.md`; a copy at `docs/P7x Design.md` in the main repository), with the facts on [[P7x Research]].

## Global Constraints
- The system uses only P1–P6's tools: Python, `torch` (no torchvision, Ultralytics, timm or OpenCV), NumPy, pandas, SciPy, scikit-learn, Pillow, Matplotlib, the `openai` library; pytest for tests. Ultralytics appears only in `camera-mine-detection-yolo26`.
- Repositories: `camera-mine-detection-project` (main, no licence file, as Travis's earlier repositories) and `camera-mine-detection-yolo26` (AGPL-3.0). Built in Claude's workspace; created on GitHub and pushed only with Travis's OK.
- Data: AMLID, Zenodo record 18001447, file `landmine_final - Copy.7z`, 2,023,555,007 bytes, MD5 `2d24d2acc7e67bf55d48a5f5c5d508fb`; SULAND v2, Hugging Face `SagarLekhak/SULAND_v2_RGB_Surface_Landmine_Dataset` at revision `36f054cd593804decac44666a7c721b2106b7cff` (P5's pin), `SULAND_images.zip` and `Annotation_files_for_SULAND_v2.zip`, v2 COCO labels, class 0 PFM-1, class 1 PMA-2. Downloaded by the notebooks; never committed.
- Frame identifiers are dataset-relative paths: AMLID's path inside the archive; SULAND's path inside `SULAND_images.zip` (for example `SULAND_images/data-iid/test/images/ITA-v10/ITA-v10-0.jpg`). Both repositories use them.
- Splits: AMLID by frame, never by image (all blends of a frame together); SULAND by sequence folder: train, val, test (Italy) and usa (US1–US10).
- Blends: 0% (RGB), 20% and 100% (thermal). Seeds 0, 1, 2. Recall reported at 0.1 and 1 false flag per image.
- Halo: an item is found by a flag within max(1.5 × the box's half-diagonal, the dataset's tile stride in frame pixels) of its centre; one hit per item; fixed in notebook 01 before any model result.
- Survey rules: the bar is a validation recall of at least 0.80 at 1 false flag per image; "verify first" needs a score in the band where validation precision is at least 0.90 and a condition that meets the bar; evidence class "indirect, unverified"; never the words cancel, cancellation, reduce, reduction, clear, cleared, safe in any proposal.
- Vehicle rule: STOP when a flag above the threshold falls in the same coarse cell (or its neighbours) in at least k of the last n frames; at most one STOP per cell per n frames; operating point on Italian validation with at most 1 false stop per 1,000 frames (6 frames per second).
- Business level only: the datasets' categories (AP or AT, metal or plastic; PFM-1 and PMA-2 by name); no munitions technical detail.
- Every number the paper will quote comes from Travis's runs; Claude's runs are smoke tests on small samples.

## Review Focus
- **AMLID files whose path does not carry a recognisable season, time, altitude or blend.** Expected: the indexer lists them and stops, rather than guessing. Test: `test_index_rejects_unparsed_paths`.
- **A frame with no items, or a threshold above every score.** Expected: no flags, zero hits, false flags zero, no division by zero in recall when a set has no items (recall reported as missing). Test: `test_score_empty_frames_and_sets`.
- **Items closer together than a tile.** Expected: two items may merge into one flag; each item can be hit only once, so recall drops honestly rather than double-counting. Test: `test_one_flag_two_items_counts_one_hit`.
- **The agent proposing a flag twice, inventing a flag, or wording a "safe" conclusion in its summary.** Expected: the veto names each violation and the proposal goes back. Test: `test_veto_catches_duplicate_unknown_and_wording`.
- **A SULAND sequence with gaps in its frame indices.** Expected: k-of-n counts frames by index, not by row, and the gap is reported. Test: `test_stop_rule_uses_frame_index`.

---

### Task 0: Repository skeleton, notebook builder and smoke runner

**Files:**
- Create: `README.md` (stub), `requirements.txt`, `pyproject.toml` (pytest settings only), `minespot/__init__.py`, `tools/build_notebooks.py`, `tools/run_smoke.py`, `tests/test_build_notebooks.py`, `.gitignore` (data/, outputs/scratch/, `__pycache__`), `docs/P7x Design.md`

**Interfaces:**
- Produces: `build_notebook(source: str) -> dict` (nbformat 4 JSON; cells split on lines `# %%` and `# %% [markdown]`, markdown cells strip the leading `# `); `tools/build_notebooks.py` writes `notebooks/NN_name.ipynb` for every `notebooks/src/NN_name.py`; `tools/run_smoke.py` runs each source with `SMOKE=1` in a subprocess and fails on a non-zero exit.

- [ ] Step 1: Write `test_build_notebook_splits_cells` (two code cells and one markdown cell; `nbformat == 4`; markdown text without `# `) and `test_build_notebook_is_deterministic` (same input, same JSON string).
- [ ] Step 2: Run `pytest tests/test_build_notebooks.py -q`. Expected: FAIL (module missing).
- [ ] Step 3: Implement `build_notebook` and the two tools with the standard library only (json, pathlib, subprocess).
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Set up the repository, the notebook builder and the smoke runner".

### Task 1: AMLID index, splits and checks

**Files:**
- Create: `minespot/data/__init__.py`, `minespot/data/amlid.py`, `tests/test_amlid.py`

**Interfaces:**
- Produces: `parse_amlid_path(rel: str) -> dict` with keys season ("January" or "May"), time ("post-sunrise", "noon", "pre-sunset"), altitude (5, 10, 15, 20), blend (0–100), split ("train" or "test" as published), base_frame (str, shared by all blends of a frame); raises `ValueError` for a path it cannot parse. `index_amlid(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]` returning frames (frame_id, split, season, time, altitude, blend, base_frame, width, height) and items (frame_id, x1, y1, x2, y2, category, cx, cy) from the VOC XML; `assign_validation(frames, fraction=0.2, block=5, seed=0) -> pd.DataFrame` moving whole blocks of consecutive base frames of each condition from train to "val"; `check_structure(frames) -> dict` (images, base frames, blends per base frame, all blends present).
- The path grammar comes from the archive listing read in Step 1 and is recorded in the module's docstring.

- [ ] Step 1: List the real archive (`7z l`) and record the folder and file-name grammar, the class names in the XML and the split folders.
- [ ] Step 2: Write tests on a synthetic tree in that grammar: `test_parse_amlid_path_fields`, `test_index_rejects_unparsed_paths`, `test_index_reads_voc_boxes` (box corners and category), `test_validation_keeps_blends_together` (no base frame in two splits; about 20% of training base frames move), `test_check_structure_counts` (11 blends per base frame).
- [ ] Step 3: Run `pytest tests/test_amlid.py -q`. Expected: FAIL.
- [ ] Step 4: Implement with `xml.etree.ElementTree`, pandas and Pillow (image size from the XML, Pillow only when the XML lacks it).
- [ ] Step 5: Run the tests, then index the real archive in the workspace and print the structure check. Expected: PASS; 12,078 images; base frames and blends as found (recorded, not assumed).
- [ ] Step 6: Commit "Index AMLID by frame and blend, and split it by frame".

### Task 2: SULAND index and remote frames

**Files:**
- Create: `minespot/data/suland.py`, `minespot/data/remotezip.py`, `tests/test_suland.py`

**Interfaces:**
- Produces: `index_suland(labels_zip: Path) -> tuple[pd.DataFrame, pd.DataFrame]` from the v2 COCO files `SULAND_v2/{data-iid,data-ood}/annotations/instances_{train,val,test}.json` (as P5's `load_tables`): frames (frame_id, split in train/val/test/usa, video, index, width, height) and items (frame_id, x1, y1, x2, y2, category "PFM-1"/"PMA-2", cx, cy); `frame_index(name: str) -> int` for both `ITA-v1-12.jpg` and `00012.jpg`; `index_gaps(frames) -> pd.DataFrame` (video, missing indices); `RemoteZip(url)` with `.names()` and `.read(name) -> bytes` by HTTP range requests (urllib), and `LocalZip(path)` with the same methods.

- [ ] Step 1: Write `test_index_suland_from_coco` (synthetic zip with two splits; boxes converted from COCO x, y, w, h), `test_frame_index_both_styles`, `test_index_gaps_reports_missing`, `test_local_and_remote_zip_same_bytes` (remote mocked by a local HTTP server from `http.server` serving a small zip with Range support).
- [ ] Step 2: Run `pytest tests/test_suland.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests, then index the real annotation zip (7.4 MB) and print split counts. Expected: PASS; 22,756 / 2,836 / 3,743 / 4,436 frames.
- [ ] Step 5: Commit "Index SULAND v2 by sequence and read frames from the archive".

### Task 3: Data checks

**Files:**
- Create: `minespot/data/checks.py`, `tests/test_checks.py`

**Interfaces:**
- Produces: `file_digest(path, algorithm) -> str`; `blend_alignment(img0, img100, img_blend, alpha) -> dict` (fitted alpha by least squares and the mean absolute residual in grey levels); `box_size_profile(items, by) -> pd.DataFrame` (median, 10th and 90th percentile of the longer box side); `average_hash(image, size=16) -> np.ndarray[bool]`; `near_duplicates(frames_a, frames_b, loader, max_distance) -> pd.DataFrame`.

- [ ] Step 1: Write `test_blend_alignment_recovers_alpha` (synthetic 0% and 100% images mixed at 0.3: fitted alpha within 0.02, residual under 1), `test_blend_alignment_flags_shifted_thermal` (100% image shifted 5 px: residual above 5), `test_near_duplicates_finds_recompressed_copy` (JPEG re-encode found; different image not), `test_box_size_profile_columns`.
- [ ] Step 2: Run `pytest tests/test_checks.py -q`. Expected: FAIL.
- [ ] Step 3: Implement with NumPy and Pillow.
- [ ] Step 4: Run the tests, then run the alignment check on five real AMLID base frames. Expected: PASS; the real residual printed (it decides whether the four-channel try runs).
- [ ] Step 5: Commit "Add the data checks: checksums, blend alignment, box sizes, near-duplicates".

### Task 4: Tiles

**Files:**
- Create: `minespot/tiles.py`, `tests/test_tiles.py`

**Interfaces:**
- Produces: `TileSpec(tile_px: int, stride_px: int, input_px: int, scale: float)` (dataclass; `stride_px == tile_px // 2` enforced); `tile_grid(width, height, spec) -> np.ndarray[int]` of rows (row, col, x0, y0, x1, y1) in frame pixels, last row and column flush with the edge; `label_tiles(grid, items) -> np.ndarray[int]` with 1 where a box centre lies in the tile's central half, 0 where no box overlaps the tile, −1 otherwise; `cut_tiles(image: np.ndarray, grid, spec) -> np.ndarray[uint8]` of shape (n, input_px, input_px, C), resized with Pillow; `stack_channels(rgb, thermal) -> np.ndarray` (H, W, 4) using the thermal image's mean of its three channels.

- [ ] Step 1: Write `test_grid_covers_frame_edge_to_edge`, `test_each_centre_in_exactly_one_central_half` (random boxes on a 1920 × 1080 frame, stride = tile/2, edge tiles included), `test_labels_positive_negative_ambiguous`, `test_cut_tiles_shape_and_channels`, `test_stack_channels_four`.
- [ ] Step 2: Run `pytest tests/test_tiles.py -q`. Expected: FAIL.
- [ ] Step 3: Implement. Edge tiles: when the frame size is not a multiple of the stride, the last row and column are placed flush with the edge; a centre is assigned to the tile whose central half contains it, choosing the lower index on ties.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Cut frames into labelled tiles".

### Task 5: Tile CNN and training

**Files:**
- Create: `minespot/model.py`, `minespot/train.py`, `tests/test_model_train.py`

**Interfaces:**
- Produces: `TileCNN(in_channels=3, widths=(32, 64, 128, 256), dropout=0.3)`, P4's blocks (two 3 × 3 convolutions with batch normalisation and ReLU, then 2 × 2 max-pooling), global average pooling, dropout, a linear layer to 2 logits; `TrainConfig(epochs, batch_size, lr, weight_decay, neg_per_pos, seed, device)`; `train_tile_cnn(tiles, labels, val_tiles, val_labels, cfg, ckpt_path) -> dict` (history, best_epoch by validation loss, path), class-weighted cross-entropy as P4, AdamW, cosine schedule, flips and 90° rotations, negatives resampled each epoch at `neg_per_pos`, checkpoint every epoch and resume from it; `set_seed(seed)` setting Python, NumPy and torch seeds and deterministic cuDNN; `predict_proba(model, tiles, batch_size, device) -> np.ndarray` (probability of "mine").

- [ ] Step 1: Write `test_forward_shapes_3_and_4_channels`, `test_training_lowers_loss_on_separable_tiles` (bright-centre positives; two epochs; final training loss below the first), `test_resume_continues_epoch_count`, `test_same_seed_same_weights_cpu`.
- [ ] Step 2: Run `pytest tests/test_model_train.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Add the tile CNN and its training loop".

### Task 6: Scoring frames and making flags

**Files:**
- Create: `minespot/infer.py`, `minespot/flags.py`, `tests/test_flags.py`

**Interfaces:**
- Consumes: `tile_grid`, `cut_tiles` (Task 4); `predict_proba` (Task 5).
- Produces: `score_frames(model, frames, loader, spec, device, batch_size) -> pd.DataFrame` (frame_id, row, col, x0, y0, x1, y1, score); `tiles_to_flags(tile_scores_of_one_frame, threshold) -> pd.DataFrame` (x, y, score, n_tiles): tiles at or above the threshold joined by 8-connectivity on the grid (`scipy.ndimage.label`), the flag at the score-weighted centre of its tiles' centres, scored by its highest tile; `flags_for_frames(tile_scores, threshold) -> pd.DataFrame` (frame_id, x, y, score).

- [ ] Step 1: Write `test_two_regions_two_flags`, `test_adjacent_tiles_one_weighted_flag`, `test_threshold_above_max_no_flags`.
- [ ] Step 2: Run `pytest tests/test_flags.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Score frames tile by tile and join tiles into flags".

### Task 7: Scoring against items, and statistics

**Files:**
- Create: `minespot/scoring.py`, `minespot/stats.py`, `tests/test_scoring.py`, `tests/test_stats.py`

**Interfaces:**
- Produces: `halo_radius(items, min_px) -> np.ndarray` (max of 1.5 × half-diagonal and min_px); `match_frame(flags, items, min_px) -> tuple[np.ndarray[bool], int]` (hit per item, false flags), greedy by descending flag score, each flag to the nearest unmatched item within that item's halo; `evaluate(flags, items, frames, min_px) -> pd.DataFrame` per frame (frame_id, items, hits, false_flags) with item categories carried for breakdowns; `curve(flag_fn, thresholds, items, frames, min_px) -> pd.DataFrame` (threshold, recall, fppi); `recall_at_fppi(curve, target) -> float` (highest recall with fppi ≤ target; NaN when no items); `threshold_for_fppi(curve, target) -> float`; in `stats.py`: `bootstrap_rate(per_group: pd.DataFrame, num, den, B=2000, seed=0) -> (est, low, high)` resampling groups, `paired_bootstrap_diff(a, b, group, num, den, B, seed)`, `seed_summary(values) -> dict(mean, min, max)`.

- [ ] Step 1: Write `test_match_frame_by_hand` (three items, four flags: two hits, two false), `test_one_flag_two_items_counts_one_hit`, `test_score_empty_frames_and_sets`, `test_curve_monotone_in_threshold`, `test_threshold_for_fppi_meets_target`, `test_bootstrap_contains_estimate_and_is_reproducible`, `test_paired_diff_zero_for_identical`.
- [ ] Step 2: Run `pytest tests/test_scoring.py tests/test_stats.py -q`. Expected: FAIL.
- [ ] Step 3: Implement with NumPy and pandas.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Score flags against items with a halo, and bootstrap the rates".

### Task 8: Baseline floor (P3)

**Files:**
- Create: `minespot/baseline.py`, `tests/test_baseline.py`

**Interfaces:**
- Produces: `tile_features(tiles) -> np.ndarray` (per channel: mean, standard deviation, centre-minus-ring contrast, mean gradient magnitude with `scipy.ndimage.sobel`); `fit_baselines(X, y, seed) -> dict` with "logreg" (StandardScaler and LogisticRegression, class_weight balanced) and "hgb" (HistGradientBoostingClassifier, class_weight balanced); `baseline_scores(model, tiles) -> np.ndarray`.

- [ ] Step 1: Write `test_feature_width_per_channel` and `test_baselines_separate_bright_centres` (both AUC above 0.9 on synthetic tiles).
- [ ] Step 2: Run `pytest tests/test_baseline.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Add the baseline floor from simple tile features".

### Task 9: Generated tiles (P5)

**Files:**
- Create: `minespot/gan.py`, `tests/test_gan.py`

**Interfaces:**
- Produces: `Generator(z_dim=128, n_classes, channels, base=64)` and `Discriminator(n_classes, channels, base=64)` for 128 × 128 tiles (P5's class-conditional DCGAN with one more up and down block); `train_gan(tiles, classes, cfg, ckpt_path) -> dict`; `sample(generator, classes, n, seed) -> np.ndarray[uint8]`; `real_vs_generated(real, fake, seed) -> float` (held-out accuracy of a small `TileCNN` told to separate them).

- [ ] Step 1: Write `test_generator_and_discriminator_shapes`, `test_one_gan_step_runs`, `test_real_vs_generated_separates_obvious_sets` (accuracy above 0.9 for noise against flat tiles).
- [ ] Step 2: Run `pytest tests/test_gan.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Add the conditional GAN at 128 by 128 and the generated-against-real check".

### Task 10: Experiments and YOLO26 predictions

**Files:**
- Create: `minespot/experiments.py`, `minespot/yolo_io.py`, `tests/test_experiments.py`

**Interfaces:**
- Produces: `TestSet(name, dataset, split, filters: dict, blend, rescale: bool)`; `Config(name, dataset, blend, train_filters, role in {"headline","shift","exploratory","gan"}, tests: list[TestSet], seeds=(0,1,2))`; `CONFIGS: dict[str, Config]` with headline `amlid-rgb`, `amlid-b20`, `amlid-thermal`, `suland-rgb`; shift pairs `amlid-low`/`amlid-high`, `amlid-may`/`amlid-january`, `amlid-noon`/`amlid-presunset` (blend filled in from the survey model's choice); exploratory `amlid-stack4`; `select(frames, filters) -> pd.DataFrame`; in `yolo_io.py`: `read_predictions(path) -> pd.DataFrame` (frame_id, x1, y1, x2, y2, conf, cls, head, tile, config, seed) and `boxes_to_flags(preds, threshold) -> pd.DataFrame` (frame_id, x, y, score).

- [ ] Step 1: Write `test_config_names_unique_and_headline_present`, `test_select_filters_frames`, `test_read_predictions_schema_and_flags` (a three-row CSV).
- [ ] Step 2: Run `pytest tests/test_experiments.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Define the experiments and read YOLO26's predictions".

### Task 11: Survey model card, rules, register and veto

**Files:**
- Create: `minespot/survey/__init__.py`, `minespot/survey/modelcard.py`, `minespot/survey/rules.py`, `minespot/survey/register.py`, `tests/test_survey_rules.py`

**Interfaces:**
- Consumes: `curve`, `recall_at_fppi`, `bootstrap_rate` (Task 7).
- Produces: `model_card(val_eval_by_condition, trained_conditions, bar=0.80, fppi=1.0) -> pd.DataFrame` (condition, trained, recall, low, high, fppi, meets_bar); `verify_first_score(val_flags_scored: pd.DataFrame, precision=0.90) -> float` (lowest score above which validation precision is at least 0.90, or infinity); `Flight(flight_id, condition, frames, flags)`; `condition_status(condition, card) -> "meets bar" | "below the bar" | "untrained condition"`; `floor(score, status, vf_score) -> "verify first" | "verify"`; `rules_only_proposal(flight, card, vf_score) -> dict`; `check_proposal(proposal, flight, card, vf_score) -> list[str]` (violations: forbidden words, flags missing, duplicated or unknown, evidence class, priority below the floor, condition marks, missing re-fly); `FORBIDDEN = ("cancel", "cancellation", "reduce", "reduction", "clear", "cleared", "safe")` matched as whole words, case-insensitive.

- [ ] Step 1: Write `test_condition_status_three_ways`, `test_floor_needs_score_and_condition`, `test_rules_only_proposal_passes_veto`, `test_veto_catches_duplicate_unknown_and_wording`, `test_veto_requires_refly_below_bar`, `test_verify_first_score_precision`.
- [ ] Step 2: Run `pytest tests/test_survey_rules.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Add the survey model card, condition rules, priority floor and veto".

### Task 12: Survey agent

**Files:**
- Create: `minespot/survey/agent.py`, `tests/test_survey_agent.py`

**Interfaces:**
- Consumes: Task 11's functions.
- Produces: `LLMClient` protocol with `respond(messages, tools) -> Turn(text, tool_calls, usage)`; `OpenAIClient(model, api_key)` (Chat Completions with function tools, through the `openai` library); `ScriptedClient(turns)` for tests; `run_agent(flight, card, vf_score, client, max_steps=12) -> AgentRun` (proposal, steps, vetoes, fallback_used, usage, transcript) with tools read_flight_record, list_flags, lookup_rules, log_entry, check_proposal, submit; on running out of steps, the fallback is the rules-only proposal with the flight marked for the team leader.

- [ ] Step 1: Write `test_scripted_agent_submits_valid_proposal`, `test_vetoed_proposal_goes_back_then_passes`, `test_step_limit_falls_back_to_floor`, `test_agent_never_lowers_floor`.
- [ ] Step 2: Run `pytest tests/test_survey_agent.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS (no network).
- [ ] Step 5: Commit "Add the survey agent with its tools, step limit and fallback".

### Task 13: Sheets, reference answers and agreement

**Files:**
- Create: `minespot/survey/sheets.py`, `tests/test_sheets.py`

**Interfaces:**
- Produces: `flight_sheet(flight, card, vf_score) -> str` (Markdown: what the agent and Travis both see); `signoff_sheet(flight, proposal, vetoes) -> str` (Markdown with the register, summary, veto record and a signature line); `write_reference_form(flights, path)` (CSV: flight_id, next_step, and three flag rows per main flight with blank priority); `read_reference(path) -> pd.DataFrame`; `agreement(runs, reference) -> pd.DataFrame` (per flight and overall: next-step agreement, flag-priority agreement, under-calls).

- [ ] Step 1: Write `test_flight_sheet_shows_no_labels`, `test_signoff_sheet_has_fields`, `test_reference_form_round_trip`, `test_agreement_by_hand`.
- [ ] Step 2: Run `pytest tests/test_sheets.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Add the flight and sign-off sheets, the reference form and agreement".

### Task 14: Vehicle stop rule

**Files:**
- Create: `minespot/vehicle/__init__.py`, `minespot/vehicle/stoprule.py`, `tests/test_stoprule.py`

**Interfaces:**
- Consumes: `flags_for_frames` (Task 6) or `boxes_to_flags` (Task 10).
- Produces: `stop_events(flags, frames, cell_px, threshold, k, n) -> pd.DataFrame` (video, index, cell_row, cell_col) counting frames by index; `encounters(items, frames, gap=2) -> pd.DataFrame` (video, start, end): runs of frames holding an item; `vehicle_metrics(stops, encounters, items, frames, cell_px) -> dict` (pd per encounter, warning frames median and quartiles, false stops per 1,000 frames); `choose_operating_point(val_flags, val_frames, val_items, grid, max_false_per_1000=1.0) -> dict(threshold, k, n)`.

- [ ] Step 1: Write `test_stop_after_k_hits`, `test_one_stop_per_cell_per_window`, `test_stop_rule_uses_frame_index`, `test_false_stop_counted_without_item`, `test_operating_point_respects_false_stop_cap`.
- [ ] Step 2: Run `pytest tests/test_stoprule.py -q`. Expected: FAIL.
- [ ] Step 3: Implement.
- [ ] Step 4: Run the tests. Expected: PASS.
- [ ] Step 5: Commit "Add the vehicle STOP rule and its measures".

### Task 15: Notebooks

**Files:**
- Create: `notebooks/src/01_data_checks.py`, `02_train.py`, `03_baseline.py`, `04_gan.py`, `05_evaluate.py`, `06_survey.py`, `07_vehicle.py`; the generated `notebooks/*.ipynb`

**Interfaces:**
- Consumes: the whole package. Each source starts with `SMOKE = os.environ.get("SMOKE") == "1"`, `IN_COLAB`, a `DATA` and an `OUT` folder (Google Drive in Colab); in smoke mode it uses a few real frames (AMLID from the local archive, SULAND by range reads), one epoch on CPU and writes to `outputs/smoke/`.
- 01: download, checksums, indexes, structure, splits (`splits/*.csv`), alignment, box sizes, tile specs and halo (`outputs/tile_specs.json`), near-duplicates; 02: GPU check (sm_120 printed and asserted when a GPU is present), epoch timing, the configurations by role and seed with resume, tile scores to `outputs/scores/`; 03: baseline scores; 04: GAN, the check, real-only against real plus generated; 05: every table and figure of the evaluation, own CNN and YOLO26; 06: model card, flights, reference form (stops until Travis has filled it), agent runs ×3, rules alone, sheets, agreement; 07: operating point, vehicle measures for Italy, US and the drone-trained model.

- [ ] Step 1: Write the sources.
- [ ] Step 2: Run `python tools/build_notebooks.py` and `python tools/run_smoke.py`. Expected: every notebook runs in smoke mode.
- [ ] Step 3: Commit "Add the notebooks, runnable in smoke mode".

### Task 16: README

**Files:**
- Modify: `README.md`

- [ ] Step 1: Write: purpose; the two uses; never "clear" or "safe"; how to run (order; where each notebook runs; Colab GPU check; budget and order of cuts; what to copy back); data and licences with attribution; YOLO26 as a disclosed external comparison in its own AGPL-3.0 repository; work split and AI use; limits.
- [ ] Step 2: Run `pytest -q` and `python tools/run_smoke.py`. Expected: PASS.
- [ ] Step 3: Commit "Write the README".

### Task 17: YOLO26 comparison repository

**Files (in `camera-mine-detection-yolo26`):**
- Create: `LICENSE` (AGPL-3.0 text from gnu.org), `README.md` (notice that it uses Ultralytics YOLO under AGPL-3.0; purpose; how to run), `requirements.txt` (`ultralytics==8.4.226`), `yolo26tools/convert.py`, `yolo26tools/export.py`, `tests/test_convert_export.py`, `notebooks/src/01_prepare.py`, `notebooks/src/02_train_export.py`, the generated notebooks, `tools/build_notebooks.py` (copied)

**Interfaces:**
- Consumes: the split files `splits/amlid_frames.csv`, `splits/amlid_items.csv`, `splits/suland_frames.csv`, `splits/suland_items.csv` from the main repository (downloaded from its GitHub raw URL, or a local path).
- Produces: `items_to_yolo_lines(items, width, height, single_class, class_map) -> list[str]`; `write_dataset(frames, items, image_root, out_dir, split_map, single_class) -> Path` (images linked or copied, YOLO labels, `data.yaml`); `prediction_rows(boxes_xyxy, conf, cls, frame_id, head, tile, config, seed) -> list[dict]`; `write_predictions(rows, path)` in the CSV schema of `minespot.yolo_io.read_predictions`.
- Runs: YOLO26s on AMLID at blends 0, 20 and 100, `imgsz=1920`, one class, seeds 0–2; the SULAND replication (`imgsz=640`, 100 epochs, batch 16, seed 42, two classes, COCO-pretrained); YOLO26s on SULAND, one class, seeds 0–2; cut list as in the design. Predictions at `conf=0.001` for every evaluation set, default head; `nms=False` for SULAND test as the disclosed variant.

- [ ] Step 1: Write `test_yolo_lines_normalised_and_clipped`, `test_single_class_maps_to_zero`, `test_prediction_rows_schema` (read back by a copy of the main repository's reader).
- [ ] Step 2: Run `pytest -q`. Expected: FAIL.
- [ ] Step 3: Implement; write the notebooks; build them.
- [ ] Step 4: Run `pytest -q` and the prepare notebook in smoke mode (no Ultralytics needed for it). Expected: PASS.
- [ ] Step 5: Commit "Set up the YOLO26 comparison".

### Task 18: Final review

- [ ] Step 1: A fresh reviewer reads both repositories against [[P7x Design]] and this plan.
- [ ] Step 2: One fix pass, each fix test-first; deferred minors recorded.
- [ ] Step 3: Vault: this plan's status, [[P7 Industry-Integrated AI Systems Synthesis]], index and log.
