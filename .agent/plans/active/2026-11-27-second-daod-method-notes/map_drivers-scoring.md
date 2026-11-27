ROOT = /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift (all file:line refs below are relative to ROOT). Read-only; nothing executed from scripts/, no GPU, no label file opened. No web lookup was needed for this job.

Sources of the timings: driver logs runs/local/rq5_grid.log, runs/local/revision.log, runs/local/rq5_pilot.log; per-run result.json and prediction_manifest.json; file mtimes of scored/ outputs. "Derived" = computed by me from those files.

## 1. Drivers

Two templates: scripts/local_rq5_grid.py (simple, 88 lines) and scripts/local_revision_runs.py (hardened, 235 lines).

**Run list**
- RQ5 grid: `rows = grid(POLICY)` (local_rq5_grid.py:44), defined in scripts/bdd_adapt/grid.py:29-51. Per domain 2 unsupervised `adapt` N=0 (seeds 0/1) + `adapt` at BUDGETS × seeds 0/1/2 (grid.py:33-36); 10 replay rows inserted after weather (source N0 + 3 shifts × 10/100/1000, seed 0; grid.py:42-45); lighting N=5000 last (grid.py:37-39, 46). run_id = `{stage}_{domain}_N{budget}_s{seed}` (grid.py:25-26). 46 rows = 36 adapt + 10 replay.
- Revision: `rows()` (local_revision_runs.py:63-92) returns dicts with `block`, `kind` (adapt | fine-tune), `stage`, `domain`, `budget`, `seed`, `policy`, `purpose`. Policies are copies of the frozen ones with one key changed (lines 53-55), so frozen modules are not edited.
- POLICY (grid.py:10-11): floor_updates 2000, ema_alpha 0.9996, lr 0.001, warmup 50, amp True. `require_locked` refuses if floor_updates or ema_alpha is None (grid.py:19-22).

**Command per run**
- Train: `[sys.executable, "scripts/train_adapt.py"] + train_arguments(row, POLICY, dataset, train_dir, source) + ["--device","cuda"]` (local_rq5_grid.py:67; local_revision_runs.py:101-104). train_arguments (grid.py:59-69) emits `--dataset-root --output-dir --stage --domain --budget --seed --source-checkpoint --floor-updates --ema-alpha --lr --warmup-updates --save-every-updates 500 --workers 4 --threads 4 [--amp]`.
- Predict: `scripts/predict_frcnn.py --dataset-root D --checkpoint <train>/last.pt --output-dir <run>/predictions --device cuda --amp --batch-size 4 --workers 4` (local_rq5_grid.py:75-77; local_revision_runs.py:225-227).
- Subprocesses run with cwd=ROOT, stdout+stderr appended to the per-run log (local_rq5_grid.py:28-30).
- Defaults: source `runs/local/source/source_seed0/best.pt`, dataset `data/bdd100k_revised` (local_rq5_grid.py:35-37).

**Skip / resume / cleanup** (same in both; revision line numbers in brackets)
- Finished = `predictions/prediction_manifest.json` exists → skip (local_rq5_grid.py:58-59 [204-206, plus `finalize` tail repair]).
- Partial predictions folder is deleted and redone (60 [207]).
- train dir without last.pt is deleted, so adapt/replay retrain from scratch (62-63 [prepare_train_dir 129-136; a finished fine-tune with result.json raises instead, 133-135]).
- Training counts as done only if result.json says completed AND last.pt exists (65 [211]).
- If last.pt exists, `--resume <train>/last.pt` is appended to the identical arguments (68-69 [215-216]). The trainer refuses resume if any config key differs, including implementation hashes (scripts/bdd_adapt/train.py:150-157).
- Failure (non-zero exit or not completed) raises RuntimeError naming the log; the queue stops on first failure (71-73, 78-79 [218-220, 228-229]).
- Revision only: recorded global_step must equal the pre-registered count (221-224).
- After prediction last.pt is deleted (80 [finalize 147-149; fine-tune rows first save `weights.pt`, 142-146]). **No adapt/replay weights are kept anywhere; only predictions.**
- Summary: grid_summary.json written non-atomically (81-83); revision uses atomic session_summary.json (116-119, 150-155).

**Single-instance guard**
- local_rq5_grid.py and local_campaign.py: none.
- local_revision_runs.py: non-blocking `flock` on `<output-dir>/driver.lock` (186-190), then refuses if `pgrep -af` finds another live Python process matching `scripts/(local_revision_runs|train_adapt|train_frcnn|predict_frcnn)\.py` (PROCESS_PATTERN line 60; other_processes 122-126; refusal 191-193). The pattern is read at call time and does not know a new trainer's name.

**Logs, launch, stop**
- Driver stdout: runs/local/rq5_grid.log, runs/local/revision.log. Per-run: `<output-dir>/logs/<run_id>_{train,predict}.log` (local_rq5_grid.py:41,70,77); revision uses `<block>_<run_id>_…` (201, 217, 227).
- Layout: runs/local/rq5/grid/<run_id>/{train,predictions}; runs/local/revision/grid/<block>/<run_id>/{train,predictions}. train/ keeps config.json, environment.json, model_contract.json, result.json, selected_images.json, training.jsonl.
- Launch (recorded for revision, .agent/HANDOFF.md:64): `setsid nohup ~/venvs/cv-final/bin/python scripts/local_revision_runs.py > runs/local/revision.log 2>&1 &` from ROOT. Relaunch: same with `>>`, after the pgrep check shows nothing alive (HANDOFF:68). The exact detached form used for the RQ5 grid is UNVERIFIED (HANDOFF:99 gives only the plain command).
- Stop: `kill -- -<driver pid>` (whole process group; the trainer is a child in it) (HANDOFF:69).
- Chaining a later block: runs/local/revision/chain_matched_pool_e3.sh waits on the driver PID, then starts `--blocks matched_pool_e3`.
- Progress check: `tail -3 <log>`; done = `RQ5 GRID COMPLETE` / `REVISION RUNS COMPLETE`.
- While a queue runs and until scoring writes results.json: no edit, no new .py, no checkout/stash touching scripts/bdd_pipeline/, scripts/bdd_adapt/, scripts/train_*.py, scripts/predict_frcnn.py, scripts/prepare_revised_bdd100k.py; do not move the repo between freeze and scoring (HANDOFF:70).

## 2. RQ5 pilot

- scripts/local_rq5_pilot.py (71 lines, **no argparse**). PILOT = floor_updates 6000, alphas (0.999, 0.9996), budgets (0, 100), eval_every_updates 500 (grid.py:16).
- Runs: `adapt`, lighting, seed 0, 4 runs in order N0_a0.9996, N100_a0.9996, N0_a0.999, N100_a0.999 (local_rq5_pilot.py:36), 6,000 updates each, `--save-every-updates 500 --eval-every-updates 500 --amp --workers 4 --threads 4`; lr/warmup left at parser defaults 0.001/50 (45-49).
- Evaluated: the EMA teacher at step 0 and every 500 updates (13 points) on a fixed 1,000-image lighting-val subset: lighting selection val (3,274) sorted by name, shuffled with `random.Random(0)`, first 1,000 (bdd_adapt/train.py:113-117, 198-205; PILOT_VAL_IMAGES line 35). The trainer refuses `--eval-every-updates` for any other domain (train.py:101-102). No test or weather/compound val image is read.
- Skip/resume: skip if result.json completed (42); delete folder without last.pt (43-44); resume from last.pt (50-51); last.pt deleted at the end (57).
- Files: runs/local/rq5/pilot/adapt_lighting_N{0,100}_a{alpha}/{config.json, environment.json, model_contract.json, selected_images.json, training.jsonl, result.json, validation_step_{0..6000}.json} (4.0 MB per run, 16 MB total); logs runs/local/rq5/logs/<name>.log; runs/local/rq5/pilot_summary.json (rewritten on every invocation, 62-66); driver log runs/local/rq5_pilot.log.
- Time: 04:57:41 → 10:01:01 on 2026-11-06 = 5.06 h. Per run: training 3,693 s (0.615-0.620 s/update), invocation wall 4,450 s; so about 757 s for 13 validation passes plus 12 checkpoint writes (derived). Peak CUDA memory 2.89 GiB.
- Lock: scripts/rq5_pilot_lock.py `<pilot_dir> --output <json>` (51-63).
  - alpha: mean over N∈{0,100} of each curve's peak (33); if the two alphas are within DELTA=0.005 use 0.9996, else the higher (34-35).
  - T: per run, smallest step from which the curve stays within DELTA of its own peak (sustained_step 25-29); T = first common step ≥ the later of the two (44).
  - Gate: N0 teacher at T ≥ step-0 value − DELTA (45). If a run never sustains: T None, gate failed (39-42).
  - Result (runs/local/rq5/pilot_lock.json): mean peak 0.2656 vs 0.2603 → alpha 0.9996; sustained steps 1000 and 2000 → T = 2000, not the pilot maximum; gate 0.2588 ≥ 0.2497 passed (.agent/DECISIONS.md:260-275).
  - ALPHAS, BUDGETS and the folder pattern are hard-coded (14, 35, 56); `sustained_step` and `curve` are generic.
- The rule was written in DECISIONS before the pilot (DECISIONS.md:176-181) and the lock then copied by hand into grid.POLICY.

## 3. predict_frcnn.py

**Needs from the checkpoint** (torch pickle, `weights_only=False`)
- `schema == 1` and `model_contract == MODEL_CONTRACT` (scripts/bdd_pipeline/artifacts.py:66-72).
- `config["manifest_sha256"]` equal to the dataset metadata's (predict_frcnn.py:57).
- `config["smoke"]` falsy, `training_completed` True, no `--limit` (59).
- `global_step` present (34).
- `config["domain"]` a key of DOMAINS (61, 71).
- `checkpoint["model"]` loads strictly into `build_model("none")` (67-68), i.e. the exact torchvision R50-FPN contract. Extra modules (student, discriminator) must sit under other keys, as ALDI++ does with `"student"` (bdd_adapt/train.py:273-278).
- Run identity copied into the manifest via `config.get` (28-34): stage, domain, budget, seed, initialization, epochs, floor_steps, total_updates, effective_batch_size, lr, warmup_updates, amp, smoke, manifest_sha256, source_checkpoint_sha256, plus global_step, completed. bdd_adapt sets `epochs: None, floor_steps: floor_updates` for this reason (train.py:136).

**Test sets**: the run's own domain plus source (forgetting axis); all four if the run's domain is source (61). Final-test sizes: source 2,650, lighting 4,869, weather 933, compound 756 (scripts/prepare_revised_bdd100k.py:28-33). Images are read through `BDDImages`, which opens no annotation file (scripts/bdd_pipeline/data.py:203-228). Refuses if the manifest already exists in the output dir (62-63).

**prediction_manifest.json** (86-91): schema 1, role "final_test", model_contract, checkpoint_sha256 (of last.pt), run (identity above), limited, amp, batch_size, files{domain: file, sha256, images, image_names_sha256, predictions, inference_seconds}, implementation_sha256 {predict_frcnn.py, bdd_pipeline/data.py, bdd_pipeline/evaluation.py, bdd_pipeline/model.py}, test_labels_accessed false. Each prediction row also carries `file_name` (77-78).

**A checkpoint from a NEW trainer module is accepted** if it meets the list above. predict_frcnn.py checks no trainer implementation hash and does not restrict `stage`. Two consequences:
- The identity has no `method`, `ema_alpha` or trainer hash. A second method that reuses stage names "adapt"/"replay" is indistinguishable from ALDI++ in the plan and in scored metrics. scripts/analyze_rq5.py keys on `run["stage"]` (242-247) and raises on duplicate (stage, domain, budget, total_updates, seed) (293-295). Use distinct stage strings or keep the scored directory separate.
- bdd_adapt hashes `glob("*.py")` of its own folder (train.py:129) and bdd_pipeline likewise (scripts/bdd_pipeline/training.py:83). A new .py file inside either folder changes the recorded set. The new trainer must be a new package with its own entry script. ALDI++ runs record only bdd_adapt hashes, not bdd_pipeline's.
- Current working-tree sha256 of bdd_adapt/*.py, bdd_pipeline/*.py, predict_frcnn.py and evaluate_frcnn.py equal the values recorded in existing configs, manifests and plans (checked with sha256sum).

## 4. Freeze and one-shot scoring

**freeze_evaluation_plan.py `--prediction-manifests <files> --output <plan.json>`** (default dataset root is cwd-relative `data/bdd100k_revised`)
- Per manifest (29-48): schema 1, role final_test, model contract; not smoke, completed, not limited; dataset manifest hash; every prediction file re-hashed; `images` equals the expected final-test count and `image_names_sha256` equals the digest of the sorted final-test names (44). Reads only CSV manifests.
- Refuses duplicate checkpoint_sha256 (53-54). Label = `{index:03d}_{stage}_{domain}_N{budget}_seed{seed}`, index = command-line order (55-57).
- Schema-3 fields (59-65): schema, model_contract, manifest_sha256, evaluation_implementation_sha256 (evaluate_frcnn.py, bdd_pipeline/evaluation.py, data.py, model.py; line 21), prediction_sets[{manifest (absolute), manifest_sha256, checkpoint_sha256, run, files{domain:{path (absolute), sha256}}, label}], domains, bootstrap {resamples 1000, seed 20261030} (line 20), reliable_classes, holdout_val_domains, final_test_images, selection, primary_metric, test_labels_accessed false.
- Written with mode "x": never overwrites (85). `--domains`, `--amp`, `--eval-batch-size` are ignored for schema 3.
- Recorded command (README.md:158, 162): `python scripts/freeze_evaluation_plan.py --prediction-manifests runs/local/revision/grid/*/*/predictions/prediction_manifest.json --output runs/local/revision/final_plan.json`.

**Pairable plans**: each entry's bootstrap creates `default_rng(seed)` afresh and draws `rng.integers(0, images, images)` per resample (scripts/bdd_pipeline/evaluation.py:144-147). Replicate r on a domain is the same image multiset in every plan when seed, resample count, that domain's final-test list and the evaluation code are identical. All three existing plans share bootstrap, manifest_sha256, model_contract and evaluation_implementation_sha256 (compared directly; DECISIONS.md:360). A plan frozen now from unchanged code would match.

**evaluate_frcnn.py `--final-plan P --output-dir O`** (schema-3 branch, 138-163; CPU only)
1. `validate_prediction_plan` re-hashes evaluation code, every manifest and every prediction file before any label access (79-97, 140).
2. Marker `P.opened` = `final_plan.json.opened` (142). Fresh pass: error if O exists (153-154); marker created with mode "x", so a second pass fails (155-157); then mkdir O and write O/frozen_plan.json (158-159).
3. For each domain, held-out labels are loaded once via `BDDDetection(..., "test", final_test_rows)` (104-105). For each set: predictions remapped by file_name (114-116), COCO scoring plus bootstrap, `bootstrap_class_ap.npy` written atomically, then `metrics.json` (123-127). Output `O/<label>/<domain>/`.
4. `O/results.json` with completed true (161).
- `--resume-interrupted` (143-151; DECISIONS.md:146-157): marker must hold the same plan sha256 and the same resolved output dir, no results.json, identical frozen_plan.json; entries with metrics.json are skipped (110-113).
- `--checkpoint/--domain/--limit` are forbidden with a plan (134-135).
- Recorded command (HANDOFF:85): from scripts/, `~/venvs/cv-final/bin/python evaluate_frcnn.py --dataset-root ../data/bdd100k_revised --final-plan ../runs/local/rq5/final_plan.json --output-dir ../runs/local/rq5/scored --threads 4` (nice 10, log scoring.log).

**Pre-freeze checklist of 2026-11-23** (plan .agent/plans/active/2026-11-21-lecturer-review-revision.md:143-148; passed per DECISIONS.md:359), each run validated from its own files, not from the summary:
- log shows the COMPLETE line and the manifest glob count equals the planned count;
- each manifest: run.completed, global_step == total_updates == pre-registered count, test_labels_accessed false;
- implementation_sha256 in every train/config.json and manifest equals the original grids'; `git diff` empty for scripts/bdd_pipeline/, scripts/bdd_adapt/, scripts/train_*.py, scripts/predict_frcnn.py, scripts/prepare_revised_bdd100k.py;
- prediction file hashes equal the manifests; checkpoints distinct; kept weights.pt loadable; no leftover last.pt;
- the new plan's evaluation_implementation_sha256 equals runs/local/campaign/final_plan.json's.
- After scoring (plan:175): one .opened marker, entry count equals plan entries, bootstrap aligned.

Governance: planning approval does not authorize training or holdout access (.agent/PLANS.md "Execution boundaries"); rules go into DECISIONS before any run; a new plan is one more opening of held-out labels (three local plans exist).

## 5. Cost figures

**Seconds per update (RTX 3060, AMP)**

| Arm | Measured | Source |
|---|---|---|
| adapt (2 labeled + 2 unlabeled) | 0.590-0.618, mean about 0.60 | runs/local/rq5/grid_summary.json |
| replay (2 labeled) | 0.243-0.247 (one run 0.265) | grid_summary.json, revision.log |
| fine-tune batch 2 | 7.77-7.81 img/s = 0.257 s/update | revision.log |

Older planning values: 0.75 / 0.35 in grid.py:54 and plan:125 (replay "estimated 0.35"); 0.789 on a T4 (DECISIONS.md:207). Peak CUDA memory: adapt 3.10e9 bytes, replay 2.94e9 bytes (result.json).

**Prediction**
- Pure inference recorded in manifests: 0.051-0.054 s/image. Compound 756 img ≈ 40 s, weather 933 ≈ 48-50 s, lighting 4,869 ≈ 249-257 s, source 2,650 ≈ 136-139 s.
- The plan's 0.083 s/image (plan:125, HANDOFF:103) is the older campaign figure.
- Non-training wall overhead per run (trainer start + checkpoint writes + predict incl. JSON write and hashing), derived from driver logs:

| Run type | Images predicted | Overhead |
|---|---|---|
| compound | 3,406 | about 205 s |
| weather | 3,583 | about 208 s |
| lighting | 7,519 | about 412 s |
| source-domain run (4 test sets) | 9,208 | 496 s |
| lighting, 10,000 updates | 7,519 | 472 s (about 3.75 s per extra 500-update checkpoint) |

**Wall per run** (derived): adapt 2,000 updates = 24.0 min compound, 23.3 weather, 26.7 lighting; replay 2,000 = 11.5 / 11.7 / 15.0 min; adapt 3,000 = 33.2 / 37.0 min (compound / lighting); replay 3,000 = 15.6 / 19.9 min; adapt lighting 10,000 = 1 h 47.7 min.

**Disk per run**: compound 81-82 MB, weather 85-86 MB, lighting 177-183 MB, source-domain run 216 MB (predictions_source.json 65 MB, lighting 119 MB, weather 23 MB, compound 18.5 MB). Kept fine-tune weights.pt 166 MB. Transient last.pt: fine-tune 330 MB on disk (runs/local/source/source_seed0/last.pt); adapt last.pt about 0.5 GB is an estimate, UNVERIFIED (all were deleted). Totals: runs/local/rq5 5.5 GB (46 runs), runs/local/revision 6.8 GB (42 runs, incl. 12 weights.pt). Scored outputs 8.9 MB (94 entries) and 7.9 MB (84 entries). Free disk 375 GB.

**Totals**
- 46-run RQ5 grid: 2026-11-06 10:03:30 → 2026-11-07 07:11:50 = **21.14 h**; training 17.40 h (96,000 adapt + 20,000 replay updates), overhead 3.74 h.
- 42-run revision queue: 2026-11-21 10:36:59 → 2026-11-22 20:44:52 = **34.13 h** elapsed including one crash (about 13 min down; run 20 resumed at step 2,500). Sum of logged run walls 33.44 h; training 29.95 h, overhead 3.50 h. Blocks: replay_seeds 2 h 34 min; matched_passes 8 h 03 min incl. the crash; ceiling_e12 22 h 58 min (two lighting full-pool runs about 8.0 h each); matched_pool_e3 34 min. Plan estimates were 4 / 9 / 22 h (plan:129-131).
- Pilot: 5.06 h.
- Scoring (CPU): RQ5 94 entries 2.23 h; revision 84 entries 1.57 h (08:54 → 10:28). Median per entry: source about 72 s, lighting 134-168 s, weather 24-32 s, compound 20-43 s. The plan's "~5 h" (plan:141) was an overestimate.

**Formula**
hours = [ U_adapt·s_adapt + U_replay·s_replay + 205·n_compound + 208·n_weather + 412·n_lighting + 496·n_source4 + 3.75·Σ_r max(0, U_r/500 − 4) ] / 3600
- With ALDI++ values: hours ≈ 1.67e-4·U_adapt + 6.8e-5·U_replay + 0.057·(n_compound + n_weather) + 0.114·n_lighting. It reproduces 21.1 h for the 46-run grid.
- Scoring hours ≈ (72·n_sets + 150·n_lighting + 28·n_weather + 30·n_compound) / 3600.
- Example: 36 runs of 2,000 updates (adapt + replay, N = 10 and 100, 3 shifts, 3 seeds) ≈ 6.0 + 2.45 + 2.75 = 11.2 h.
- s_adapt and s_replay of a second method are UNVERIFIED; measure them in the pilot's first minutes and substitute.

## 6. Invocation safety

| Script | argparse | --dry-run | Note |
|---|---|---|---|
| scripts/local_rq5_pilot.py | no | no | starts work on ANY invocation; `--help` once reran it (HANDOFF:43) |
| scripts/local_gate_schedule_pilot.sh | no | no | starts work on any invocation |
| scripts/local_rq5_grid.py | yes | no | only `--help` is safe; no instance guard |
| scripts/local_campaign.py | yes | no | same |
| scripts/local_revision_runs.py | yes | yes (166, 174-184) | flock + pgrep guard |
| scripts/train_adapt.py, train_frcnn.py | yes (package parsers) | yes (bdd_adapt/train.py:320, 147-149; bdd_pipeline/training.py:294, 107-110) | dry-run still reads manifests and the source checkpoint |
| scripts/predict_frcnn.py | yes | no | writes on a valid call |
| scripts/freeze_evaluation_plan.py | yes | no | writes the plan (mode "x") |
| scripts/evaluate_frcnn.py | yes | no | `--final-plan` opens held-out labels and burns the marker |
| scripts/rq5_pilot_lock.py | yes | no | CPU, read-only unless `--output` |

phase1_initial/: adaptive_teacher_bdd.py and pilot_sampling.py are import-only modules; run_yolo_update_limit_smoke.py has a `__main__` and no ArgumentParser (starts on any invocation). run_adaptive_teacher_smoke.py has argparse and `--dry-run`.

## 7. What a new driver must replicate, and what it can import

**Replicate** (model: local_revision_runs.py)
1. A rows() function with unique run_ids, argparse, `--dry-run` printing run, update count and command, and no import-time work.
2. Lock check on the new method's own POLICY (None until its pilot is locked).
3. Its own output root (e.g. runs/local/<new>/grid/[<block>/]<run_id>/{train,predictions}), logs/, driver.lock, session summary written atomically.
4. flock plus a pgrep refusal whose pattern lists ALL drivers, trainers and predictor, including the new trainer entry script.
5. Per run: skip on manifest; delete partial predictions; delete a train dir without last.pt; resume with identical arguments plus `--resume`; fail fast; assert the pre-registered update count; call predict_frcnn.py with the same flags (`--amp --batch-size 4 --workers 4`); then finalize (drop last.pt, optionally keep the 166 MB teacher weights).
6. Detached launch, relaunch with `>>`, group kill, as in section 1.
7. Tests in the style of tests/test_revision_runs.py: block counts and order (37-43), update counts (53, 63, 72-73, 80-85), argument parity with the reference grid (87-103), frozen policies not mutated (105-109), run control (112-185).
8. The new trainer must: write a checkpoint that meets section 3; fill run-identity keys including epochs/floor_steps/total_updates/effective_batch_size; use distinct stage names; live in a new package; record hashes of its own files and, preferably, of the bdd_adapt and bdd_pipeline files it imports; write result.json with completed, global_step, seconds_per_update; resume exactly from last.pt; use `nested_rows(pool, str(N), seed)` so labeled subsets equal FT's and ALDI++'s (data.py:90-96, train.py:111).
9. Its own pilot driver and lock script if alpha/T are re-piloted (lighting val only), with the rule in DECISIONS first.
10. Freeze ONE new plan over only the new manifests into a new plan file and a new scored dir.

**Importable without touching frozen code**
- bdd_adapt.grid: run_id, TARGETS, BUDGETS, REPLAY_BUDGETS, POLICY, require_locked, train_arguments (the last only fits train_adapt.py's CLI).
- bdd_adapt.train: run_updates, Stream, loader, labeled_plan, transpose, LABELED_PER_STEP, UNLABELED_PER_STEP, PILOT_VAL_IMAGES.
- bdd_adapt.augment: strong, generator_for, photometric, random_erasing, mic_mask. bdd_adapt.distill: ema_update, pseudo_labels, distillation_losses, THRESHOLD.
- bdd_pipeline.artifacts: SCHEMA, atomic_json, atomic_checkpoint, load_checkpoint, environment, random_state, restore_random_state, seed_everything.
- bdd_pipeline.data: read_manifests, domain_rows, nested_rows, selection_rows, final_test_rows, BDDDetection, BDDImages, collate, horizontal_flip. bdd_pipeline.evaluation: evaluate_model, predict. bdd_pipeline.model: MODEL_CONTRACT, build_model. bdd_pipeline.training: choose_device, schedule_size. bdd_pipeline.campaign: POLICY, estimate, MATCHED_POOL.
- local_revision_runs (not hash-frozen, POSIX-only): log, run, write_json, prepare_train_dir, finalize (keyed on row["kind"]); other_processes needs its own pattern.
- rq5_pilot_lock: curve, sustained_step, DELTA; lock() only for the same two alphas and budgets.

## Other facts worth knowing
- The plans store absolute paths; the campaign and RQ5 plans still point at the old sibling folder `.../Quocdat/CV-final/...` (repo moved 2026-11-08; DECISIONS.md:410), the revision plan at the current path.
- Resume is exact in state but not bit-identical on the GPU (HANDOFF:62).
- origin/alt-1 adds analysis scripts only (analyze_instances/retention/seed_spread); it has no driver, trainer or scoring change.
- The plan's checklist expects `REVISION RUNS COMPLETE` twice (plan:144); the log has it once, because the post-crash relaunch carried all 42 runs.

## Key files (absolute)
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/local_revision_runs.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/local_rq5_grid.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/local_rq5_pilot.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/rq5_pilot_lock.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/predict_frcnn.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/freeze_evaluation_plan.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/evaluate_frcnn.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/grid.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/train.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_pipeline/artifacts.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_pipeline/evaluation.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/tests/test_revision_runs.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/.agent/plans/active/2026-11-21-lecturer-review-revision.md
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/.agent/HANDOFF.md
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/.agent/DECISIONS.md
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/runs/local/rq5_grid.log
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/runs/local/revision.log
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/runs/local/rq5/grid_summary.json
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/runs/local/rq5/pilot_lock.json
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/runs/local/revision/chain_matched_pool_e3.sh
