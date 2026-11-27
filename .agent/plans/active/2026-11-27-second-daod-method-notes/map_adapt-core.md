NOTES: how the ALDI++ port works, and what a second mean-teacher package can reuse.
Scope: local code only, read-only; no web used, nothing executed from scripts/, no GPU job. R = /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift. Paths below are relative to R; "train.py" etc. means scripts/bdd_adapt/<file>.
Current sha256 of scripts/bdd_adapt/*.py equals the hashes recorded in runs/local/rq5/grid/*/train/config.json (checked with sha256sum), so the package is byte-identical to what the 46 + 30 runs used.

## 1. Step loop (train.py:89-291, one function `train(args)`)

Streams (train.py:172-176), each an endless `Stream` over a dataset (train.py:43-70):
- `source`: `BDDDetection(root,"train",source_rows)`, 9,804 source-train images, labeled.
- `target`: `BDDDetection(root,"train",labeled_target)`, only if N>0; `labeled_target = nested_rows(pool, str(budget), seed)` (train.py:111).
- `unlabeled`: `BDDImages(root,"train",unlabeled)`, only for stage=adapt; the WHOLE target train pool (train.py:112). `BDDImages` never opens an annotation file (bdd_pipeline/data.py:203-228). The N labeled images are also inside the unlabeled pool (checked on adapt_compound_N100_s0/selected_images.json: 100 of 100 overlap).

Stream item k = epoch k//n of a per-epoch permutation seeded by the string `"{seed}/{name}/epoch/{epoch}"`, plus a horizontal flip with p 0.5 seeded by `"{seed}/{name}/flip/{k}"` (train.py:50-70). Labeled items return `(image, {"boxes","labels"}, k)`; unlabeled items return `(flipped image, None, k)`.

Batch per step (train.py:34, 85-86, 210-213):
- labeled: 2 images in ONE student forward. N=0: 2 source. N>0: 1 source + 1 labeled target (`labeled_plan`).
- unlabeled (adapt only): 2 target images, in a separate forward.
- Step s reads items k in [s*per_step, (s+1)*per_step) of each stream (train.py:78). With N labeled images, the target stream cycles every N steps (N=10 at 2,000 updates = 200 passes per image).

Augmentation (augment.py; all randomness from `generator_for(seed, stream, k)`, a CPU generator):
- labeled (source and target): flip, then `strong(..., erase=True, mic=False)` (train.py:231). That is photometric (contrast, brightness, saturation each U(0.6,1.4) as one block with p 0.8; grayscale p 0.2; Gaussian blur p 0.5 with sigma U(0.1,2.0); augment.py:50-61) plus three random-erasing layers (p 0.7/0.5/0.3, filled with uniform noise; augment.py:14, 64-79). Photometric only, so boxes stay valid.
- unlabeled teacher view ("weak"): the flip only (train.py:244).
- unlabeled student view: same flipped image, then `strong(..., erase=False, mic=True)` (train.py:245-246). MIC zeroes a random 50% of 32x32 blocks on the [0,1] image before normalization (augment.py:82-87).

Losses, all at weight 1, no burn-in, no ramp, no lambda:
- supervised: `sum(student(images, targets).values())`, the four torchvision losses loss_classifier, loss_box_reg, loss_objectness, loss_rpn_box_reg (train.py:234-239).
- adapt only: `sum(distillation_losses(student, teacher, weak, strong_views)[0].values())`, i.e. loss_obj_bce, loss_rpn_l1, loss_cls_ce, loss_roih_l1 (train.py:247-252).
- Two separate `scaler.scale(loss).backward()` calls accumulate into one optimizer step.

Exact core of the loop (train.py:234-259):
```
with autocast():
    supervised = student(images, targets); loss = sum(supervised.values())
scaler.scale(loss).backward()
if unlabeled:
    with autocast():
        distilled, diagnostics = distillation_losses(student, teacher, weak, strong_views)
        distill_loss = sum(distilled.values())
    scaler.scale(distill_loss).backward()
scaler.unscale_(optimizer)
norm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip_grad_norm, error_if_nonfinite=not args.amp)
skipped = not bool(torch.isfinite(norm))
scaler.step(optimizer); scaler.update()
ema_update(teacher, student, args.ema_alpha)
```
- Optimizer: SGD over `requires_grad` student params, one group, momentum 0.9, weight decay 5e-4 (train.py:169-170). LR = lr*(0.1+0.9*(step+1)/warmup) for step < warmup, then constant (train.py:223). Clip 10.0.
- A nonfinite loss raises FloatingPointError (train.py:237, 250). Nonfinite gradients under AMP are a skipped step, logged as `amp_step_skipped`.

EMA teacher:
- Created as `copy.deepcopy(student)` after the source weights are loaded, set to eval, requires_grad False (train.py:159-168). At step 0 the teacher equals the source model.
- Updated after EVERY step, skipped AMP steps included (train.py:259). `ema_update` runs over the full state_dict: float tensors (parameters and float buffers, FrozenBN included) get `mul_(alpha).add_(student, alpha=1-alpha)`, non-float buffers are copied, and the key sets must match (distill.py:97-108).

Kept, evaluated and predicted model: the final EMA teacher.
- `last.pt["model"] = teacher.state_dict()`, `last.pt["student"] = student.state_dict()` (train.py:273-278). There is no best.pt and no checkpoint selection.
- Pilot validation evaluates the teacher (train.py:201-202). scripts/predict_frcnn.py:68 loads `checkpoint["model"]`.
- In replay the teacher is never used in a forward; it is only maintained and kept.

## 2. Every difference between stage=adapt and stage=replay

Direct branches on `args.stage`:
- train.py:97, adapt with domain=source raises.
- train.py:99, replay with domain=source and budget>0 raises (source replay is the N=0 control only).
- train.py:112, `unlabeled = pool if args.stage == "adapt" else []`. This is the only functional switch.
- train.py:126-127, the `config["method"]` string ("ALDI++ (soft distillation, MIC, strong aug, EMA teacher)" vs "supervised source replay, same augmentation and EMA teacher, no unlabeled stream").
- train.py:298, CLI `--stage choices=["adapt","replay"]`.

Indirect branches on `unlabeled` being non-empty: pool limit (119), config fields `unlabeled_target_images`, `unlabeled_per_update`, `effective_batch_size` 4 vs 2 (134-137), the stream (175-176), the loader (212-213), the distillation block (242-253), and `processed` (264).

Identical in both: labeled streams, order, flips, strong augmentation with erasing (pure functions of seed, stream, k), optimizer, LR, run length, EMA, kept model. Diffing the configs of adapt_compound_N100_s0 and replay_compound_N100_s0 shows exactly five differing keys: stage, method, unlabeled_target_images, unlabeled_per_update, effective_batch_size.

One caveat: the global torch RNG, used by torchvision's anchor and proposal samplers, is consumed differently because replay has no distillation forward. Anchor and proposal sampling therefore differs between the arms at the same seed, although the data are identical.

## 3. Distillation losses and torchvision internals (distill.py, 108 lines)

Teacher side, under `torch.no_grad()` (distill.py:51-55):
- `teacher.transform(weak)` gives an ImageList, then `teacher.backbone(images_t.tensors)`.
- `pseudo_labels()` (22-30) calls `teacher.rpn(images_t, features_t)` and `teacher.roi_heads(features_t, proposals, images_t.image_sizes)` in eval mode: score_thresh 0.001, per-class NMS 0.5, top 100. It keeps `scores >= THRESHOLD` (0.8, distill.py:19) and returns `[{"boxes": float32 detached, "labels"}]`; scores are dropped.
- Boxes are in the model-input frame. `transform.postprocess` is not called, but at 1280x720 with min_size 720 and max_size 1280 the resize scale is 1, so this is the original frame.
- `_rpn_outputs` (33-38): `model.rpn.head(features)` plus `torchvision.models.detection.rpn.concat_box_prediction_layers`.

Student side (distill.py:56-65): `student.transform(strong)`, an assertion that tensor shape and image_sizes match the teacher's, `student.backbone`, `_rpn_outputs`, `student.rpn.anchor_generator(images_s, levels)`, `student.rpn.box_coder.decode(deltas_s.detach(), anchors)`, `student.rpn.filter_proposals(...)`.

Losses:
- RPN sampling as in supervised training but against pseudo boxes: `student.rpn.assign_targets_to_anchors(anchors, targets)` then `student.rpn.fg_bg_sampler(anchor_labels)` (67-71).
- `loss_obj_bce` = BCE-with-logits(student objectness, sigmoid(teacher objectness)) on sampled anchors (72-73).
- `loss_rpn_l1` = smooth_l1(beta=0, mean) of student vs teacher deltas on positive anchors, or `deltas_s.sum()*0.0` if there are none (74-75).
- RoI: `student.roi_heads.select_training_samples(proposals, targets)` (512 per image, pseudo boxes appended), detached. Both models run `roi_heads.box_roi_pool`, `box_head`, `box_predictor` on the student's sampled proposals (41-43, 78-82).
- `loss_cls_ce` = -(softmax(teacher) * log_softmax(student)).sum(1).mean() (84).
- `loss_roih_l1` = smooth_l1(beta=0, sum) of the teacher-argmax-class box deltas over rows where the teacher's argmax is not background, divided by the number of proposals (85-91).
- Logits and deltas are cast with `.float()` before every loss, for AMP safety.
- Diagnostics: pseudo_boxes, rpn_positive, roi_teacher_foreground, roi_proposals (1024 in the logs).

Hard pseudo-labels pick anchors and proposals only; all four loss targets are soft teacher outputs.

Reusable for a hard-pseudo-label method:
- `pseudo_labels(teacher, images_t, features_t, threshold)` unchanged. Its output is already in torchvision target format, and an image with no pseudo boxes gives a [0,4] tensor, which torchvision treats as a negative image (rpn.py:202-206, roi_heads.py:586-592 in the installed torchvision 0.26; covered by tests/test_adapt.py:86-89). A method that needs the scores must rewrite these 9 lines.
- `ema_update` unchanged.
- `_rpn_outputs` and `_roi_outputs` are underscore-private and trivial; copy them if needed.
- `distillation_losses` is ALDI-specific (soft targets, MIC view assumption) and is not reusable for hard labels.
- Hard losses need no reach into internals: in train mode `student(strong_views, pseudo_targets)` returns the same 4-key dict. Decomposed, to expose backbone features to a discriminator without a second backbone pass: `student.transform(imgs, tg)`, `student.backbone(x.tensors)`, `student.rpn(images, features, targets)` returning (proposals, {loss_objectness, loss_rpn_box_reg}), `student.roi_heads(features, proposals, image_sizes, targets)` returning ([], {loss_classifier, loss_box_reg}). The decomposed path skips the degenerate-box assertion of generalized_rcnn.py:98-110; the full forward applies it.
- Inference from torchvision code, not measured: under autocast `BoxCoder.decode_single` casts boxes to the fp16 dtype of the deltas (detection/_utils.py:193), so pseudo-box coordinates are fp16-quantized (spacing 1 px above x=1024). This already holds for the existing pipeline.

## 4. CLI, artifacts, hashing, resume, seeding

CLI (train.py:294-322), entry scripts/train_adapt.py (4 lines):
- `--dataset-root`, `--output-dir` (required), `--stage {adapt,replay}` (required), `--domain` (required), `--budget` (default "0"), `--seed`, `--source-checkpoint`, `--resume`.
- `--floor-updates` (required), `--ema-alpha` 0.9996, `--lr` 0.001, `--warmup-updates` 50, `--momentum` 0.9, `--weight-decay` 0.0005, `--clip-grad-norm` 10.0, `--amp`.
- `--eval-every-updates` 0 (pilot; lighting only, train.py:101), `--limit-val`, `--save-every-updates` 500, `--device`, `--workers` 0, `--threads` 4, `--smoke`, `--limit-pool`, `--dry-run`, `--stop-after-updates`.
- A non-smoke run requires `--source-checkpoint` with config.stage == "source", a matching manifest hash, completed and non-smoke (train.py:103, 121-125).

Config (train.py:126-146), written to config.json and embedded in last.pt: stage, method, domain, budget (a STRING), seed, implementation_sha256, runtime_packages, manifest_sha256, initialization, source_checkpoint_sha256, source_images, labeled_target_images, unlabeled_target_images, target_unlabeled_labels_accessed=False, labeled_stream, unlabeled_per_update, floor_updates, total_updates, epochs=None, floor_steps (= floor_updates, present for predict_frcnn's run identity), effective_batch_size, lr, lr_schedule, warmup_updates, momentum, weight_decay, clip_grad_norm, ema_alpha, pseudo_label_threshold, augmentation{...}, kept_model, amp, device_type, val_images, eval_every_updates, save_every_updates, smoke, limit_pool, workers, threads.

Files per run (train.py:179-185, 270, 273, 289): config.json, environment.json, model_contract.json, selected_images.json ({labeled_target, unlabeled_target, val} name lists), training.jsonl (per step: step, loss, losses, lr, grad_norm, amp_step_skipped, seconds, diagnostics, validation), validation_step_N.json (pilot only), last.pt, result.json (completed, global_step, total_updates, processed_images, training_seconds, seconds_per_update, peak_cuda_memory_allocated_bytes, ...). There is no annotation_audit.json.

Implementation hash (train.py:129):
```
"implementation_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
```
- A non-recursive glob of the package folder: __init__, augment, distill, grid, train. `sha256` is the file-content hash from scripts/prepare_revised_bdd100k.py:89-94.
- bdd_pipeline/training.py:83 uses the same pattern for its own folder.
- It does NOT hash the imported bdd_pipeline files or prepare_revised_bdd100k.py.
- Adding ANY .py file to scripts/bdd_adapt/ changes this dict, which is why new code needs a new package.

Checkpoint keys (train.py:273-278): schema (=1), model_contract, config, model (teacher), student, optimizer, scaler, global_step, random_state, processed_images, training_seconds, training_completed (step >= total), trained_updates. Written atomically every `save_every_updates` and at the invocation limit.

Resume (train.py:150-157, 186-196):
- `checkpoint["config"] != config` raises and names the differing keys. That covers hashes, runtime_packages, workers, threads, save and eval cadence.
- `--resume` must be `<output-dir>/last.pt`. A non-empty output dir without `--resume` raises.
- Student is loaded from "student", teacher from "model", then optimizer, scaler and `restore_random_state` (python, numpy, torch CPU, all CUDA generators; bdd_pipeline/artifacts.py:43-55).
- training.jsonl is trimmed to rows with step <= checkpoint step.
- Loaders are rebuilt for steps [step, limit) with `generator=torch.Generator().manual_seed(start)` (train.py:77-82), so creating the iterator does not touch the global RNG (regression test tests/test_adapt.py:118-123).
- `--stop-after-updates` gives `limit = min(total, step + n)` (train.py:208).
- scripts/verify_pipeline_resume.py reads FT-only keys (epoch, best_score, lr_state) and cannot check an adapt checkpoint.

Seeding:
- `seed_everything(seed)` sets python, numpy, torch and cuda seeds, `cudnn.benchmark=False`, `cudnn.deterministic=True` (artifacts.py:33-40). There is no `torch.use_deterministic_algorithms`.
- `generator_for(*key)` (augment.py:18-24) is a polynomial hash of "/".join(key) mod 2^63 feeding `torch.Generator().manual_seed`, independent of global state. It is called as `generator_for(seed, stream_name, k)`.
- Stream order and flips use `random.Random("<string>")`.
- The global RNG is consumed only inside torchvision: `transform.torch_choice` on the CPU RNG for each train-mode image (transform.py:171-177) and `randperm` in the fg/bg samplers on the device RNG (_utils.py, BalancedPositiveNegativeSampler).

## 5. Grid policy (grid.py)

- `POLICY = {"floor_updates": 2000, "ema_alpha": 0.9996, "lr": 0.001, "warmup_updates": 50, "amp": True, "sampling_seeds": (0,1,2), "unsupervised_seeds": (0,1), "replay_seed": 0}` (grid.py:10-11). Locked by the lighting-val pilot (`PILOT`, grid.py:16: 6,000 updates, alphas 0.999 and 0.9996, N in {0,100}, eval every 500; rule in scripts/rq5_pilot_lock.py; .agent/DECISIONS.md:195-209, 263-276).
- `TARGETS = ("compound","weather","lighting")`. `BUDGETS` = 10/100/1000 for compound and weather, 10/100/1000/5000 for lighting. `REPLAY_BUDGETS = (10,100,1000)` (grid.py:12-14).
- Run id: `f"{stage}_{domain}_N{budget}_s{seed}"` (grid.py:25-26).
- Length: `run_updates(floor, N) = max(floor, 2*N)` (train.py:38-40). That is 2,000 for N <= 1000 and 10,000 for N=5000.
- 46 rows (grid.py:29-51; tests/test_adapt.py:140-147):
  - adapt N=0, seeds 0/1, 3 shifts: 6 runs.
  - adapt N>0, seeds 0/1/2: 9 + 9 + 12 = 30 runs.
  - replay, seed 0: `replay_source_N0_s0` plus 3 shifts x {10,100,1000}: 10 runs.
  - Order: compound, weather, replay block, lighting <= 1000, lighting 5000.
- `train_arguments(row, policy, dataset, output, source_checkpoint, workers=4, save_every_updates=500)` builds the train_adapt.py argv with `--threads 4` and `--amp` (grid.py:59-69). `estimate()` defaults of 0.75 and 0.35 s are T4 numbers, not local ones.
- Subsets shared with FT: both trainers call `nested_rows(domain_rows(manifests,"train",domain), budget, seed)` (train.py:110-111; bdd_pipeline/training.py:67-68). `nested_rows` sorts by name, shuffles with `random.Random(seed)` and takes the first N (bdd_pipeline/data.py:90-96). The same (domain, N, seed) therefore gives the identical image set as FT, nested over N.
- Revision additions (scripts/local_revision_runs.py:43-54, 66-75) reuse the frozen package with a different policy dict only: replay N=10/100 with seeds 1/2 (12 runs, 2,000 updates), and adapt plus replay at N=1000 with seeds 0/1/2 and floor_updates=3000 (18 runs).
- Queue runner pattern (scripts/local_rq5_grid.py:55-83): skip a run if predictions/prediction_manifest.json exists; resume if train/last.pt exists; train; run `predict_frcnn.py --amp --batch-size 4 --workers 4`; delete last.pt; append to grid_summary.json.

## 6. Importable unchanged vs must be rewritten

Importable unchanged (imports do not alter recorded hashes; no import has side effects):
- bdd_adapt.augment: `generator_for`, `strong`, `photometric`, `random_erasing`, `mic_mask`, `gaussian_blur`, `grayscale`, `ERASING`.
- bdd_adapt.distill: `ema_update`, `pseudo_labels`, `THRESHOLD`; `distillation_losses` only for a soft-distillation method.
- bdd_adapt.train: `Stream`, `loader`, `transpose`, `labeled_plan`, `run_updates`, `LABELED_PER_STEP`, `UNLABELED_PER_STEP`, `PILOT_VAL_IMAGES`.
- bdd_adapt.grid: `POLICY`, `TARGETS`, `BUDGETS`, `REPLAY_BUDGETS`, `run_id`, `require_locked`. `train_arguments` works only if the new CLI accepts the same flags.
- bdd_pipeline.artifacts: `SCHEMA`, `atomic_checkpoint`, `atomic_json`, `environment`, `load_checkpoint`, `random_state`, `restore_random_state`, `seed_everything`.
- bdd_pipeline.data: `BDDDetection`, `BDDImages`, `domain_rows`, `nested_rows`, `read_manifests`, `selection_rows`, `horizontal_flip`, `collate`.
- bdd_pipeline.evaluation: `evaluate_model`, `predict`.
- bdd_pipeline.model: `MODEL_CONTRACT`, `build_model`, `freeze_batch_norm`.
- bdd_pipeline.training: `choose_device`.
- prepare_revised_bdd100k: `DOMAINS`, `sha256`.
- Test pattern: `small_detector()` in tests/test_adapt.py:22-26 (CPU, weights=None, 128 px).

Hard-wired, must be rewritten in the new package:
- `bdd_adapt.train.train()` is monolithic (about 200 lines, with a nested `validate` closure) and has no hook, strategy argument or callback. The unlabeled branch calls the module-global `distillation_losses` at train.py:248. Monkeypatching that name would run a different method under ALDI++'s method string and hashes, so it must not be used.
- `--stage` is validated against the fixed set {adapt, replay} (train.py:298). `config["method"]`, `config["augmentation"]`, `pseudo_label_threshold` and `kept_model` are hard-coded ALDI++ strings (train.py:126-143).
- The config dict, checkpoint dict, result dict, `parser()`, `main()` and `grid.grid()` (stage names and the 46-row layout) need new copies.
- The implementation hash must be recomputed for the new folder. It should also record the bdd_adapt/*.py and bdd_pipeline/*.py hashes, because the new package depends on them; the existing trainers do not do this.

Do the downstream scripts accept a checkpoint from another trainer? Yes, with no stage whitelist, if the checkpoint meets this contract:
- `schema == 1` and `model_contract == MODEL_CONTRACT` (artifacts.py:66-72).
- `checkpoint["model"]` loads STRICTLY into `build_model("none")` (predict_frcnn.py:67-68). A discriminator or any extra head must therefore live outside the saved detector state dict, under another key. `ema_update` also requires identical teacher and student key sets.
- `config["manifest_sha256"]` equals the dataset's. `config["smoke"]` is False, `checkpoint["training_completed"]` is True, `checkpoint["global_step"]` is present (predict_frcnn.py:28-34, 57-60).
- `run_identity` copies only these config keys: stage, domain, budget, seed, initialization, epochs, floor_steps, total_updates, effective_batch_size, lr, warmup_updates, amp, smoke, manifest_sha256, source_checkpoint_sha256. `method` is NOT carried into the prediction manifest or the scored output.
- Prediction domains default to [run domain, source], or all four when domain == "source" (predict_frcnn.py:61).
- scripts/freeze_evaluation_plan.py:29-57 requires a non-smoke, completed, unlimited run and unique checkpoint_sha256 within a plan. The label is `{idx:03d}_{stage}_{domain}_N{budget}_seed{seed}`. The bootstrap is fixed at 1,000 resamples, seed 20261030 (line 20), which pairs with the existing scored sets.
- scripts/evaluate_frcnn.py scores a schema-3 plan once, with an `.opened` lock.

Analysis coupling (scripts/analyze_rq5.py):
- Arms are picked by exact `run["stage"] == "adapt"` or `"replay"` (lines 242-254, 676-677).
- In a `--revision-scored` directory, an adapt or replay run that is not one of the two known kinds raises (lines 257-277).
- Plot labels hard-code "ALDI++ adapt" (line 607).
- Consequence, two options:
  - (a) Keep the stage strings "adapt"/"replay" and score into a SEPARATE directory. `analyze_rq5.py --da-scored <new dir>` then produces every existing table for the new method with no new analysis code, but the scored sets are told apart from ALDI++ only by directory and checkpoint hash.
  - (b) Use distinct stage strings. Runs are then unambiguous, but this needs a new `scripts/analyze_*.py`.
- In both cases never merge scored directories on disk (same hazard as .agent/HANDOFF.md, "Analysis hazard").
- The headline rule needs replay seeds 0/1/2 at N=10 and 100 in all three shifts (`HEADLINE_REPLAY_SEEDS = 3`, line 159; .agent/DECISIONS.md, 2026-11-21 addendum 2).

Placement: a sibling package under scripts/ with a thin `scripts/train_<x>.py` follows the bdd_adapt precedent (archived plan lines 79, 229).

## 7. Traps and measured numbers

Measured on the RTX 3060, from runs/local/rq5/grid/*/train/result.json and runs/local/revision/session_summary.json (AMP, workers 4):
- adapt: 0.59-0.62 s/update, peak `max_memory_allocated` 2.89 GiB (3,107,163,648 bytes).
- replay: 0.243-0.265 s/update, peak 2.74-2.81 GiB.
- So the unlabeled branch (teacher forward plus student forward and backward on 2 images) costs about 0.35 s per update.
- Pilot: 0.615-0.62 s/update, 2.89 GiB.
- These are allocated bytes; reserved memory is UNVERIFIED. A read-only nvidia-smi query showed 12,288 MiB total with 804 MiB used by the desktop.
- Prediction per run: source test 137 s plus compound 41 s (prediction_manifest of adapt_compound_N0_s0); 3.5-7 min per run per scripts/local_revision_runs.py:56-58.
- The plan's "0.75 / 0.35 s" and DECISIONS' "0.789 s/update" are T4 numbers. CPU is about 23 s/update (archived plan line 207).
- The whole 46-run grid took about 18 h of training (DECISIONS.md:277, 281).

AMP:
- `torch.autocast("cuda", dtype=torch.float16)` and `torch.amp.GradScaler("cuda", enabled=args.amp)` (train.py:171, 214). AMP on CPU raises (train.py:92-93).
- Every one of the 46 runs logged 1-5 `amp_step_skipped` steps, almost all within steps 1-7 (GradScaler's initial scale overflowing), a few later in long runs. A new trainer must tolerate skipped steps the same way: `error_if_nonfinite=not amp`, EMA still applied.
- All custom losses are computed after `.float()`.

Determinism:
- CPU smoke resume was bit-identical (archived plan line 204).
- On the GPU, resume is exact in state but NOT bit-identical: two same-seed runs differ from step 2 and by 2-3% in per-step loss later (.agent/HANDOFF.md, crash note). Do not write a test that expects identical GPU logs.

Global-RNG discipline:
- A plain DataLoader iterator draws from the global torch RNG and broke exact resume once (archived plan line 223). Give every loader its own generator.
- Keep all augmentation randomness on `generator_for`. Keep the order of model forwards per step fixed.
- `evaluate_model` creates a DataLoader iterator, so a mid-run validation shifts the RNG. That is only safe because validation steps and checkpoint steps coincide and are skipped on resume when the JSON exists (train.py:199).

Workers:
- Each stream has its own DataLoader. adapt with N>0 means 3 loaders x 4 workers.
- Dataset-side randomness must stay key-seeded, because the worker base seed depends on the resume point.
- `BDDDetection.__init__` streams the 1.45 GB train annotation JSON once per labeled dataset (source and target make two passes; data.py:155-163). Never `json.load` it.

Data rules enforced in code:
- `selection_rows` refuses weather and compound val (data.py:59-63), and the trainer allows mid-run evaluation on lighting only (train.py:101). Any pilot for a new method can use lighting val only.
- `--limit-pool` and missing source checkpoint are smoke-only (train.py:103).

Resume config equality includes `runtime_packages`, `workers`, `threads` and all hashes. A new .py in the new package, or a torch upgrade mid-grid, breaks resume. bdd_pipeline/training.py:120 also compares against config.json; tuples in the config (such as `labeled_stream`) would fail that kind of check after a JSON round-trip, and the adapt trainer does not do it.

Operations:
- `scripts/local_rq5_pilot.py` and `scripts/local_gate_schedule_pilot.sh` have no argument parser and start work on any invocation (README.md:93).
- The concurrency guard of scripts/local_revision_runs.py matches only `local_revision_runs|train_adapt|train_frcnn|predict_frcnn` (line 60). A new trainer script name is invisible to it, so a new driver needs its own lock and pattern.
- Frozen plans store absolute paths: do not move the repository between freeze and scoring.
- Scoring a new plan is a further opening of the held-out labels, to be recorded in DECISIONS.
- CLAUDE.md: ask the user before any GPU job.

Run-length confound already on record (.agent/DECISIONS.md:287): adapt and replay see 1 labeled target image per update, i.e. 2,000 image-passes at T=2000, while FT at E=3 sees 3N passes with a floor of 500 updates x 2. A second method that changes the labeled images per step changes this ratio.

Not covered by tests: the plan lists "the unlabeled stream never reads labels" as a test (archived plan line 157), but tests/test_adapt.py has no such test. The property holds by construction of `BDDImages`.

Inference for the coordinator, not from code: because the replay arm is "this recipe minus the unlabeled stream", a second method whose LABELED recipe differs from ALDI++'s (different augmentation set, weak plus strong labeled views, an added discriminator) cannot reuse the existing replay runs. Its replay must be re-run from the new trainer with only the unlabeled-dependent parts removed.

Files read in full: scripts/bdd_adapt/{__init__,train,distill,augment,grid}.py, scripts/train_adapt.py, scripts/bdd_pipeline/{model,training,data,artifacts,campaign,evaluation}.py, tests/test_adapt.py, .agent/plans/archive/2026-11-03-rq5-adaptation.md, scripts/{predict_frcnn,freeze_evaluation_plan,evaluate_frcnn,local_rq5_grid,local_rq5_pilot,rq5_pilot_lock,local_revision_runs,verify_pipeline_resume}.py. Read in part: scripts/analyze_rq5.py, .agent/DECISIONS.md, .agent/HANDOFF.md, and torchvision 0.26 detection sources under ~/venvs/cv-final/lib/python3.12/site-packages/torchvision/models/detection/. origin/alt-1 only adds analysis scripts for direction 1 and has nothing for the trainer.
