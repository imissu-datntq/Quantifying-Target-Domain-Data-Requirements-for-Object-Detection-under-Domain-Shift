REVIEW OF design_AT.md: fidelity to Adaptive Teacher, feasibility on torchvision, cost

Abbreviations: R = /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift ; TV = ~/venvs/cv-final/lib/python3.12/site-packages/torchvision/models/detection (torchvision 0.26.0, torch 2.11.0) ; ATC = https://github.com/facebookresearch/adaptive_teacher/blob/main ; ALX = https://github.com/justinkay/aldi/blob/7764ba2b13408b4650e5156dcabd5b2b5123a38d .
How I checked: read the design, the three notes, all listed local and torchvision sources; read the downloaded copies of the AT and ALDI sources in the session scratchpad (not re-fetched from the web, no web query made); read result.json and training.jsonl of existing runs; ran six CPU-only snippets (torch/torchvision only, random-initialised models). Nothing in R was changed (git status clean), no script from scripts/ run, no GPU compute, no label file opened. Anything about CUDA fp16 behaviour is UNVERIFIED on the GPU.

No code-level blocker was found: every loss in the design is computable with the named torchvision calls and no frozen file needs an edit. One rule blocks pre-registration as written (finding 1).

====================================================================
1. FINDINGS, MOST SEVERE FIRST
====================================================================

1. BLOCKER for rule C4 as written (rule text only). The tie-break "within delta take 0.01" will most likely lock a discriminator that never trains, and the liveness criterion cannot tell the three possible states apart.
- The official code multiplies the whole discriminator loss by lambda_dis (ATC/adapteacher/engine/trainer.py L643-648), so the discriminator itself learns at lr x lambda = 1e-5 (lambda 0.01) or 1e-4 (lambda 0.1), for 2,000 updates, with weight decay 5e-4.
- Snippet t5 (default-init discriminator, three unit-rms stand-ins for P2): even if all 2,000 gradients were coherent, hidden layers move at most 0.1 to 3.3% of their norm at lambda 0.01 (last layer at most 31%); the loss gradient on the hidden layers is 0.05 to 3.3 times the weight-decay term.
- Snippet t6 (2,000 SGD updates, lr 1e-3 with the 50-step warmup, momentum 0.9, 1 source map against 2 target maps, an easy synthetic shift of +0.3 on every channel, fixed features): lambda 0.01 ends with L_D^src + L_D^tgt = 1.341 over updates 1,501-2,000 and balanced accuracy 0.500, which is "inert" by the design's own test (within 0.05 of 1.386); lambda 0.1 ends at 0.167 with accuracy 1.000. Synthetic features, so UNVERIFIED on real P2, but the two candidates differ in kind, not degree.
- The paper credits the adversarial term with 2.2 to 8.7 AP and says larger lambda_dis gives better and more stable curves (AT paper Sec. 4.4, Fig. 4, https://arxiv.org/abs/2111.13216). With an untrained discriminator the arm is ALDI's "MeanTeacher" base config (ALX/configs/cityscapes/MeanTeacher-Cityscapes.yaml L1-7), not AT. Rule F3.7 forbids a re-run after scoring, so the whole grid would carry that label.
- The liveness test is ambiguous: L_D near 1.386 means either "never trained" or "aligned"; L_D far below 1.386 (the lambda 0.1 toy) means the discriminator wins and the features did not move. Neither is distinguished.
- Fix, rule text: "lambda_dis = 0.1 (the paper's value for all experiments; official default ATC/adapteacher/config.py L41). It is replaced by 0.01 only if a 0.1 pilot run raises a non-finite loss or skips more than 1% of its updates after update 50. No selection on val mAP." The pilot then needs 2 runs (about 1.4 h) instead of 4. If the two-value comparison is kept, reverse the tie: within delta take 0.1.
- Fix, liveness classification, pre-registered, per run, from training.jsonl: log every update L_D^src, L_D^tgt, balanced location accuracy, and the norm of the reversed gradient at P2 in the target pass (retain_grad on P2) next to the student's total gradient norm. "Untrained": minimum over the run of the 100-update mean of L_D^src + L_D^tgt is above 1.336. "Discriminator wins": mean over 1,501-2,000 below 1.0 and accuracy above 0.9. Otherwise "contested". Only "contested" may be described as active alignment; in the other two cases every sentence names the arm "AT recipe with ineffective alignment (hard-label mean teacher with weak and strong labeled views)".

2. MAJOR. Correctness gate 1 has no exit and mixes "port is wrong" with "method lowers mAP".
- C4 says "If the gate fails: debug the port" (design L154). A correct AT port can fall below its step-0 value at N=0: 2PCNet reports AT below source-only on BDD100K night (research_adaptive-teacher.md section 5), and hard labels are weighted twice as heavily here as in ALDI's recipe (finding 7).
- Fix, rule text: "Gate 1 is evaluated once. If it fails, the unit tests and the two smoke tests of finding 3 are re-run; if they pass, the port is accepted, the grid runs, and the qualifier of F3.5 is printed for lighting. No hyperparameter is changed and no second pilot is run." Or the opposite ("no grid"), but one of the two must be written before the pilot.

3. MAJOR. The planned checks cannot catch a wrong port before GPU hours are spent.
- The CPU smoke of E6 passes no --source-checkpoint, so the model is randomly initialised and the teacher produces no box at 0.8: only the empty-target path runs. train.py:103 and 121-125 allow a source checkpoint together with --smoke.
- AMP is CUDA-only (train.py:92-93), so fp16 + GradScaler + gradient reversal + discriminator first run inside the 2.9 h pilot.
- The unit tests of E5 test functions, not the step: nothing asserts that update() steps the discriminator, applies the EMA, uses the right rows and labels, or resumes through a file (list in finding 12).
- Fix: (a) CPU smoke with `--source-checkpoint runs/local/source/source_seed0/best.pt --smoke --limit-pool 8` and an assertion that pseudo_boxes > 0 in training.jsonl; (b) after the user's GPU approval, a 3-minute GPU run before the pilot: 50 updates of at-adapt lighting N=100 with --amp, --eval-every-updates at step 0 only, then stop-after 10 plus resume. It checks finite losses, step-0 val = 0.2497 within 0.001 (gate 3 for 58 s instead of after 40 minutes), pseudo_boxes > 0, non-zero discriminator gradients, measured s/update and peak memory, and the fp16 check of finding 6.

4. MAJOR, cheap fix. The skipped-update flag will miss skips caused by the discriminator, and rule C4 disqualifies on that count.
- train.py:255-256 derives `skipped` from the student's clip norm. The design clips the discriminator separately (A6.11) but keeps it in the same SGD (A3).
- Snippet t3, case 3c: with one non-finite discriminator gradient the student norm is finite, `scaler.step` leaves every weight unchanged, and the scale halves (65536 to 32768). The log would say "not skipped".
- Fix: `before = scaler.get_scale(); scaler.step(optimizer); scaler.update(); skipped = scaler.get_scale() < before`, and log both norms. Keep one optimizer with two param groups (official: one optimizer).

5. MINOR, latent. Pseudo boxes go through the resize twice.
- `pseudo_labels` returns boxes in the model-input frame (distill.py:23). `detector_losses(model, images, targets)` calls `model.transform` again, which rescales targets (TV transform.py:196-198).
- At 1280x720 the scale is exactly 1 (snippet t1: image max abs diff 0.0, boxes bit-identical), so production is correct. At scale 0.8 a box [8, 8, 80, 60] becomes [6.4, 6.33, 64, 47.5] (snippet t2). Tests on 128x128 images also have scale 1 and cannot see it.
- Fix: in `pseudo_label_losses` transform weak and strong once, raise unless tensor shape and image_sizes are equal (as distill.py:56-58), then call `student.rpn(images_s, features, targets)` and `student.roi_heads(features, proposals, images_s.image_sizes, targets)` directly, with the degenerate-box check re-typed. Add the test of finding 12.2.

6. MINOR. "GRL needs no AMP special case" (A2) is incomplete: the reversed gradient sits near the fp16 floor.
- The target pass back-propagates only lambda x mean-over-58,880-locations BCE. Snippet t4 (half-precision tensors on CPU, GradScaler scale 16,384, lambda 0.01): one convolution below P2 the gradient has 6.8% relative error and 3% exact zeros; at lambda 0.1 it is 2.9% and 0%; without the scale factor it is 100% zero at both weights.
- Consequences: the target-pass loss must go through `scaler.scale(...)` like the others; the GPU micro-smoke should compare, on one batch, the student gradient of the target pass with autocast on and off (report cosine and norm ratio). ALDI runs the same term under AMP (ALX/configs/Base-RCNN-FPN.yaml L18-19), so this is a diagnostic, not a deviation.
- Also keep the teacher forward and the student forward in the same autocast context (as train.py:247-248): `BoxCoder.decode_single` casts boxes to fp16 (TV _utils.py:193) and RoI heads cast targets to the proposal dtype (TV roi_heads.py:651-654); fp32 pseudo boxes narrower than the fp16 spacing (1 px above x = 1024) could collapse to zero width.

7. MINOR, disclosure and one decision. The loss weights are the paper's, not ALDI's, while the plan records "following ALDI's R50-FPN re-implementation recipe" (R/.agent/plans/active/2026-11-27-second-daod-method.md, "Decisions so far").
- ALDI divides every chunk loss by the number of accumulation steps (ALX/aldi/trainer.py L87-88, L106, L135-149), so its AT weighs weak-source : strong-source : pseudo = 1:1:1. In the paper's normalisation that is lambda_unsup = 0.5, lambda_dis = 0.005 on each of three alignment terms (weak source, strong source, weak target).
- The design uses lambda_unsup = 1.0, lambda_dis on two terms, weak source only. Each choice follows the official code, but A4 and A6 do not say that they depart from ALDI, and the table entry "0.01 = ALDI re-implementation" is off by a factor of 2 on the target term.
- Fix: add to A6 "13. Loss weights follow the AT paper (1 : 1.0 : lambda_dis), not ALDI's batch-share weighting (equivalent to 1 : 0.5 : 0.005 per term); the discriminator sees weak source only (official), not weak and strong source (ALDI)", and amend the plan sentence. Do not pilot lambda_unsup.

8. MINOR. One backward per pass must be a stated rule.
- A1 implies it but never says it. With three `scaler.scale(loss).backward()` calls (as train.py:239, 252) the peak is the supervised pass, about 4.9 GiB allocated. One backward over the summed graph holds about 4.0 + 2.0 + 1.6 + 0.4 GiB of activations plus 0.7 GiB of weights, about 8.5 to 9.5 GiB allocated, against 11.2 GiB free (nvidia-smi read-only query: 777 MiB used by the desktop).
- Fix: state the three backward calls in A1 and record `"backward": "per pass"` in the config.

9. MINOR. Wrong reference for the discriminator's cost (D1).
- Measured with forward hooks (snippet t1): the detector costs 190.6 G multiply-adds per image at 720x1280 in eval (body 76.7, FPN 53.4, RPN 46.6, RoI 13.9), about 184 in training; the discriminator 60.8 per P2 map. The 134.38 in TV faster_rcnn.py:394 is torchvision's catalogue figure and carries no resolution.
- The discriminator is 32% of one detector forward and 47% of backbone plus FPN, not 45% of the detector. The time estimate is not affected (finding 11).

10. MINOR. Provenance and reuse details.
- `bdd_at/grid.py` holds POLICY with domain_loss_weight None until locked (E1) and is inside the hashed package (E3), so locking edits a hashed file between pilot and grid. Fix: the driver reads the value from runs/local/at/pilot_lock.json and records that file's sha256 in the run config; the package stays byte-identical.
- `generator_for` returns a torch.Generator and nn.Conv2d init takes none. Use `with torch.random.fork_rng(): torch.manual_seed(<int from the key>); build`. Snippet t3 confirms the global RNG is untouched and the init is a function of the seed. fork_rng is not needed for resume (the model is built before `restore_random_state`, train.py:159-192) but is harmless.
- The pilot's 1,000-image val subset is inline code (train.py:113-117), not importable. It must be re-typed and pinned by a test against the "val" list of runs/local/rq5/pilot/adapt_lighting_N0_a0.9996/selected_images.json.
- Further undisclosed, all immaterial but belong in A6: the discriminator is outside the EMA (official EMA covers the whole state dict, ATC trainer.py L700-719); at N>0 the discriminator sees 1 source map against 2 target maps per update (official: equal counts); erased patches are uniform noise, official is torchvision's normal noise; ALDI's domain labels are the reverse (labeled = 1, ALX/aldi/align.py L80).
- The process pattern of the old drivers (local_revision_runs.py:60) does not know train_at or local_at_*; an old driver started during an AT queue would not refuse. Operational rule only.

11. COST AND MEMORY (point D): the design's estimate is credible and slightly conservative.
Measured basis: ALDI++ adapt 0.592-0.617 s and 2.89 GiB, replay 0.245-0.246 s and 2.74-2.77 GiB (runs/local/rq5/grid/*/train/result.json); source training at batch 4 with AMP 8.69 img/s = 0.460 s per 4 images, peak 4,811,806,208 bytes = 4.48 GiB (runs/local/source/source_seed0/result.json); pilot val pass about 55-58 s (pilot wall minus training seconds over 13 passes).

| Pass (one backward each) | Work | Seconds | Peak allocated |
|---|---|---|---|
| Supervised | student forward+backward on 4 views; discriminator on 1 (N>0) or 2 (N=0) weak-source P2 maps | 0.46-0.47 + 0.03-0.06 | about 4.8-4.9 GiB |
| Pseudo-label | teacher forward on 2 (no grad); student forward+backward on 2 | 0.31-0.34 (ALDI++'s whole unlabeled branch: 0.355) | about 3 GiB |
| Target alignment | student backbone+FPN forward+backward on 2; discriminator on 2 maps | 0.18-0.25 | about 2.5-3 GiB |
| at-adapt total | | 0.99-1.14, central 1.05-1.10 (N=0: +0.03) | about 4.9 GiB (5.2 GB) |
| at-replay total | 1 forward+backward on 4 views | 0.47-0.49 | about 4.65 GiB (5.0 GB) |

12 GB is safe with one backward per pass. Design values: 1.15 and 0.46 s, 5.5-6.5 GB: all on the safe side.

GPU hours (training plus the given overheads of 205 / 208 / 412 / 496 s):
| Block | Runs | Design rates 1.15 / 0.46 | My rates 1.10 / 0.48 | Pessimistic 1.40 / 0.52 |
|---|---|---|---|---|
| A (N=100) | 18 | 9.43 | 9.28 | 10.97 |
| B (N=10) | 18 | 9.43 | 9.28 | 10.97 |
| C (N=0) | 7 | 4.68 | 4.53 | 5.55 |
| D (N=1,000, 3,000 updates) | 18 | 13.45 | 13.23 | 15.78 |
| E (N=1,000, 2,000 updates) | 12 | 7.43 | 7.22 | 8.78 |
| F (lighting N=5,000) | 3 | 9.93 | 9.51 | 12.01 |
| Fallback A | 18 | 9.4 | 9.3 | 11.0 |
| Minimal A+B | 36 | 18.9 | 18.6 | 21.9 |
| Recommended A+B+C | 43 | 23.5 | 23.1 | 27.5 |
| Full A-F | 76 | 54.3 | 53.0 | 64.1 |
| Pilot, 4 runs / 2 runs | | 2.88 / 1.44 | 2.77 / 1.38 | 3.43 / 1.72 |
The design's block and grid arithmetic is right to within rounding (it prints 23.6 and 54.5).

12. TESTS (point E): the list in E5 is not enough. Missing, each with what it asserts:
1. `test_pseudo_targets_reach_the_loss`: with the same RNG, thresholds 0.0 and 1.01 give different loss_classifier; at 0.0 pseudo_boxes > 0. (A port that always trains against empty targets passes the two existing pseudo tests.)
2. `test_pseudo_boxes_stay_in_model_frame`: 96x160 images in a 128/128 detector, stubbed teacher boxes; the targets received by `student.roi_heads.select_training_samples` equal the stub exactly; unequal weak and strong geometry raises.
3. `test_teacher_sees_weak_student_sees_strong`: spy on both backbones' inputs.
4. `test_domain_loss_reverses_into_the_backbone`: the backbone gradient of `domain_loss(D, feature, label)` is minus that of plain BCE(D(feature)); the discriminator's own gradient is identical. (A domain_loss that forgets the reversal passes the existing GRL unit test.)
5. `test_update_steps_discriminator`: after one at-adapt update every discriminator parameter has a non-zero gradient and has changed; the optimizer has 2 param groups; gradients are linear in --domain-loss-weight and zero at weight 0.
6. `test_domain_inputs_and_labels_in_update`: `domain_loss` is called exactly twice per at-adapt update: weak source rows with label 0 (1 row at N>0, 2 at N=0) and the 2 weak unlabeled images with label 1; never a strong view, never a labeled-target row; zero calls in at-replay.
7. `test_update_applies_ema`: teacher_new = alpha x teacher_old + (1 - alpha) x student_new on parameters and float buffers, also on a skipped step; teacher stays in eval and without gradients.
8. `test_supervised_batch_order`: images are [strong(x1), strong(x2), weak(x1), weak(x2)], targets[i] and targets[i+2] are the same boxes, weak equals the stream image.
9. `test_replay_builds_no_unlabeled_objects`: no BDDImages, no "unlabeled" stream or loader, selected_images.json["unlabeled_target"] == [], checkpoint["discriminator"] is None, one param group, and a teacher whose forward raises does not break the update.
10. `test_resume_through_last_pt`: N updates in one go against k updates, atomic_checkpoint, load_checkpoint, N - k updates: student, teacher, discriminator, optimizer state (momentum buffers of both groups), scaler state, RNG state and log rows are equal on CPU. (The existing test re-runs one update from in-memory state and covers neither the file round trip nor the loader restart.)
11. `test_checkpoint_meets_predict_contract`: `load_checkpoint` accepts the file; `predict_frcnn.run_identity` returns every key non-None except epochs; training_completed is True at the end; "model" loads strictly.
12. `test_skip_flag_covers_discriminator`: an injected inf in a discriminator gradient gives amp_step_skipped True and unchanged weights.
13. `test_backbone_level_is_P2`: the feature fed to the discriminator is key "0", 256 channels, spatial size input/4.
14. `test_hash_covers_every_imported_script_module`: every module loaded from R/scripts after importing bdd_at.train appears in implementation_sha256.
15. `test_pilot_val_subset_matches_recorded_pilot` (finding 10).

====================================================================
A. FIDELITY TABLE AND REMAINING DIFFERENCES
====================================================================
| Component | Paper / official code | ALDI on R50-FPN | Design | Disclosed |
|---|---|---|---|---|
| Pseudo-label rule | teacher on weak view, class-wise NMS, score > 0.8, hard label (ATC trainer.py L432-446, L565) | same, eval-mode teacher | same, `>=`, eval-mode teacher | yes (A6.9) |
| Heads with pseudo loss | RoI classification + RPN objectness; regression x0 (L635-642) | same | same, by selecting two keys | n/a |
| lambda_unsup | 1.0 (0.5 in the R101 clipart config) | 0.5 equivalent | 1.0 | not against ALDI (finding 7) |
| Supervised | strong + weak of the same images, weight 1 (L595-601) | same | same, one 4-view forward | yes |
| EMA | 0.9996, before each step, whole state dict | 0.9996 | 0.9996, after each step, detector only (equivalent for the teacher used next step) | rate yes; order no |
| Discriminator | 4 conv3x3 (C->256->128->128->1), LeakyReLU 0.2 (ATC rcnn.py L22-41) | copied | same, 1,033,857 parameters | yes |
| Attached to | res4 / vgg4, stride 16 | p2 (ALX/aldi/config.py L40) | P2, key "0" | yes |
| Reversal, loss | coefficient -1, BCE-with-logits mean, source 0 / target 1 (rcnn.py L45-55, L172-196) | same, labels swapped | same | yes |
| lambda_dis | 0.1 | 0.01 (0.005 per term) | pilot {0.01, 0.1}, tie to 0.01 | yes; rule wrong (finding 1) |
| Discriminator inputs | weak source, weak target (rcnn.py L175-204) | weak source, strong source, weak target | weak source, weak unlabeled target | yes |
| Burn-in | 10k-20k supervised; discriminator weakly pre-trained by a x0.001 term (rcnn.py L247) | separate baseline checkpoint, discriminator fresh | source checkpoint, discriminator fresh | yes |
| Batch | 16 + 16 | 16 weak + 16 strong + 16 target | 2 (two views) + 2 | yes |
| LR, length | 0.04, 50k-80k | 0.06, 60k | 1e-3, 2,000 | yes |

Would a reviewer call it "ALDI++ with a different loss"? Not if the discriminator is shown to train: every difference ALDI's own Table 10 lists between AT and ALDI++ is present. With an untrained discriminator the reviewer's line is "this is Unbiased-Teacher-style mean teacher, not AT". That is finding 1.

Differences from the local ALDI++ port that remain: (1) weak plus strong labeled views in one forward (ALDI++: strong only); (2) unlabeled student view uses three random erasings instead of the MIC mask; (3) hard labels at 0.8 with classification and objectness only, no regression, no teacher pass on student proposals (ALDI++: four soft terms); (4) the threshold defines the targets instead of the sampling; (5) the P2 discriminator and its two terms; (6) 4 supervised views per update, so 0.47 instead of 0.25 s for replay. Shared: source checkpoint, streams, seeds, flips, the strong photometric draw, EMA, LR, warmup, clip, AMP, T, kept model.

====================================================================
2. CORRECTED VALUES
====================================================================
- lambda_dis rule: "tie: take 0.01" becomes "0.1 fixed, 0.01 only on instability" (or "tie: take 0.1").
- Liveness: "within 0.05 of 1.386 = inert" becomes the three-way classification of finding 1.
- Skipped update: defined by a drop of `scaler.get_scale()`, not by the student's norm.
- "0.01 = ALDI re-implementation": ALDI's effective weights are 0.005 per alignment term and lambda_unsup 0.5.
- "about 1,800 times smaller than in ALDI's AT": 600 times once ALDI's division by 3 is counted (0.06 x 60,000 x 0.01 / 3 = 12 against 0.02).
- Detector cost: 190.6 G multiply-adds per image at 720x1280 (eval), not 134.38; discriminator 60.8 G = 32% of it.
- at-adapt 1.05-1.10 s/update (design 1.15); at-replay 0.47-0.49 (design 0.46); peak about 4.9 and 4.65 GiB allocated (design 5.5-6.5 GB).
- Grid totals: recommended 23.5 h (design 23.6), full 54.3 h (design 54.5).
- Gradient clip: "norms 7.8 to 9.2" understates it. ALDI++ adapt has median 9.1-9.4, 90th percentile 13.4-14.4, and the clip is active on 35-41% of updates (replay: median 5.6-5.9, 7-9%), from five adapt and three replay training.jsonl files.
- E6 smoke command: add `--source-checkpoint`.
- A2 "GRL needs no AMP special case": add the fp16 note of finding 6.

====================================================================
3. CONFIRMED
====================================================================
- P2 is key "0", [B, 256, 184, 320], stride 4, after padding 720 to 736 (snippet t1; model.py:17).
- The resize is the identity at 1280x720 and leaves boxes bit-identical; train-mode `transform` draws one value per image from the global CPU RNG, eval mode none (snippet t1; TV transform.py:171-188).
- A re-typed transform, backbone, rpn, roi_heads sequence equals `model(images, targets)` exactly under the same seed, all four differences 0.0 (snippet t2; TV generalized_rcnn.py:96-125).
- Empty target lists work in train mode, alone and mixed: all four losses finite, regression terms 0 (snippet t2; TV rpn.py:202-206, roi_heads.py:586-592).
- With loss_classifier + loss_objectness only, both bbox_pred layers get no gradient and both classification layers do (snippet t2). Selecting keys is required: 0 x NaN is NaN.
- The 4-view forward with duplicated target dicts works and does not mutate the targets; a P2 row from the batch of 4 equals the single-image P2 to float noise (max abs diff 5.8e-4 on random-init features), so reusing the supervised forward for the source term is valid with FrozenBN (snippet t2; model.py:51-54).
- Pseudo boxes from `postprocess_detections` cannot trip the degenerate-box check (TV roi_heads.py:703, 724; generalized_rcnn.py:98-112).
- Gradient reversal negates the feature and encoder gradients and leaves the discriminator's unchanged; row selection confines the gradient to the selected rows (snippet t3).
- Discriminator as a second param group of one SGD under autocast and GradScaler: `unscale_` covers both groups, 10 momentum buffers are in the optimizer state dict (snippet t3, CPU bfloat16).
- `ema_update` raises if the discriminator is a submodule of the student (distill.py:100-102; snippet t3); as a separate module the teacher state dict loads strictly (predict_frcnn.py:67-68).
- The discriminator has 1,033,857 parameters and costs 60.8 G multiply-adds per map (snippet t1).
- Every AT and ALDI line the design cites matches the downloaded sources: trainer.py L523-525, L588-601, L627-650; rcnn.py L22-55, L172-204, L247; config.py L41; faster_rcnn_VGG_cross_city.yaml L43-49; ALDI align.py L37-41, L148-168; config.py L40-44; trainer.py L135-149; both yaml files.
- Paper values: lambda_unsup 1.0, lambda_dis 0.1, threshold 0.8, EMA 0.9996, LR 0.04, 10k + 50k (paper text, Sec. 4.2).
- Frozen hashes: sha256 prefixes of scripts/bdd_adapt/*.py are e993d603, 9e48e21a, 44b8364a, a3d87c4b, 1986380e, equal to the design's constants and to the pilot and grid config.json.
- Step-0 pilot value 0.24967665, identical in all four local pilot runs (runs/local/rq5/pilot_lock.json), so gate 3 at 0.001 is sound.
- Pseudo boxes: 21 to 27 per 2 images in ALDI++ runs, no update with zero, so gate 2 is far from its limit.
- No stage whitelist in predict_frcnn.py:28-34 or freeze_evaluation_plan.py:29-57; `local_revision_runs.{log, run, write_json, prepare_train_dir, finalize}` and `rq5_pilot_lock.{curve, DELTA}` are importable without side effects (main guards at lines 234 and 66).
- Resume (point C): exact in state if the trainer mirrors train.py:150-157 and 186-196, saves "discriminator", keeps the param-group order and the fixed order of passes. The only new randomness is torchvision's own (two more `torch_choice` draws and the samplers), covered by `random_state()` (artifacts.py:43-55). Views are pure functions of (seed, stream, k). The three-package hash of E3 covers every scripts/ module the trainer imports.
- Point F: nothing in the plan needs an edit to scripts/bdd_adapt/ or scripts/bdd_pipeline/. Silent dependencies to pin: the model-frame pseudo boxes (finding 5), the inline val subset (finding 10), same autocast context for teacher and student (finding 6).

====================================================================
4. VERDICT
====================================================================
Yes, after the fixes. The port is recognisably Adaptive Teacher as ALDI re-implemented it, every loss is computable on the installed torchvision without touching the frozen packages, resume can stay exact, 12 GB is safe, and the hours are credible (about 23 h for the recommended grid, 1.4 to 2.9 h of pilot). Before pre-registration, change four things: (1) the lambda_dis rule, which as written will most likely lock a discriminator that never trains, together with a liveness classification that separates "untrained", "discriminator wins" and "contested" and fixes the arm's name in each case; (2) an exit for correctness gate 1; (3) the skipped-update definition that the disqualification rule depends on; (4) the pre-GPU checks: the fifteen added tests, a CPU smoke from the real source checkpoint, and a 3-minute GPU run with AMP before the pilot. Also state one backward per pass, guard the pseudo-box frame, and add the loss-weight and discriminator-input departures from ALDI to the disclosed deviations.

Throwaway snippets (CPU, torch and torchvision only), all in /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/at_break_review/ :
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/at_break_review/t1_shapes.py (transform identity, P2 shape, operation counts)
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/at_break_review/t2_losses.py (loss decomposition, empty targets, gradients, 4 views, frame)
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/at_break_review/t3_grl.py (reversal, scaler, param groups, skipped step, fork_rng, EMA key check)
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/at_break_review/t4_fp16.py (half-precision backward of the weighted discriminator loss)
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/at_break_review/t5_dmove.py (bound on discriminator weight movement)
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/at_break_review/t6_toy2000.py (2,000-update toy at both weights)

UNVERIFIED: everything on CUDA fp16 (reversal, scaler and fork_rng were checked on CPU only); the discriminator dynamics on real P2 features (findings 1 and 6 use synthetic features); the per-pass seconds and memory (estimates from measured ALDI++ and source-training figures); that the downloaded AT and ALDI copies equal the live repositories.
