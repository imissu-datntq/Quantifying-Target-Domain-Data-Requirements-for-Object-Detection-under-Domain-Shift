DESIGN: ADAPTIVE TEACHER (AT; Li et al., CVPR 2022) AS THE SECOND DAOD METHOD, WITH ITS OWN REPLAY ARM

R = /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift (paths below are relative to R). TV = ~/venvs/cv-final/lib/python3.12/site-packages/torchvision/models/detection (torchvision 0.26.0+cu128).
Read-only: nothing written, nothing executed from scripts/ or phase1_initial/, no GPU, no label file opened. Branch alt-2 HEAD is 65e07d1 (plan: .agent/plans/active/2026-11-27-second-daod-method.md); this design is consistent with its "Decisions so far".

WHAT I VERIFIED MYSELF
- Local, read in full: scripts/bdd_adapt/{train,distill,augment,grid,__init__}.py, scripts/bdd_pipeline/{model,artifacts}.py, scripts/predict_frcnn.py, scripts/rq5_pilot_lock.py, scripts/local_revision_runs.py:40-235, tests/test_adapt.py. In part: scripts/analyze_rq5.py:140-260, 320-420, 640-830; scripts/bdd_pipeline/data.py:1-120, 140-233; scripts/freeze_evaluation_plan.py:15-66; .agent/DECISIONS.md:155-300; phase1_initial/docs/adaptive_teacher_execution.md.
- torchvision: generalized_rcnn.py, rpn.py:130-387, roi_heads.py:1-53 and 504-795, backbone_utils.py:20-130, transform.py:86-200, _utils.py (sampler, decode_single), faster_rcnn.py defaults.
- sha256 of scripts/bdd_adapt/*.py equals the values in runs/local/rq5/grid/adapt_compound_N100_s0/train/config.json; sha256 of scripts/bdd_pipeline/*.py equals runs/local/revision/grid/ceiling_e12/fine-tune_compound_Nfull_s0/train/config.json.
- Web facts re-checked against the downloaded copies in the session scratchpad (text only, nothing executed): AT trainer.py L497-660, rcnn.py L22-55 and L167-248, config.py L32-41, faster_rcnn_VGG_cross_city.yaml L29-49; AT paper hyperparameter paragraph; ALDI extras align.py L37-41, L75-94, L148-168, config.py L38-44, trainer.py L135-149, AT-Cityscapes.yaml, MeanTeacher-Cityscapes.yaml; 2PCNet Table 1. Everything else from the web is carried from the six notes and is marked "(notes)".

URL prefixes: ATC = https://github.com/facebookresearch/adaptive_teacher/blob/main ; ALX = https://github.com/justinkay/aldi/blob/7764ba2b13408b4650e5156dcabd5b2b5123a38d ; AT paper = https://arxiv.org/abs/2111.13216 ; ALDI paper = https://arxiv.org/abs/2403.12029 ; 2PCNet = https://arxiv.org/abs/2303.13853.

====================================================================
A. METHOD AS PORTED
====================================================================

A1. One update (stage `at-adapt`), fixed order of forwards
Batch: the same images as the ALDI++ port. Labeled stream 2 images (N=0: 2 source; N>0: 1 source + 1 labeled target; scripts/bdd_adapt/train.py:85-86), unlabeled stream 2 target-train images (whole pool, train.py:112). Stream class, stream names, seeds and flips are imported unchanged (train.py:43-70), so step s of an AT run reads exactly the images and flips of the ALDI++ run with the same seed.

1. Supervised pass, weight 1 (paper Eq. 1; official code): ONE student forward on 4 image-views = [strong(x_i), weak(x_i)] for the 2 labeled images, targets duplicated. Loss = sum of the four torchvision losses (loss_classifier, loss_box_reg, loss_objectness, loss_rpn_box_reg). Source: `all_label_data = label_data_q + label_data_k`, one `branch="supervised"` forward, weight `* 1` (ATC/adapteacher/engine/trainer.py L595-602, L649-650).
   - weak = the stream image (flip only). strong = `strong(image, generator_for(seed, name, k), erase=True, mic=False)`, the identical call as train.py:231, so the strong labeled view is the same tensor as in the ALDI++ run.
   - Source-domain discriminator term is added to this backward: lambda_dis * BCE(D(GRL(P2 of the weak SOURCE rows)), 0). Features are taken from this forward instead of a second backbone pass; with FrozenBN the value and gradient are the same (model.py:51-54 freezes every BN).
2. Pseudo-label pass, weight lambda_unsup = 1.0 (paper; official VGG config L47):
   - Teacher (EMA, eval, no grad) on the weak unlabeled view; `bdd_adapt.distill.pseudo_labels` unchanged (distill.py:22-30): eval post-processing (score 0.001, per-class NMS 0.5, top 100; model.py:48-49), keep score >= 0.8, hard class labels.
   - Student forward on the strong unlabeled view = `strong(image, generator_for(seed, "unlabeled", k), erase=True, mic=False)` (photometric + three random erasings; no MIC).
   - Loss = loss_classifier + loss_objectness only; both box-regression losses dropped (ATC trainer.py L635-642). The same RoI-level pseudo boxes supervise RPN and RoI head (trainer.py L588-593).
   - An image with no pseudo box is a background image (TV rpn.py:202-206, roi_heads.py:586-592).
3. Target-domain discriminator pass: student `transform` + `backbone` only on the WEAK unlabeled view, P2 -> GRL -> D; loss lambda_dis * BCE(D(.), 1) (ATC rcnn.py L175-204; weak views confirmed by the author, issue #16 (notes)).
4. `scaler.unscale_`, clip, `scaler.step`, `scaler.update`, then `ema_update(teacher, student, 0.9996)` (distill.py:97-108, unchanged).

Total: L = L_sup(strong+weak labeled) + 1.0 * (L_cls^pseudo + L_obj^pseudo) + lambda_dis * (L_D^src + L_D^tgt), paper Eq. 6.

A2. Computability on the installed torchvision (checked)
- Train-mode `GeneralizedRCNN.forward` = transform -> degenerate-box check -> backbone -> rpn -> roi_heads (TV generalized_rcnn.py:96-125). A 15-line `detector_losses(model, images, targets)` in the new package repeats exactly these calls and also returns the feature dict, so P2 is available without a hook or a second pass.
- `backbone(x)` returns an OrderedDict with keys "0","1","2","3","pool" (TV backbone_utils.py:56-59, 92-96). "0" is P2: 256 channels, stride 4. A 720x1280 image is padded to 736x1280 (size_divisible 32, model.py:17), so P2 is [B,256,184,320].
- rpn returns {loss_objectness, loss_rpn_box_reg} (TV rpn.py:375-386), roi_heads returns {loss_classifier, loss_box_reg} (TV roi_heads.py:778-784). The pseudo loss keeps two of the four keys; nothing inside torchvision is patched.
- RPN samples 256 anchors per image, RoI head 512 proposals at 0.25 positives, ground-truth boxes appended (TV faster_rcnn.py:186, 198-199; roi_heads.py:658): same semantics as detectron2's defaults that AT uses.
- Pseudo boxes come from `postprocess_detections` (clipped, boxes under 1e-2 removed; TV roi_heads.py:703, 724), so the degenerate-box assertion cannot fire.
- AMP: every custom loss is computed after `.float()`, as distill.py does. GRL is a custom autograd Function (identity forward, negated gradient); it needs no AMP special case.

A3. Discriminator
| Item | Value | Source |
|---|---|---|
| Architecture | Conv3x3(256->256, pad 1), LeakyReLU(0.2), Conv3x3(256->128), LeakyReLU, Conv3x3(128->128), LeakyReLU, Conv3x3(128->1); no normalisation; default init; per-location logit map; 1,033,857 parameters | official code (ATC rcnn.py L22-41) |
| Attached to | FPN P2, torchvision key "0" | ALDI re-implementation (ALX/aldi/config.py L40; the official configs use res4 / vgg4) |
| GRL coefficient | -1, no ramp | official (rcnn.py L45-55); ALDI the same |
| Loss | BCE-with-logits against a constant map, mean over locations; source 0, target 1 | official (rcnn.py L172-173, L189, L196) |
| Weight lambda_dis | 0.01 or 0.1, locked by the pilot (section C); default 0.01 | 0.01 = ALDI re-implementation on R50-FPN (config.py L41); 0.1 = paper and official default (config.py L41 of AT) |
| Inputs | weak source (label 0), weak unlabeled target (label 1) | official; ALDI also feeds strong source |
| Labeled target images | NOT a discriminator input | our choice (section B) |
| Where it lives | a separate nn.Module, own optimizer param group, saved under checkpoint key "discriminator"; never in the detector state dict | forced by predict_frcnn.py:67-68 (strict load) and distill.py:101-102 (equal key sets) |
| Optimizer | same SGD, same LR, momentum, weight decay as the student | official (one optimizer) |
| Init | inside `torch.random.fork_rng`, seeded from `generator_for(seed, "discriminator")`, so creating it does not shift the global RNG | our choice |

A4. Every setting and its origin
| Setting | Value | Origin |
|---|---|---|
| Detector, input, init | torchvision Faster R-CNN R50-FPN, 1280x720, from runs/local/source/source_seed0/best.pt | project protocol; R50-FPN + COCO init matches ALDI's AT, not the paper (VGG16 / R101-C4) |
| Burn-in | none; the source checkpoint (12 epochs, flips only: its config.json has horizontal_flip true, batch 4) plays that role | ALDI re-implementation ("best standard burn-in checkpoint ... trained w/o ema and strong augs", ALX/configs/cityscapes/MeanTeacher-Cityscapes.yaml header) |
| Teacher at step 0 | copy of the student | paper, official (trainer.py L523-525) |
| EMA alpha | 0.9996, every update | paper, official config L46, ALDI |
| Pseudo-label threshold | 0.8 | paper, official config L43, ALDI |
| lambda_unsup | 1.0 | paper, official config L47 |
| Pseudo losses | RoI classification + RPN objectness only | paper Eq. 2, official, ALDI |
| Strong augmentation | jitter (contrast, brightness, saturation U(0.6,1.4), p 0.8), grayscale p 0.2, blur p 0.5, three random erasings p 0.7/0.5/0.3 (augment.py:14, 50-79) | ALDI's version of the AT/Unbiased-Teacher set (no hue) |
| Weak augmentation | flip p 0.5 | official minus the resize to 600 |
| Batch | 2 labeled images in 2 views + 2 unlabeled | our choice (project constraint); official is 16+16 |
| LR, warmup, momentum, weight decay, clip, AMP | 1e-3 constant after 50 warmup updates, 0.9, 5e-4, 10.0, on | project protocol (bdd_adapt/grid.py:10-11; train.py:305-311), not AT's (0.04 at 16+16, 1,000 warmup, 1e-4, no clip, no AMP) |
| Run length | max(2000, 2N) updates | our choice: ALDI++'s locked T, kept for pairing (section C) |
| Kept model | final EMA teacher, no checkpoint selection | project protocol |

A5. Differs from our ALDI++ port in
| Component | ALDI++ port | AT port |
|---|---|---|
| Labeled views | strong only, 2 image-views per update (train.py:231) | strong + weak of the same 2 images, 4 image-views in one forward |
| Unlabeled student view | photometric + MIC 0.5/32 px (train.py:245) | photometric + random erasing |
| Unlabeled loss | soft distillation on 4 outputs, teacher re-run on the student's proposals (distill.py:67-91) | hard labels at 0.8; classification + objectness only; no box regression |
| Role of the 0.8 threshold | sampling only (distill.py:4-5) | defines the loss targets |
| Feature alignment | none | image-level adversarial discriminator on P2 |
| Extra trainable module | none | discriminator, 1.03 M parameters |
| Identical | source checkpoint, streams, seeds, nested subsets, 2+2 images, EMA 0.9996, LR, warmup, clip, AMP, run length, teacher kept | |

A6. Deviations that must be disclosed
1. R50-FPN with COCO-initialised source model; discriminator on P2 instead of res4/vgg4 (follows ALDI's re-implementation).
2. lambda_dis chosen between the two published values by the lighting-val pilot.
3. Fixed 1280x720; no resize to 600, no multi-scale.
4. No burn-in stage; the discriminator starts untrained (the official code pre-trains it weakly on source during burn-in through a x0.001 term, rcnn.py L247, which the author calls a bug, issue #9 (notes)).
5. 2+2 images, LR 1e-3, 2,000 updates, weight decay 5e-4, clip 10, AMP: 25 to 50 times fewer updates and a 40 times lower LR than the paper.
6. Semi-supervised use is our extension: labeled target images join the labeled stream, get supervised losses in both views, are not discriminator inputs, and stay in the unlabeled pool.
7. Final EMA teacher kept; AT's authors pick the best checkpoint by hand on the target curve (issue #51 (notes)).
8. Strong augmentation without hue jitter, fixed operation order (the hash-frozen bdd_adapt.augment functions).
9. Teacher in eval mode for pseudo-labelling (official leaves it in train mode; only the RPN top-k differs with FrozenBN); `>= 0.8` instead of `> 0.8`.
10. Weak-source features for the discriminator reused from the supervised forward.
11. Student parameters clipped at 10.0 exactly as ALDI++ (train.py:255); discriminator parameters clipped separately at 10.0 and logged.
12. Clean re-implementation; no code copied (AT repository is CC BY-NC 4.0, ALDI has no license; both (notes)).

====================================================================
B. AT'S OWN REPLAY ARM (stage `at-replay`)
====================================================================

B1. Definition: one switch, `unlabeled = pool if stage == "at-adapt" else []`, the same construction as train.py:112.
| Component | In `at-replay` |
|---|---|
| Supervised loss on strong + weak views of the 2 labeled images | stays |
| Source replay (1 source + 1 labeled target; 2 source at N=0) | stays |
| Strong augmentation with erasing on the labeled strong view | stays |
| EMA teacher 0.9996, kept and scored | stays (never used in a forward) |
| LR, warmup, clip, AMP, run length, seeds, streams, subsets | identical |
| Teacher forward, pseudo-labels, L_cls^pseudo, L_obj^pseudo | vanish |
| Strong view of unlabeled images | vanishes |
| L_D^tgt | vanishes (its only input is the unlabeled stream) |
| L_D^src, the discriminator, its optimizer group | vanish (see B2) |

B2. Ambiguous components and the pre-registered choice
1. Discriminator without a target stream.
   - Option R0 (recommended): no discriminator at all in replay.
   - Option R1: keep it, fed weak source (0) against the weak labeled-target image (1); exists only for N>0.
   - Option R2: keep the source-only term; degenerate (one class).
   - Why R0: (a) in AT the domain-1 input IS the unlabeled stream, so "remove the unlabeled stream" removes it with no new mechanism; (b) R1 is a new method (adversarial alignment against 10 or 100 images, each seen 200 or 20 times) that AT does not define and that would put an unstable component into the control; (c) R0 credits everything alignment does to "adaptation", so it is the choice that makes the headline harder to pass; (d) R0 exists at N=0, R1 does not.
2. Domain label of labeled target images in the ADAPT arm.
   - Option A-a (recommended): not a discriminator input; the discriminator sees weak source (0) and weak unlabeled target (1), as in AT.
   - Option A-b: fed with label 1. Then "minus the unlabeled stream" would leave R1 in replay.
   - Option A-c: label 0, the literal behaviour of the official code for any labeled image (rcnn.py L187-189); wrong for target images and contradicts their label 1 when the same image is drawn from the unlabeled pool.
   - A-a and R0 belong together and are the minimal extension of AT.
3. Weak labeled view: stays. It needs no unlabeled data, so by ALDI's rule ("any technique that does not need target-domain data to run should also be used by source-only and oracle models", ALDI paper Sec. 6.1 (notes)) it belongs in the control.
4. Global RNG: replay has fewer forwards, so torchvision's anchor and proposal sampling (TV _utils.py:55-56) differs between arms at the same seed, as for ALDI++. Disclosed, not fixed.

B3. Difference from the existing ALDI++ replay arm
- Exactly one ingredient: the supervised batch also contains the un-augmented (flip-only) view of the same two labeled images, so 4 image-views per update instead of 2.
- Labeled images, order, flips and the strong views are identical tensors; EMA, LR, run length identical.
- Consequences:
  - The existing replay runs cannot be reused: AT's labeled recipe differs, so its control must be re-run from the new trainer (precedent: ALDI App. A.7, method-specific source-only models (notes)).
  - The two control arms are near-duplicates and are expected to land close together (ALDI found method-specific source-only models "nearly identical" (notes)). The second method therefore replicates the decomposition with a different ADAPTATION part (hard labels + adversarial alignment against soft distillation + MIC), not an independent non-adaptation part. This has to be said in the result note; the analysis reports replay_AT - replay_ALDI++ with its interval (section F).

====================================================================
C. HYPERPARAMETERS AND THE PRE-REGISTERED PILOT
====================================================================

C1. Fixed from publications, no tuning: threshold 0.8, EMA 0.9996, lambda_unsup 1.0, discriminator architecture, GRL -1, P2 attachment, augmentation set.
C2. Fixed from the project protocol, no tuning: LR 1e-3, warmup 50, batch 2+2, AMP, clip 10, T = 2,000.
- T is NOT re-piloted. Reasons: same labeled exposure per update as ALDI++ (one labeled target image per update, DECISIONS.md:287); cell-by-cell pairing with the ALDI++ runs; and the final update is kept, so the value at T is what matters.
- Consequence, disclosed: after 2,000 updates the teacher still carries 0.9996^2000 = 0.45 of the source initialisation (analyze_rq5.py:196-197).
C3. Piloted on lighting val only: lambda_dis in {0.01, 0.1}, the two published values.

C4. Pilot rule, to be written into DECISIONS.md before any AT run exists (style of DECISIONS.md:176-181)
- Runs: `at-adapt`, lighting, seed 0, N in {0, 100} x lambda_dis in {0.01, 0.1}; 2,000 updates each. EMA teacher evaluated at step 0 and every 500 updates on the same fixed 1,000-image lighting-val subset as the 2026-11-03 pilot (train.py:113-117, 35).
- lambda_dis: the value with the higher mean, over its two runs, of the teacher's reliable mAP at step 2,000 (the kept update, not the peak). Within delta = 0.005: take 0.01. A value is disqualified if either of its runs raises a non-finite loss or skips more than 1% of its updates after update 50.
- T = 2,000 and alpha = 0.9996 are not selected.
- Correctness gate, all three required before the grid may start:
  1. under the chosen lambda_dis the N=0 teacher at 2,000 is not more than delta below its step-0 value (the 2026-11-03 gate, rq5_pilot_lock.py:45);
  2. mean pseudo boxes per unlabeled image over the run is at least 1 (the ALDI++ logs show about 10 per image at 0.8 on compound: runs/local/rq5/grid/adapt_compound_N100_s0/train/training.jsonl, steps 1998-2000 have 18 to 25 boxes per 2 images);
  3. the step-0 value equals the ALDI++ pilot's step-0 value 0.2497 (DECISIONS.md:267) within 0.001: same source model, same evaluation path.
- If the gate fails: debug the port. If both values are disqualified: no grid; the outcome "AT is not stable under this protocol" is reported and the user decides. There is no second round and no third value.
- Reported, not gating:
  - Discriminator liveness: mean of L_D^src + L_D^tgt over updates 1,501-2,000 against 2 ln 2 = 1.386, and its location accuracy. If within 0.05 of 1.386, the note says the alignment term was inert in this regime.
  - Whether each curve at 2,000 is within delta of its own maximum.
  - Measured seconds per update and peak memory, which replace the estimates of section D.
- Cost: 4 runs x (2,000 x about 1.15 s + 5 validation passes of about 58 s) = about 2.9 h. Cheaper form: only lambda_dis = 0.01 as a pure gate, 2 runs, about 1.5 h.
- Why piloting lambda_dis is safe for the claim: it selects in favour of the adapt arm; the replay arm has no such parameter.

====================================================================
D. GRID, HOURS, DISK
====================================================================

D1. Planning values (UNVERIFIED until the pilot's first minutes)
- `at-replay`: about 0.46 s/update (range 0.42-0.52). Basis: the source model trained at batch 4 with AMP at 8.69 img/s = 0.46 s per 4-image update, peak 4.81 GB allocated (runs/local/source/source_seed0/result.json).
- `at-adapt`: about 1.15 s/update (range 1.0-1.4). Basis: 0.46 (supervised, 4 views) + about 0.33 (pseudo branch; ALDI++'s whole unlabeled branch measures 0.61 - 0.25 = 0.36 s) + about 0.35 (2 backbone-only passes on weak target images, discriminator on 3 to 4 P2 maps). The discriminator costs about 61 G multiply-adds per 184x320 map against 134.38 G for the whole detector at 800x1333 (TV faster_rcnn.py:394).
- Cross-check: the phase-1 run of the official AT code measured 1.436 s against 0.317 s for a supervised step, a ratio of 4.5 (phase1_initial/docs/adaptive_teacher_execution.md:77-93; R101-C4, 1+1 images, no AMP); 4.5 x 0.245 s = 1.10 s.
- Peak memory: estimated 5.5 to 6.5 GB allocated; fits 12 GB.
- Overhead per run (start, checkpoints, prediction), from the drivers-scoring note: compound 205 s, weather 208 s, lighting 412 s, source-domain run 496 s.

D2. Blocks (all runs use nested_rows(pool, N, seed), data.py:90-96, so subsets equal FT's and ALDI++'s)
| Block | Runs | Updates per run | Training h | Overhead h | Total h |
|---|---|---|---|---|---|
| A: N=100, at-adapt + at-replay, 3 shifts, seeds 0/1/2 | 18 | 2,000 | 5.75 + 2.3 | 1.4 | 9.4 |
| B: N=10, same | 18 | 2,000 | 5.75 + 2.3 | 1.4 | 9.4 |
| C: N=0, at-adapt seeds 0/1 x 3 shifts + at-replay source seed 0 | 7 | 2,000 | 3.8 + 0.3 | 0.6 | 4.7 |
| D: N=1,000 matched passes, both arms, 3 shifts, 3 seeds | 18 | 3,000 | 8.6 + 3.5 | 1.4 | 13.4 |
| E: N=1,000 original length, at-adapt 3 seeds + at-replay seed 0 | 12 | 2,000 | 5.75 + 0.8 | 0.9 | 7.4 |
| F: lighting N=5,000, at-adapt, 3 seeds | 3 | 10,000 | 9.6 | 0.4 | 10.0 |

D3. Grids
| Grid | Blocks | Runs | GPU h (range) | With the 4-run pilot |
|---|---|---|---|---|
| Fallback | A | 18 | 9.4 (8-11) | 12.3 |
| MINIMAL (headline rule as written) | A + B | 36 | 18.9 (17-22) | 21.8 |
| RECOMMENDED | A + B + C | 43 | 23.6 (21-27) | 26.5 |
| FULL (mirror of ALDI++'s 46 + 30 runs) | A to F | 76 | 54.5 (47-64) | 57.4 |

- Why three seeds in both arms: the headline counts seeds common to adapt, replay and FT (analyze_rq5.py:358, 406, 412).
- Why add block C to the minimal grid: N=0 is the setting AT is defined for. It shows whether AT adapts at all here (ALDI++ gains +0.006 to +0.011 over the source model at N=0), and section F needs that fact to qualify the claim.
- Why not blocks D to F by default: N=1,000 and 5,000 are outside the headline (DECISIONS.md:343) and cost 31 h.
- Launch order A, B, C, so an interrupted queue leaves whole blocks. The set of blocks to be scored is fixed before launch; only complete blocks enter the plan.
- Fallback A alone evaluates the rule at N=100 only. N=100 is the budget where the FT-reference and source-reference shares agree (0.76-0.90 against 0.80-0.87 for ALDI++); at N=10 FT is below the source model.
- Scoring (CPU), recommended grid: 88 entries (42 runs x 2 test sets + 1 run x 4), about 1.7 h by the recorded formula.
- Disk, recommended grid: about 5.1 GB of predictions (14 x 82 MB + 14 x 86 MB + 14 x 180 MB + 216 MB); transient last.pt about 0.5 GB (UNVERIFIED); 375 GB free.

====================================================================
E. IMPLEMENTATION PLAN
====================================================================

E1. Files (new; scripts/bdd_adapt/ and scripts/bdd_pipeline/ untouched)
| File | Content | Lines (est.) |
|---|---|---|
| scripts/bdd_at/__init__.py | docstring: sources, licenses, no code copied | 6 |
| scripts/bdd_at/align.py | `GradientReversal`, `grad_reverse(x)`, `ImageDiscriminator(in_channels=256)`, `domain_loss(discriminator, feature, label)`, `DOMAIN_LEVEL = "0"`, `build_discriminator(seed)` | 60 |
| scripts/bdd_at/losses.py | `detector_losses(model, images, targets) -> (losses, features)`; `pseudo_label_losses(student, teacher, weak, strong_views, threshold) -> (losses, diagnostics)`; `backbone_level(model, images, level)` | 90 |
| scripts/bdd_at/train.py | `labeled_views`, `unlabeled_views`, `build_config`, `provenance`, `update(...)` (one step), `train(args)`, `parser()`, `main()` | 340 |
| scripts/bdd_at/grid.py | `POLICY` (domain_loss_weight None until locked), `PILOT`, `BLOCKS`, `rows(policy, blocks)`, `updates_of`, `train_arguments`, `require_locked` | 90 |
| scripts/train_at.py | 4-line entry | 4 |
| scripts/local_at_pilot.py | pilot queue with argparse and `--dry-run` | 100 |
| scripts/at_pilot_lock.py | rule C4 -> runs/local/at/pilot_lock.json | 80 |
| scripts/local_at_grid.py | grid queue modelled on local_revision_runs.py | 210 |
| scripts/analyze_rq5_at.py | per-method tables, cross-method table, verdicts, figures | 330 |
| tests/test_at.py, tests/test_at_grid.py, tests/test_analyze_rq5_at.py | section E5 | 550 |
Total about 1,300 lines of code and 550 of tests.

E2. Imported unchanged
- bdd_adapt.train: `Stream`, `loader`, `transpose`, `labeled_plan`, `run_updates`, `LABELED_PER_STEP`, `UNLABELED_PER_STEP`, `PILOT_VAL_IMAGES`.
- bdd_adapt.augment: `strong`, `generator_for`. bdd_adapt.distill: `pseudo_labels`, `ema_update`, `THRESHOLD`.
- bdd_pipeline: `build_model`, `MODEL_CONTRACT`, `SCHEMA`, `atomic_checkpoint`, `atomic_json`, `environment`, `load_checkpoint`, `random_state`, `restore_random_state`, `seed_everything`, `BDDDetection`, `BDDImages`, `domain_rows`, `nested_rows`, `read_manifests`, `selection_rows`, `evaluate_model`, `choose_device`.
- local_revision_runs: `log`, `run`, `write_json`, `prepare_train_dir`, `finalize` (rows carry kind="adapt", so no weights are kept; lines 129-155).
- rq5_pilot_lock: `curve`, `DELTA`.

E3. Trainer contract
- Stage strings `at-adapt` and `at-replay`. Reason: the run identity copied into manifests and scored metrics has no method field (predict_frcnn.py:28-34), and neither predict_frcnn.py nor freeze_evaluation_plan.py restricts the stage.
- CLI: the flags of train.py:294-322 plus `--domain-loss-weight`, `--unsup-loss-weight` (default 1.0). Same guards as train.py:97-106 (lighting-only evaluation, smoke-only pool limits).
- Config keys: all of train.py:126-146, with `method`, `augmentation`, `kept_model` rewritten, plus `labeled_views_per_update` 4, `unsup_loss_weight`, `domain_loss_weight`, `discriminator` {level, architecture, grl}, `components` {pseudo_label_loss, discriminator} (both false in replay). `epochs: None`, `floor_steps` and `total_updates` stay for the run identity. `effective_batch_size` = 6 (adapt) or 4 (replay): image-views with a detection loss.
- Provenance: `implementation_sha256` = {"bdd_at/<file>", "bdd_adapt/<file>", "bdd_pipeline/<file>", "train_at.py", "prepare_revised_bdd100k.py"} -> sha256. Unlike the existing trainers (train.py:129) it also records the two imported packages.
- Checkpoint: keys of train.py:273-278 plus `"discriminator"` (state dict or None). `checkpoint["model"]` is the teacher and loads strictly into `build_model("none")`.
- Resume: identical to train.py:150-157, 186-196 (config equality, last.pt in the run folder, student/teacher/discriminator/optimizer/scaler/RNG restored, log trimmed, loaders rebuilt with their own generator).
- Failure handling: non-finite loss raises (as train.py:237); non-finite gradient under AMP is a skipped step with the EMA still applied (train.py:255-259).
- Files per run: as train.py:179-185, 289; training.jsonl also logs loss_D_src, loss_D_tgt, discriminator accuracy, both gradient norms, pseudo_boxes.

E4. Drivers
- `local_at_grid.py`: `--blocks`, `--dry-run`, output root runs/local/at/, flock on driver.lock, pgrep refusal with a pattern covering local_revision_runs, local_rq5_grid, local_campaign, local_at_grid, local_at_pilot, train_adapt, train_frcnn, train_at, predict_frcnn (the existing pattern, local_revision_runs.py:60, does not know the new names). Per run: the sequence of local_revision_runs.py:199-230 including the update-count assertion; prediction with `--amp --batch-size 4 --workers 4`.
- One plan over the new manifests only: runs/local/at/final_plan.json, scored into runs/local/at/scored/. This is the fourth local opening of the held-out labels and needs the user's approval and a DECISIONS entry; the tracking exception in CLAUDE.md does not cover a fourth scored directory.

E5. Unit tests (CPU, `small_detector()` pattern of tests/test_adapt.py:22-26)
tests/test_at.py
- `test_detector_losses_match_model_forward`: with the same seed, equals `model(images, targets)` key by key.
- `test_pseudo_losses_keep_classification_only`: keys are loss_classifier and loss_objectness; after backward `bbox_pred` of RPN and RoI head have no gradient, `cls_score` and `cls_logits` have one.
- `test_no_pseudo_labels_is_finite_background_loss`: threshold 1.01 gives 0 boxes and finite losses.
- `test_teacher_gets_no_gradient_and_must_be_eval`.
- `test_gradient_reversal_negates_feature_gradient_only`: feature gradient is the negative of the un-reversed one; discriminator parameter gradients are unchanged.
- `test_discriminator_shape_and_parameter_count`: [2,256,23,40] -> [2,1,23,40]; 1,033,857 parameters.
- `test_domain_loss_labels`: source 0, target 1; loss near 0 when the logit sign matches.
- `test_source_domain_term_uses_weak_source_rows_only`: gradient reaches the backbone only through those rows; no labeled-target row enters.
- `test_labeled_views`: weak equals the stream image; strong equals `strong(image, generator_for(seed, name, k), erase=True, mic=False)`; boxes shared.
- `test_unlabeled_student_view_erases_and_does_not_mask`.
- `test_streams_are_the_aldi_port_objects`: `bdd_at.train.Stream is bdd_adapt.train.Stream`, same names and plan.
- `test_replay_update_has_supervised_losses_only`: no discriminator, no teacher forward, four loss keys.
- `test_adapt_and_replay_configs_differ_only_in`: stage, method, unlabeled_target_images, unlabeled_per_update, effective_batch_size, components.
- `test_checkpoint_model_loads_strictly_into_detector`: no discriminator key in "model"; teacher and student key sets equal.
- `test_discriminator_creation_leaves_global_rng_untouched` and `test_discriminator_init_is_a_function_of_seed`.
- `test_update_is_reproducible_from_saved_state`: save state and RNG, run one update twice, tensors equal.
- `test_frozen_packages_unchanged`: sha256 of scripts/bdd_adapt/*.py and scripts/bdd_pipeline/*.py equal the constants recorded by the existing runs (bdd_adapt: __init__ e993d603..., augment 9e48e21a..., distill 44b8364a..., grid a3d87c4b..., train 1986380e...).
- `test_provenance_lists_three_packages`.
tests/test_at_grid.py
- `test_blocks_counts_and_order` (18/18/7/18/12/3), `test_update_counts` (2,000; 3,000; 10,000), `test_three_seeds_in_both_arms_at_headline_budgets`, `test_run_ids_unique_and_stage_names_distinct_from_aldi`, `test_policy_refuses_until_locked`, `test_train_arguments_parse_with_the_trainer_parser`, `test_frozen_policies_are_not_mutated`, `test_process_pattern_covers_every_driver_and_trainer`, `test_dry_run_starts_nothing`.
- Pilot lock: `test_tie_takes_fpn_value`, `test_higher_value_beyond_delta_wins`, `test_disqualified_value_is_dropped`, `test_gate_fails_when_n0_drops`, `test_gate_fails_without_pseudo_boxes`, `test_gate_fails_on_step0_mismatch`.
tests/test_analyze_rq5_at.py (synthetic scored trees as in tests/test_analyze_rq5.py:1103-1156)
- `test_share_rows_equal_analyze_rq5_on_relabelled_tree`, `test_headline_uses_headline_check_unchanged`, `test_aldi_rows_reproduce_existing_tables`, `test_verdicts` (one case per outcome of rule F3), `test_cross_method_rows_pair_seed_and_resample`, `test_refuses_mixed_bootstrap`, `test_refuses_foreign_stage_in_a_tree`, `test_fresh_output_directory_required`.
Do not test for identical GPU logs: resume is exact in state, not bit-identical on the GPU (HANDOFF crash note).

E6. CPU smoke test (reads train images and train annotations only; no GPU, so no GPU approval needed, but it is the implementer's step, not done here)
1. `train_at.py --stage at-adapt --domain compound --budget 10 --seed 0 --smoke --limit-pool 8 --floor-updates 2 --save-every-updates 1 --device cpu --output-dir <scratch>/a`.
2. The same with `--stop-after-updates 1`, then `--resume <dir>/last.pt`; teacher, student and discriminator tensors and training.jsonl equal run 1 (the ALDI++ CPU smoke resume was bit-identical).
3. The same pair for `--stage at-replay`.
4. `--dry-run` for both stages.
Expect about 45 s per CPU update (ALDI++ was about 23 s) plus two passes over the 1.45 GB annotation file per labeled dataset.

====================================================================
F. ANALYSIS AND THE GENERALISATION RULE
====================================================================

F1. Script `scripts/analyze_rq5_at.py --ft-scored runs/local/campaign/scored --aldi-scored runs/local/rq5/scored --aldi-revision-scored runs/local/revision/scored --at-scored runs/local/at/scored --output-dir <new>`.
- Loads with `analyze_campaign.load`; stops unless `shared_resamples` passes over all trees (analyze_rq5.py:211-229).
- Calls the pure functions of analyze_rq5.py with the stage as a parameter (`arm_runs`, `paired_delta`, `replay_share`, `quotable`, `headline_check`, `versus_zero_shot`, `equivalent_budget`); analyze_rq5.py is not edited.
- Share rows use `row_rng(seed + 2, shift, n)` and `row_rng(seed + 4, shift, n)`, the streams of analyze_rq5.py:745-755. These are one generator per row, so the ALDI++ rows reproduce rq5_replay_share.csv exactly and both methods get the same seed redraws. Delta rows use new per-row streams (seed + 20 and up); their interval bounds differ from analyze_rq5.py's sequential stream in late decimals, which is stated.
- Alternative not recommended: give AT the stage names adapt/replay and run `analyze_rq5.main --da-scored runs/local/at/scored` unmodified. It needs no new per-method code, but the method is then identified by directory only.

F2. Outputs
- Per method (AT; same columns as the ALDI++ files): at_delta.csv, at_replay_share.csv, at_replay_share_vs_source.csv, at_vs_zero_shot.csv, at_attribution.csv (seed 0), at_forgetting.csv, at_delta_per_class.csv (the four reliable classes).
- methods_cross.csv, one row per shift x N:
  - seed means of FT, adapt and replay for both methods, with seed counts;
  - gain, replay_part, distill_part (= adapt - replay) with intervals, share with interval, quotable, direction, for both methods;
  - adapt_AT - adapt_ALDI++ and replay_AT - replay_ALDI++, paired by sampling seed and test resample;
  - distill_part_AT - distill_part_ALDI++ (seeds redrawn jointly for the four arms).
- summary.json: `headline` per method and budget, `generalisation` verdict per budget, discriminator liveness from the training logs, the rule text.
- Figures: (1) per shift, reliable mAP against N for FT and the four arms; (2) share against FT with 95% interval for 2 methods x 3 shifts x N in {10, 100}, reference line at 0.5; (3) distill_part with interval for both methods.

F3. Generalisation rule (to be committed to DECISIONS.md before the AT pilot)
1. Per-method verdict H_m(N), m in {ALDI++, AT}, N in {10, 100}: `headline_check` unchanged (analyze_rq5.py:396-415; CLAIM_RULE, 162-167). All three shifts; at least 3 seeds common to adapt_m, replay_m and FT; adapt_m - FT > 0; share_m > 0.5 with the lower 95% bound above 0.5; at most 5% undefined replicates. H_ALDI++ is the recorded one (true at both budgets).
2. Wording per budget:
   - Both true: "In both mean-teacher DAOD methods tested (ALDI++ and Adaptive Teacher), most of the advantage over fine-tuning at N labeled images is reproduced by the method's own control arm, which has no unlabeled target stream." May add "the finding is not specific to ALDI++". Must not say "mean-teacher methods in general" or "DAOD in general" without "the two tested, under this protocol".
   - AT fails on direction (adapt_AT - FT <= 0 in some shift): "Adaptive Teacher gives no advantage over fine-tuning at N in <shifts>; there is no gain to decompose." The headline stays specific to ALDI++ at that N.
   - AT fails on the share with an advantage in every shift: "The control-arm finding does not carry over to Adaptive Teacher at N in <shifts>: there <share, interval> of its advantage needs the unlabeled stream." Reported with the same prominence as the headline.
   - AT fails only on seeds or undefined replicates: "not determined".
   - Budgets are never pooled; shifts are never pooled.
3. The share against the source model is printed next to every share (required at N = 10 by DECISIONS.md:344).
4. Unlabeled-stream contribution d_m(N) = adapt_m - replay_m (seed-paired): "meaningful" if d >= 0.005 with the lower bound above 0; "harmful" if d <= -0.005 with the upper bound below 0; otherwise "no meaningful contribution". If AT's share exceeds 1, the wording is "more than all of AT's advantage is reproduced without the unlabeled stream; the stream lowers mAP by d".
5. Qualifier from N=0 (block C): if adapt_AT(0) - source model is not meaningful in a shift, every generalisation sentence carries "in this protocol Adaptive Teacher shows no unsupervised gain over the source model in <shifts>".
6. Independence statement, always printed: replay_AT - replay_ALDI++ with its interval, and the sentence that the two control arms differ only by the weak labeled view.
7. Nothing is re-tuned or re-run after scoring; one plan, one scoring. A run that raises a non-finite loss is resumed once from its last checkpoint; if it fails again its cell is "not determined".
8. Status: confirmatory with respect to AT's own data (the rule precedes every AT result), but written after the ALDI++ results were seen; choosing AT and option R0 was done knowing ALDI++'s shares.

====================================================================
G. RISKS AND WHAT TWO METHODS CAN SHOW
====================================================================

| Risk | Evidence | Mitigation |
|---|---|---|
| AT hurts on BDD100K night, so the result reads as a strawman | 2PCNet Table 1: AT 38.5 against source-only 41.1 and oracle 46.2; traffic light 29.1 against 41.0, traffic sign 43.9 against 56.5, pedestrian 42.3 against 50.0, car 60.8 against 66.6. These four are exactly this project's reliable roster. How 2PCNet ran AT is UNVERIFIED | ALDI's validated R50-FPN recipe; pilot gate; best of two published lambda_dis; block C; per-class table; rule F3.4-5 fixes the wording for a negative contribution |
| Discriminator inert | LR x updates x weight is about 1,800 times smaller than in ALDI's AT (1e-3 x 2,000 x 0.01 against 0.06 x 60,000 x 0.01) | liveness diagnostic reported with the result; 0.1 is in the pilot; if inert, the note calls the arm "hard-label mean teacher with weak and strong labeled views" |
| Divergence from the adversarial term | AT issue #9: NaN at weight 0.1 and 0.05 after 21k to 25k iterations (notes) | float32 losses, clipping kept, disqualification rule in C4, failure rule F3.7 |
| Cost overrun | 1.15 s/update is an estimate | measured in the pilot; fallback grid fixed in advance |
| The control arms are near-duplicates | B3 | stated; replay difference reported; claim worded as replication of the adaptation side |
| Cross-method comparison confounded | AT supervises each labeled image twice per update | within-method shares are unaffected (the replay arm shares it); cross-method differences are labelled descriptive |
| Run identity mixed with ALDI++ | no method field in the run identity | distinct stage strings, separate output root, tests |
| Provenance drift | new file in a hashed package changes recorded hashes | new package; test pins the frozen hashes; three packages recorded per run; no code edits while a queue runs |
| Fourth opening of held-out labels | one-shot rule | one plan, user approval, DECISIONS entry, same bootstrap (seed 20261030, 1,000) and unchanged evaluation files so replicates pair |
| Gradient clip more often active | ALDI++ logs show norms 7.8 to 9.2 against the clip of 10 | both norms logged; fraction of clipped updates reported |
| License | AT code CC BY-NC 4.0; ALDI none (notes) | re-implementation from the paper and from reading; no code copied; both cited |

What the result can show: whether the control-arm finding survives when the unlabeled-stream mechanism changes from soft distillation with MIC masking to hard pseudo-labels with adversarial image-level alignment, on the same detector, data, source model and schedule.
What it cannot show:
- Generality. Two methods of one family are two points. Both share EMA 0.9996, the 0.8 threshold, the source checkpoint, 2,000 updates and LR 1e-3; a common cause in the protocol (a teacher that keeps 45% of the source model, schedules 25 to 50 times shorter than published) cannot be separated from a property of mean-teacher methods.
- Anything about other detectors, other datasets, published-length schedules, or methods without a mean teacher.
- An independent second control: the two replay arms are nearly the same experiment.
- I found no published use of AT with labeled target images (notes: three searches, absence UNVERIFIED), so the semi-supervised AT here is this project's extension and has no reference number to check against.

====================================================================
H. EXECUTIVE SUMMARY
====================================================================
1. Effort: about 1,300 lines of new code (package scripts/bdd_at/ about 600, three drivers about 390, analysis about 330) plus about 550 lines of tests; no existing file changes.
2. GPU: pilot 2.9 h; minimal grid (36 runs) about 19 h; recommended grid (43 runs, adds N=0) about 24 h; full mirror (76 runs) about 55 h; fallback (N=100 only, 18 runs) about 9 h. All from an estimated 1.15 s/update, to be measured first.
3. Replay arm: AT minus the unlabeled stream = weak + strong supervised views with EMA, no pseudo-labels, no discriminator. It differs from ALDI++'s replay arm only by the added weak view, so it must be re-run but is not an independent control.
4. Main technical risk: the adversarial term is either inert or unstable in a 2,000-update, LR 1e-3 regime; the pilot measures which, and the result note must say it.
5. Main scientific risk: AT is reported below source-only on BDD100K night on exactly the reliable classes; the pre-registered wording covers a negative contribution, and N=0 runs show whether AT adapts at all here.
6. Payoff: a rule-bound statement that the control-arm finding holds (or does not) for two mean-teacher methods with different adaptation mechanisms; never "methods in general".

Key files for the implementer (absolute)
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/train.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/distill.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/augment.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/local_revision_runs.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/analyze_rq5.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/rq5_pilot_lock.py
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/.agent/plans/active/2026-11-27-second-daod-method.md
- /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/phase1_initial/docs/adaptive_teacher_execution.md
- /home/orlab/venvs/cv-final/lib/python3.12/site-packages/torchvision/models/detection/generalized_rcnn.py (and rpn.py, roi_heads.py, backbone_utils.py beside it)

Open items marked UNVERIFIED above: seconds per update and peak memory of both AT arms; size of last.pt; which GPU the phase-1 AT timing was measured on; how 2PCNet configured AT; absence of prior semi-supervised AT work; every web claim tagged "(notes)".
