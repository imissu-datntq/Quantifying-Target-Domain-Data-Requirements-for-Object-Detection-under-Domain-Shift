ALDI RE-IMPLEMENTATION OF AT AND MIC: RESEARCH NOTES (fetched 2026-11-27)

Citation prefixes
- PAPER = https://arxiv.org/html/2403.12029v4 (same text as https://arxiv.org/pdf/2403.12029v4, whose header reads "Published in Transactions on Machine Learning Research (03/2025)")
- MAIN = https://github.com/justinkay/aldi/blob/774aaa299700e28c4a32a2cefec6a815c46053e0/ (branch main, last commit 2025-06-18, tag v0.2.0 is 2cf0a8d)
- EXTRAS = https://github.com/justinkay/aldi/blob/7764ba2b13408b4650e5156dcabd5b2b5123a38d/ (branch extras, last commit 2024-08-28 "Fixed UMT and MIC hyperparams")
- Local read-only copies of everything fetched (session scratchpad, may be cleaned): /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/ (subfolders aldi_web/main, aldi_web/extras, aldi_paper, aldi_pdf, orig/at, orig/mic, related)

KEY FACT FIRST: the main branch has NO AT/MIC/PT/UMT/SADA configs or code. They live only on the `extras` branch (MAIN:README.md#L177-L181; the README table listing AT/MIC/PT/SADA is commented out at MAIN:README.md#L30-L38; the author confirms this in https://github.com/justinkay/aldi/issues/62). On extras the files are configs/{cityscapes/cityscapes_priorart, sim10k/sim10k_prior_art, cfc/cfc_priorart}/ and aldi/{align.py, sada.py, model.py, gaussian_rcnn/}.

---------------------------------------------------------------
1. COMPONENT TABLE (PAPER Table 10, Appendix B; it was Table 6 in arXiv v2)
---------------------------------------------------------------
Caption legend: Burn-in: Fixed = fixed duration, Ours = Sec. 4 (strong aug + EMA burn-in, early-stopped). Augs: F flip, M multi-scale, CP crop & pad, J color jitter, B gaussian blur, C cutout, MIC. "1/2" = aug used on half the images in the batch. B_tgt/B = target share of the minibatch. Postprocess: Sharpen (sigmoid/softmax), Sum (sum class preds for pseudo-objectness), Thresh, NMS. L_distill: Hard / Soft. L_align: Img, Inst (adversarial), Img2Img. Dagger = used in the ALDI implementation but not in the original. "E" in the source-only row is not defined in the caption (presumably EMA): UNVERIFIED.

Method | Burn-in | T_src | T_tgt | B_tgt/B | Postprocess | L_distill | L_align
Source-only | - | F, M†, C†, B†, E† | - | 0.0 | - | - | -
SADA | - | F, M† | F, M† | 0.5 | - | - | Img, Inst
PT | Fixed | F, M† | F, M†, J, C, B | 0.3 | Sharpen, Sum | Soft | -
UMT | - | F†, M† | F†, M†, CP, J, B | 0.5 | Thresh, NMS | Hard | Img2Img
MIC | - | F, M† | F, M†, J, B, MIC | 0.5 | Thresh, NMS | Hard | Img, Inst
AT | Fixed | F, M†, J(1/2), C(1/2), B(1/2) | F, M†, J, C, B | 0.3 | Thresh, NMS | Hard | Img
ALDI++ | Ours | F, M, J, C, B | F, M, J, B, MIC | 0.5 | Sharpen | Soft | -
Oracle | - | - | F, M†, J†, C†, B† | 1.0 | - | - | -

The table has no EMA column. EMA is on for every method except SADA (PAPER App. A.7: "SADA, which also does not use EMA"). The paper text does not state LR, EMA alpha or the alignment loss weight; those exist only in the yaml files.
PAPER B.3.1 (AT), whole text: "Adaptive Teacher (AT) uses the default settings from the base configuration in Table 2 of the main paper, plus an image-level alignment network. For fair reproduction, we used the authors' alignment network implementation instead of our own for all AT experiments." ("Table 2" is a stale cross-reference; the base settings are in Sec. 6.3.)
PAPER B.3.2 (MIC), whole text: "We reimplemented the masked image consistency augmentation as a Detectron2 Transform in our framework for efficiency. We also implemented MIC's 'quality weight' loss re-weighting procedure, though in our experiments we found that it makes performance slightly worse (AP50 on Foggy Cityscapes of 62.8 vs. 63.1 without)."

---------------------------------------------------------------
2. EXACT CONFIGS
---------------------------------------------------------------
Shared base (identical on both branches), configs/Base-RCNN-FPN.yaml: MODEL.WEIGHTS "models/model_final_f10217.pkl" (COCO Mask R-CNN R50-FPN 3x), MASK_ON False; INPUT.MIN_SIZE_TRAIN (800,832,...,1024) "choice", MIN_SIZE_TEST 1024, MAX_SIZE 2048; SOLVER.BASE_LR 0.06, IMS_PER_BATCH 48, IMS_PER_GPU 2, BACKWARD_AT_END False, AMP.ENABLED True, WARMUP_ITERS 100, WARMUP_FACTOR 0.01; TEST.EVAL_PERIOD 100 (EXTRAS:configs/Base-RCNN-FPN.yaml#L1-L25). STEPS is always (MAX_ITER-1,), so LR is constant after warmup. PAPER C.3: "We fix the total effective batch size at 48 samples"; 8 V100.
Defaults (EXTRAS:aldi/config.py): EMA.ALPHA 0.9996 (L28); ALIGN.IMG_DA_LAYER "p2" (L40), IMG_DA_WEIGHT 0.01 (L41), IMG_DA_INPUT_DIM 256, IMG_DA_HIDDEN_DIMS [256], IMG_DA_IMPL "ours" {ours, at} (L44), INS_DA_WEIGHT 0.01 (L46), INS_DA_INPUT_DIM 1024, INS_DA_HIDDEN_DIMS [1024]; TEACHER.THRESHOLD 0.8 (L71), PSEUDO_LABEL_METHOD "thresholding" (L72); AUG.LABELED_/UNLABELED_INCLUDE_RANDOM_ERASING True, LABELED_/UNLABELED_MIC_AUG False, MIC_RATIO 0.5, MIC_BLOCK_SIZE 32 (L17-L23); "to reproduce MIC": SADA_ENABLED False, SADA_IMG_GRL_WEIGHT 0.01, SADA_INS_GRL_WEIGHT 0.1, SADA_COS_WEIGHT 0.1, LOSSES.QUALITY_LOSS_WEIGHT_ENABLED False (L95-L101).

2a. "MeanTeacher" base that AT/MIC/UMT inherit: EXTRAS:configs/cityscapes/MeanTeacher-Cityscapes.yaml#L1-L31
  header comment: "mimics the settings of using 'Mean Teacher' off the shelf with the Adaptive Teacher / Unbiased Teacher repo, with our upgrades ... batches are 1/3 weak source, 1/3 strong source, 1/3 target; bbox localization losses are disabled; random erasing is used as part of the strong augs; best standard burn-in checkpoint is used (baseline model trained w/o ema and strong augs)"
  _BASE_ "./Base-RCNN-FPN-Cityscapes_strongaug_ema.yaml"; MODEL.WEIGHTS "models/cityscapes_baseline_foggy_val_model_best_519.pth"; EMA.ENABLED True; DATASETS.UNLABELED ("cityscapes_foggy_train",); BATCH_CONTENTS ("labeled_weak","labeled_strong","unlabeled_strong"); BATCH_RATIOS (1,1,1); DOMAIN_ADAPT.TEACHER.ENABLED True; DISTILL.HARD_ROIH_CLS_ENABLED True, HARD_ROIH_REG_ENABLED False, HARD_OBJ_ENABLED True, HARD_RPN_REG_ENABLED False; SOLVER.STEPS (59999,), MAX_ITER 60000, BACKWARD_AT_END False.

2b. AT, the whole file EXTRAS:configs/cityscapes/cityscapes_priorart/AT-Cityscapes.yaml#L1-L6:
  _BASE_: "../MeanTeacher-Cityscapes.yaml"
  DOMAIN_ADAPT: ALIGN: IMG_DA_ENABLED: True ; IMG_DA_IMPL: 'at'
  OUTPUT_DIR: "output/cityscapes_at_vit/"
  Sim10k (sim10k_prior_art/AT-Sim10k.yaml) and CFC (cfc_priorart/AT-CFC.yaml) are the same two keys on MeanTeacher-Sim10k.yaml (WEIGHTS "models/sim10k_baseline_cityscapes_cars_val_model_best_687.pth", 60000 it) and MeanTeacher-CFC.yaml (WEIGHTS "models/cfc_channel_test_model_best.pth # TODO", 60000 it). ImageNet variants: AT-Cityscapes-ImageNet.yaml MAX_ITER 50000; AT-Sim10k-ImageNet.yaml adds IMG_DA_WEIGHT 0.005. VGG variant sets IMG_DA_LAYER 'vgg4'.
  Author on burn-in (https://github.com/justinkay/aldi/issues/13): "AT does not use an EMA burn-in, so if you are trying to reproduce AT exactly you should burn in without EMA."

2c. MIC, the whole file EXTRAS:configs/cityscapes/cityscapes_priorart/MIC-Cityscapes.yaml#L1-L19:
  _BASE_: "../MeanTeacher-Cityscapes.yaml"
  MODEL: META_ARCHITECTURE: "ExtraRCNN" ; WEIGHTS: "models/model_final_f10217.pkl"   (COCO init, no burn-in)
  DATASETS: BATCH_CONTENTS: ("labeled_weak", "unlabeled_strong") ; BATCH_RATIOS: (1,1)
  AUG: LABELED_INCLUDE_RANDOM_ERASING: False ; UNLABELED_INCLUDE_RANDOM_ERASING: False ; UNLABELED_MIC_AUG: True
  DOMAIN_ADAPT: LOSSES: QUALITY_LOSS_WEIGHT_ENABLED: True ; ALIGN: SADA_ENABLED: True
  EMA: ALPHA: 0.9
  Sim10k/CFC are "MIC-*_NoBurnIn.yaml" with the same keys plus SOLVER.STEPS (49999,), MAX_ITER 50000, CHECKPOINT_PERIOD 1000. ImageNet variants use BASE_LR 0.01 ("diverges with 0.06"; CFC 0.005). EMA.ALPHA 0.9 was added by the last extras commit (https://github.com/justinkay/aldi/commit/7764ba2b13408b4650e5156dcabd5b2b5123a38d).

2d. ALDI++ reference: EXTRAS:configs/cityscapes/ALDI-Best-Cityscapes.yaml#L1-L31 = MAIN version except SOLVER (extras (44999,)/45000; main (14999,)/15000, MAIN:configs/cityscapes/ALDI-Best-Cityscapes.yaml#L27-L30).

2e. Resolved differences (Cityscapes, R50-FPN, COCO init). Everything not listed is identical (LR 0.06, batch 48, input sizes, AMP, THRESHOLD 0.8).
Key | ALDI++ | AT | MIC
MODEL.META_ARCHITECTURE | GeneralizedRCNN | GeneralizedRCNN | ExtraRCNN
MODEL.WEIGHTS (burn-in) | cityscapes_baseline_strongaug_ema_foggy_val_model_best_591.pth (strong aug + EMA burn-in, 59.1 AP50) | cityscapes_baseline_foggy_val_model_best_519.pth (weak aug, no EMA, 51.9 AP50) | model_final_f10217.pkl (no burn-in)
EMA.ALPHA | 0.9996 | 0.9996 | 0.9
DATASETS.BATCH_CONTENTS | (labeled_strong, unlabeled_strong) | (labeled_weak, labeled_strong, unlabeled_strong) | (labeled_weak, unlabeled_strong)
DATASETS.BATCH_RATIOS (images of 48) | (1,1) = 24 S-strong + 24 T | (1,1,1) = 16 S-weak + 16 S-strong + 16 T | (1,1) = 24 S-weak + 24 T
DISTILL.HARD_ROIH_CLS_ENABLED / HARD_OBJ_ENABLED | False / False | True / True | True / True
DISTILL.HARD_ROIH_REG_ENABLED / HARD_RPN_REG_ENABLED | False / False | False / False | False / False
DISTILL.ROIH_CLS / OBJ / ROIH_REG / RPN_REG _ENABLED (soft) | all True | all False | all False
ALIGN.IMG_DA_ENABLED, IMG_DA_IMPL | False | True, 'at' (layer p2, weight 0.01) | False
ALIGN.INS_DA_ENABLED | False | False | False
ALIGN.SADA_ENABLED | False | False | True (GRL img 0.01, ins 0.1, cos 0.1)
LOSSES.QUALITY_LOSS_WEIGHT_ENABLED | False | False | True (inert in code, see 8b)
AUG.LABELED_INCLUDE_RANDOM_ERASING | True | True | False (moot: no labeled_strong stream)
AUG.UNLABELED_INCLUDE_RANDOM_ERASING | False | True | False
AUG.UNLABELED_MIC_AUG | True (ratio 0.5, block 32) | False | True (ratio 0.5, block 32)
SOLVER.MAX_ITER | 45000 extras / 15000 main | 60000 | 60000 (50000 Sim10k, CFC)

No loss-weight keys exist for supervised vs distillation losses (author, https://github.com/justinkay/aldi/issues/38: for distillation "you would need to implement this yourself"). The effective weighting is by sub-batch share: every loss is divided by num_grad_accum_steps = (len(labeled_weak)+len(labeled_strong)+len(unlabeled_weak)) // IMS_PER_GPU (EXTRAS:aldi/trainer.py#L87-L88, L106). ALDI++ therefore weighs sup:distill 1:1; AT weighs sup_weak:sup_strong:distill 1:1:1.
Dead keys: DOMAIN_ADAPT.TEACHER.ENABLED and AUG.WEAK_INCLUDES_MULTISCALE are read nowhere on either branch (grep of aldi/ and tools/).

2f. How the hard-pseudo-label step works for AT/MIC: teacher.inference on the weak target view in eval mode, keep `scores > threshold` (strict), write the boxes as gt on the weak and strong dicts (EXTRAS:aldi/pseudolabeler.py#L16-L31, L62-L76); student forward on the strong view; loss_cls and loss_rpn_cls are kept, loss_rpn_loc and loss_box_reg are multiplied by 0 (EXTRAS:aldi/distill.py#L140-L156). EMA update happens every step in before_step; at iter 0 the teacher is a copy of the student (EXTRAS:aldi/trainer.py#L282-L286, EXTRAS:aldi/ema.py#L43-L48). The teacher (EMA) is the evaluated and saved model.
Augmentations (aug.py identical on both branches, EXTRAS:aldi/aug.py#L39-L60, L154-L176): weak = Detectron2 multi-scale resize + flip; strong = weak + [contrast, brightness, saturation each 0.6-1.4] p=0.8 + grayscale p=0.2 + gaussian blur sigma 0.1-2.0 p=0.5 (hue removed) + optional 3 random erasings p=0.7/0.5/0.3 + optional MIC mask (keep prob 0.5 per 32px block, masked pixels = 0, p=1.0). Weak and strong views share geometry (SaveImgAug hook).

2g. Original settings for comparison:
  AT original (https://github.com/facebookresearch/adaptive_teacher, archived; configs/faster_rcnn_VGG_cross_city.yaml, adapteacher/config.py, adapteacher/engine/trainer.py L500-L650): VGG16, IMG_PER_BATCH_LABEL 16 + UNLABEL 16, BASE_LR 0.04, MAX_ITER 100000, BURN_UP_STEP 20000, BBOX_THRESHOLD 0.8, EMA_KEEP_RATE 0.9996, UNSUP_LOSS_WEIGHT 1.0, SUP_LOSS_WEIGHT 1.0, DIS_TYPE "vgg4", DIS_LOSS_WEIGHT 0.1 (default, not overridden); pseudo box-regression losses x0; supervised on strong+weak source; domain branch on weak source vs weak target; GRL coefficient -1; source_label 0, target_label 1. So ALDI's AT keeps threshold, EMA rate and the discriminator, but uses weight 0.01 on FPN p2 instead of 0.1 on vgg4, a 60k schedule and a separately trained burn-in checkpoint. The AT README itself reports VGG16 CS->FCS 48.7 "Ours w/o discriminator" vs 50.9 with it.
  MIC original (https://github.com/lhoyer/MIC/blob/master/det/configs/da_faster_rcnn/e2e_da_faster_rcnn_R_50_FPN_masking_cs.yaml and det/maskrcnn_benchmark/engine/trainer.py do_mask_da_train): R-50-FPN ImageNet init, IMS_PER_BATCH 2, BASE_LR 0.0025, MAX_ITER 60000, STEPS (30000, 40000), 800px, DA_IMG_GRL_WEIGHT 0.025, DA_INS_GRL_WEIGHT 0.1, COS_WEIGHT 0.1, PSEUDO_LABEL_THRESHOLD 0.8, PSEUDO_LABEL_LAMBDA 1.0, PSEUDO_LABEL_WEIGHT 'prob', MASKING_BLOCK_SIZE 32, MASKING_RATIO 0.5, TEACHER_ALPHA 0.9, MASKING_AUGMENTATION True; masked-image box-regression losses x0. ALDI's MIC keeps threshold, mask ratio/block and alpha 0.9, but uses SADA img GRL 0.01 (not 0.025), LR 0.06 and batch 48.

---------------------------------------------------------------
3. HOW ALDI IMPLEMENTS ALIGNMENT
---------------------------------------------------------------
3a. ALDI's own image-level alignment (PAPER B.6; MAIN:aldi/align.py#L71-L119; identical class on extras): ONE pyramid level, FPN "p2" (IMG_DA_LAYER), 256 channels. ConvDiscriminator = Conv2d(256,256,3x3, no padding) -> ReLU -> AdaptiveAvgPool2d(1) -> Flatten -> Linear(256,1): one logit per image. GRL = identity forward, gradient x(-1.0) (MAIN:aldi/helpers.py, `grad_reverse`; EXTRAS:aldi/helpers.py#L51-L63). Loss = binary_cross_entropy_with_logits against a constant domain label (code: source/labeled = 1, target = 0; paper Eq. 5 states the opposite convention, immaterial), times IMG_DA_WEIGHT = 0.01, output key "loss_da_img".
3b. AT implementation, the one the AT config uses (IMG_DA_IMPL 'at'; EXTRAS:aldi/align.py#L37-L41, L148-L168, comment "Discriminator copied from AT codebase"): ATDiscriminator on p2 = Conv3x3(256->256,pad 1) -> LeakyReLU(0.2) -> Conv3x3(256->128) -> LeakyReLU -> Conv3x3(128->128) -> LeakyReLU -> Conv3x3(128->1): a per-location logit map at stride 4. BCE-with-logits averaged over all positions, same GRL (-1), same weight 0.01.
3c. Instance-level (ALDI's own; not used by AT or MIC configs): input = output of roi_heads.box_head (1024-d, forward hook; "the penultimate layer of the ROI heads classification head"), FCDiscriminator = Flatten -> Linear(1024,1024) -> ReLU -> Linear(1024,1); GRL -1; BCE; INS_DA_WEIGHT 0.01; key "loss_da_ins" (MAIN:aldi/align.py#L85-L90, L121-L136).
3d. Which images get the alignment loss (EXTRAS:aldi/trainer.py#L135-L145): every labeled forward (weak source and strong source) is run with do_align=True and domain label "source"; then an extra student forward on the WEAK target view with labeled=False, do_align=True, from which only keys containing "_da_" are kept (the detection losses of that forward are zeroed). The strong target view (distillation step) gets no alignment loss. The alignment heads are freshly initialised in phase 2 because burn-in does not use them (author, https://github.com/justinkay/aldi/issues/66).
3e. SADA port, the one the MIC config uses (EXTRAS:aldi/sada.py): image-level on ALL five FPN levels p2-p6, one head per level (Conv1x1 256->512, ReLU, Conv1x1 512->1; L257-L297), GRL weight -SADA_IMG_GRL_WEIGHT; per-level maps upsampled to p2 size, BCE averaged (L186-L202). Instance-level: per-level FC heads 1024->1024->1024->1 with dropout 0.5 (L299-L359), GRL weight -SADA_INS_GRL_WEIGHT, BCE (L213-L215). Consistency: L1 between ROI-pooled image-level probabilities and instance probabilities (L217-L222). Keys "loss_da_image", "loss_da_instance", "loss_da_consistency".
3f. Paper's conclusion on alignment (PAPER Table 1c, Sec. 6.3, CS->FCS, fair source-only 59.1): L_align alone 61.7; L_distill alone 63.7; both 63.9. "When used in combination with self-training techniques, the additional benefit of feature alignment drops to <= 0.2 AP50" and "feature alignment approaches introduce training instability". ALDI++ disables all alignment. PAPER Table 8 (weak source-only 51.9): SADA 54.2, Image-level (ours) 55.8, Instance-level 54.3, Image+Instance 54.9.

---------------------------------------------------------------
4. RESULTS (AP50; target-test model selection for every entry)
---------------------------------------------------------------
PAPER Table 13, R50-FPN, COCO pre-training (the main protocol; Fig. 5 is the bar-chart version):
Method | CS->FCS | Sim10k->CS | CFC Kenai->Channel
Source-only (fair: strong aug + EMA) | 59.1 | 76.8 | 66.7
UMT | 61.4 | 58.7 | 61.2
SADA | 54.2 | 71.8 | 58.9
PT | 59.2 | 70.6 | 69.0
MIC | 61.7 | 73.1 | 75.5
AT | 63.3 | 72.0 | 69.1
ALDI++ | 66.8 | 77.8 | 76.1
Oracle | 67.2 | 86.1 | 73.8
Deltas vs fair source-only: AT +4.2 / -4.8 / +2.4; MIC +2.6 / -3.7 / +8.8; ALDI++ +7.7 / +1.0 / +9.4.

PAPER Table 12, R50-FPN, ImageNet pre-training (previously published numbers in parentheses):
Source-only (23.5) 51.9 | (35.5) 61.4 | 67.3
UMT (41.7) 56.7 | (43.1) 41.8 | 64.9
SADA (44.0) 42.9 | 55.7 | 61.6
PT (47.1) 51.5 | (55.1) 64.3 | 67.0
MIC (47.6) 54.0 | 64.3 | 71.9
AT (50.9) 61.0 | 56.7 | 69.2
ALDI++ 63.9 | 69.1 | 72.6
Oracle (42.7) 62.4 | (66.4) 83.3 | 77.1

PAPER Table 14, VitDet-B, CS->FCS: source-only 68.1; UMT 63.9; SADA 54.4; PT 65.8; MIC 70.6; AT 66.6 (below source-only); ALDI++ 71.0; oracle 74.5.
Source-only upgrade (PAPER Fig. 4 caption, Sec. 6.1): strong aug + EMA raise source-only by +7.2 AP50 on FCS (51.9 -> 59.1; the two burn-in checkpoint names end _519 and _591) and the oracle by +2.6.
PAPER Table 9 (teacher update, CS->FCS): source-only 51.9; no update 52.9; student-is-teacher 53.8; EMA mean teacher 63.5.
PAPER Fig. 7c / Sec. 6.3: equal source:target ratio is best; "without any source imagery, AP50_FCS drops from 64.5 to 59.3".

What the paper concludes (verbatim):
- Intro P1: "when source-only and oracle models are fairly constructed—i.e. use the same architecture and training settings as DAOD methods—no existing methods outperform oracles and many methods do not even outperform source-only models".
- Sec. 6.1: "any technique that does not need target-domain data to run should also be used by source-only and oracle models" ... "performance gains stemming from better generalization have until now been misattributed to DAOD. With properly constructed source-only and oracle models, the gains from DAOD are much more modest".
- Sec. 6.2: "ALDI++, MIC and AT are consistently the top-performing methods across all datasets"; "There are several instances where modernized DAOD methods are actually worse than a fair source-only model. Notably, a source-only model outperforms upgraded versions all previously-published work on Sim10k -> CS"; ALDI++ is "the only method to outperform a source-only model on Sim10k -> CS".
- Intro P2: tweaking hyperparameters "can lead to a larger change in performance than the proposed methods themselves".
- Sec. 7: "Most highly-performant prior works in DAOD are some combination of DANN and Mean Teacher plus custom training techniques."
- App. A.6 / Fig. 9 (AT vs MIC): published gap 3.3 AP50 (50.9 vs 47.6) used different test labels; on common ground "there is less difference between these two methods than previously reported".
- Sec. 7: all experiments use a target-domain validation set for model selection, so results "can really only be seen as an upper bound". Author repeats this in issue 62: "model selection is performed with the test set for all experiments."

Internal inconsistencies in the paper (report numbers from Table 13, not from the prose):
- Abstract and Fig. 5 say "+5.7 AP50 on Sim10k -> CS" over the next best; Table 13 gives 77.8 vs 73.1 (MIC) = +4.7 (v2 had ALDI++ 78.2).
- Sec. 6.2 says ALDI++ is "0.4 and 0.9 AP50 away" from the oracle on CS->FCS and CFC; Table 13 CFC oracle is 73.8, BELOW ALDI++ 76.1 and MIC 75.5 (the ImageNet CFC oracle is 77.1). Unchanged across v2-v4.
- The intro still says "+2.0 AP50 on CFC" while the abstract says +0.6.
- Sec. 2 cites AT once as "(Xue et al., 2023)"; elsewhere correctly Li et al., 2022b.

---------------------------------------------------------------
5. LICENSE: CURRENT STATE (2026-11-27): STILL NONE
---------------------------------------------------------------
- GitHub repo metadata: "license": null; GET /repos/justinkay/aldi/license -> 404; commits?path=LICENSE -> empty list (no LICENSE file was ever committed on the default branch).
- raw.githubusercontent.com/justinkay/aldi/main/{LICENSE, LICENSE.md, LICENSE.txt, COPYING} -> 404; extras/LICENSE -> 404. The full tree listings of main (774aaa2) and extras (7764ba2) contain no license file.
- MAIN:pyproject.toml has no license field; README has no license section; issue search for "license" returns 0 issues.
- Only third-party per-file notices: tools/train_net.py "Copyright (c) Facebook, Inc." (copied from Detectron2); extras aldi/gaussian_rcnn/*.py carry Hikvision Apache-2.0 headers (PT port).
- Repo activity: main last pushed 2025-06-18; 88 stars; description "(TMLR Featured 2025)". Branches: main, extras, umt, cmt, anon, revision, revert-59-revision, annotation-aware-erasing. Tags v0.0.1 - v0.2.0.
- Upstream licenses relevant to a second method: Adaptive Teacher original = CC BY-NC 4.0 (https://github.com/facebookresearch/adaptive_teacher/blob/main/LICENSE; ALDI's ATDiscriminator is, by its own comment, copied from that codebase). MIC detection code = MIT (https://github.com/lhoyer/MIC/blob/master/det/LICENSE; no LICENSE at that repo's root).
- Consistent with local notes: scripts/bdd_adapt/__init__.py:4 and .agent/DECISIONS.md:168 ("The repo has no license file, so its code is not copied"). Nothing changed.

---------------------------------------------------------------
6. LABELED-TARGET REGIME AND "NO UNLABELED TARGET" CONTROL
---------------------------------------------------------------
6a. In the ALDI paper:
- Labeled-target (semi-supervised / few-shot) regime: NOTHING. The only labeled-target model is the full-pool "oracle". Full-text grep for semi-supervis / few-shot / labeled target finds only the UDA definition, reference titles and the SSDA-YOLO baseline name.
- "No unlabeled target" control in the UNSUPERVISED regime: yes, this is the paper's thesis P1. (i) The "fair source-only" model = same strong augmentations + EMA, B_tgt/B = 0.0 (Table 10 first row; Sec. 6.1). (ii) App. A.7 / Fig. 10 "Method-specific source-only models": "for each method we train a bespoke source-only model using the exact same training settings as the DAOD method ... The main difference is the set of image augmentations used, except for SADA, which also does not use EMA ... there is only a small variation in the strength of the source-only models" (ImageNet pre-training; figure has no printed numbers). This is the direct precedent for "each DAOD method gets its own control arm". (iii) Fig. 7c ablates B_tgt/B over 0.00-1.00; only 64.5 (at 0.5) and 59.3 (at 1.0) are stated in text.
- So our replay arm is the labeled-target analogue of ALDI's bespoke source-only model. ALDI never adds labeled target images to that control and never varies a label budget.

6b. Related work found (7 web searches; absence of a hit is NOT proof of absence):
- Zhang, Xu, Agrawal, "Simple Supervision Is Hard to Beat: A Bitter Lesson from Sparse Target Labels in Domain-Adaptive Object Detection", arXiv:2606.30795 (29 Jun 2026), https://arxiv.org/abs/2606.30795. CLOSEST. Source-FREE DAOD, DINO and DETA (R50), CS->FCS(0.02) and CS->BDD100K daytime, random target-label budgets 1%, 5%, 10%; four mean-teacher SFDA methods (PETS, LPU, LPLD, DDT). Their anchor RTSM = supervised loss on the labeled target subset + the unchanged unlabeled self-training branch; RTSM improves pure SFDA by 1.7-18.3 AP50 and ten label-guided plugins do not consistently beat it. Reference baselines are source-only, full-target oracle and pure SFDA. I found NO arm that uses the labels WITHOUT the unlabeled branch (grep of the HTML full text for fine-tun / supervised-only / labeled-only: none). They measure what labels add to self-training, not what the unlabeled stream adds over labels. Not Faster R-CNN, not source-available, no source replay. It should be cited; it weakens "nobody studied sparse target labels + mean teacher" but not the control-arm decomposition.
- Wang, Suganuma, Okatani, "Rethinking Unsupervised Domain Adaptation for Semantic Segmentation", arXiv:2207.00067: GTA5/SYNTHIA->Cityscapes segmentation; "simple finetuning ... outperforms many UDA methods if only several dozens of labeled images are available". Same message, different task, no mean-teacher control arm.
- Hao, Forest, Fink, ECCV 2024, arXiv:2407.07586: source-free DAOD; adapting only BN statistics is a strong baseline, and a plain mean teacher with weak-strong augmentation beats most complex SFOD methods.
- Wang et al., "Few-shot Adaptive Faster R-CNN", CVPR 2019, arXiv:1903.09372: few labeled target images for Faster R-CNN adaptation (abstract read only; its baselines UNVERIFIED).
- Saito et al., ICCV 2019, arXiv:1904.06487 (classification SSDA): the standard "S+T" baseline = labeled source + labeled target, no unlabeled target. Known to me and confirmed only through a search summary (PDF not read): treat as SECOND-HAND. It means the idea of a no-unlabeled-target baseline is standard in SSDA classification; ours differs by holding the mean-teacher recipe (EMA, strong aug, batch composition) fixed.
- Not found: any mean-teacher DAOD paper (source-available, Faster R-CNN) in the few-labeled-target regime that runs "same recipe minus the unlabeled target stream" across label budgets. Novelty of the replay-arm control in that specific form is therefore PLAUSIBLE but UNVERIFIED (limited search, no citation-graph crawl of ALDI's citing papers).

---------------------------------------------------------------
7. BIBLIOGRAPHY FOR ALDI (venue verified: TMLR, NOT CVPR)
---------------------------------------------------------------
Official BibTeX (https://jmlr.org/tmlr/papers/bib/ssXSrZ94sR.bib; identical block at MAIN:README.md#L193-L204):
@article{
kay2025align,
title={Align and Distill: Unifying and Improving Domain Adaptive Object Detection},
author={Justin Kay and Timm Haucke and Suzanne Stathatos and Siqi Deng and Erik Young and Pietro Perona and Sara Beery and Grant Van Horn},
journal={Transactions on Machine Learning Research},
issn={2835-8856},
year={2025},
url={https://openreview.net/forum?id=ssXSrZ94sR},
note={Featured Certification}
}
- Month: March 2025 (TMLR listing https://jmlr.org/tmlr/papers/ shows "March 2025", badges "Featured" and "J2C"; PDF header "(03/2025)"). TMLR has no volume or page numbers.
- arXiv:2403.12029 [cs.CV], DOI 10.48550/arXiv.2403.12029; v1 18 Mar 2024, v2 25 Aug 2024, v3 17 Mar 2025, v4 23 Jun 2025; comment "TMLR camera ready (Featured Certification). 33 pages, 15 figures" (https://arxiv.org/abs/2403.12029).
- Also listed as a poster in the NeurIPS 2026 Journal-to-Conference Track (https://neurips.cc/virtual/2026/poster/156740, 12 Dec 2026). That is a presentation of the TMLR paper, not a separate publication. No CVPR publication exists in any source checked.
- IEEE style: J. Kay, T. Haucke, S. Stathatos, S. Deng, E. Young, P. Perona, S. Beery, and G. Van Horn, "Align and Distill: Unifying and improving domain adaptive object detection," Trans. Mach. Learn. Res., Mar. 2025. [Online]. Available: https://openreview.net/forum?id=ssXSrZ94sR
- Code: https://github.com/justinkay/aldi ; project page https://aldi-daod.github.io/ ; dataset https://github.com/visipedia/caltech-fish-counting.
- OpenReview page itself could not be read (challenge wall, HTTP 403): exact acceptance day UNVERIFIED.
LOCAL FILES THAT STATE THE WRONG VENUE "CVPR 2024" (read-only, not changed): README.md:79; .agent/DECISIONS.md:161 and :294; docs/results_rq5_vi.md:3 and :21; scripts/bdd_adapt/__init__.py:3 (hashed directory, must not be edited); .agent/plans/archive/2026-11-03-rq5-adaptation.md:36. .agent/HANDOFF.md:21 already lists the venue as an open, unverified item: this closes it. docs/overleaf/references.bib:27 has `@misc{kay2024aldi ... year = {2024}` (arXiv only) and can become the @article above. AT and MIC entries already exist at docs/overleaf/references.bib:36 and :10.

---------------------------------------------------------------
8. CODE-READING FINDINGS THAT AFFECT A PORT (my reading of extras@7764ba2; ALDI code was not executed)
---------------------------------------------------------------
8a. AT in ALDI is literally "MeanTeacher base config + one discriminator": two yaml keys. Relative to our ALDI++ port it needs (i) a weak AND a strong labeled stream, (ii) hard pseudo-labels with cls + objectness losses only, (iii) erasing instead of MIC on the target student view, (iv) a 4-conv per-location discriminator on p2 with GRL -1 and weight 0.01, fed by labeled forwards plus one extra weak-target forward, (v) a burn-in checkpoint trained WITHOUT strong aug and EMA.
8b. MIC's "quality weight" is inert at extras HEAD. ExtraRCNN.forward applies it only when `not labeled` (EXTRAS:aldi/model.py#L86-L93), but AlignMixin.forward consumes the `labeled` kwarg and calls super().forward(*args, **kwargs) without it (EXTRAS:aldi/align.py#L75-L76), and the distiller calls self.student(student_batched_inputs) with no kwarg (EXTRAS:aldi/distill.py#L127), so ExtraRCNN always sees labeled=True. The block also uses `cat` and `cross_entropy`, which model.py never imports. A toy replica of the class chain (MRO ALDI -> AlignMixin -> DistillMixin -> ExtraRCNN) confirmed labeled arrives as True. Which variant produced Table 13's MIC 61.7 is UNVERIFIED (the paper quotes 62.8 with and 63.1 without quality weight).
8c. SADA image-level domain labels in the ALDI port look domain-independent. EXTRAS:aldi/align.py#L84 builds img_targets as a LONG tensor of length len(img_features) (= 5 FPN levels, not batch size) filled with the domain label; EXTRAS:aldi/sada.py#L163, L192-L193 uses it as an index (`label[masks, :] = 1`). With integer indexing and 2 images per forward, a source batch gets labels [0,1] and a target batch [1,0] (reproduced with a numpy toy of those two lines). Config output names on extras contain "sadabug" / "withbug" (configs/cityscapes/cityscapes_pretraining/MIC-Cityscapes_ImageNet.yaml L8, SADA_cityscapes_ImageNet.yaml L6). The instance head also returns after the first level, marked by the author "JK: this return is here in sa-da-faster and MIC, but it seems like a bug?" (EXTRAS:aldi/sada.py#L358-L361). Consequence: MIC-in-ALDI is effectively "mean teacher (alpha 0.9, no burn-in, weak source) + MIC masking + hard pseudo-labels", with a questionable alignment term. Following "ALDI's recipe" for MIC would mean either copying these defects or deviating from the reference.
8d. Forward passes per step, from EXTRAS:aldi/trainer.py#L135-L149: ALDI++ = student on strong source + student on strong target + teacher inference (pseudo-labels) + teacher train-mode pass with the student's proposals. AT = student on weak source + student on strong source + student on weak target (alignment only) + student on strong target + one teacher inference. MIC = student on weak source + student on weak target (alignment only) + student on strong target + one teacher inference.
8e. INFERENCE (mine, not stated by ALDI): the "own replay arm" for a method = its recipe with everything that needs unlabeled target images removed, i.e. pseudo-label step AND alignment loss both go. For AT what remains is weak + strong labeled streams with erasing and EMA 0.9996; for MIC what remains is a weak-only labeled stream with EMA 0.9 (MIC masking is applied only to the unlabeled stream in ALDI's config), i.e. almost no method-specific recipe left in the control. This matches ALDI's A.7 remark that bespoke source-only models differ mainly in augmentations.

---------------------------------------------------------------
9. UNVERIFIED / NOT DONE
---------------------------------------------------------------
- Bar values of Fig. 5, 6, 7 and 10 (plots without printed numbers; not rendered in the arXiv HTML); only the tables and prose numbers above are verified.
- OpenReview forum content and reviews (blocked).
- Whether any paper citing ALDI runs a labeled-target control arm for AT/MIC (no citation crawl).
- The AT paper's own description of its discriminator (only the code was read).
- GitHub API rate limit was hit after the ALDI and AT lookups; MIC's license was read from the raw det/LICENSE file instead of repo metadata.
- No ALDI code was executed; all behaviour claims in section 8 come from reading source plus two CPU-only toy replicas of the relevant lines.
