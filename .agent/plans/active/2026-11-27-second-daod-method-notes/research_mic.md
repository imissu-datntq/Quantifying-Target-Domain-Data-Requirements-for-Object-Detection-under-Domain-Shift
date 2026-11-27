MIC (object-detection variant) — research notes. Read-only; nothing in the repository was touched, no script run, no GPU used.

URL prefixes used below:
- P = MIC paper, arXiv v2 https://arxiv.org/abs/2212.01322 (PDF https://arxiv.org/pdf/2212.01322v2)
- D = https://github.com/lhoyer/MIC/blob/master/det
- A = ALDI paper, arXiv v4 https://arxiv.org/abs/2403.12029
- AM / AX = https://github.com/justinkay/aldi/blob/main and .../blob/extras
- Line numbers (Lnn) are from the raw files as fetched on 2026-11-27.

HEADLINE FINDINGS
- MIC-detection = SADA (adversarial feature alignment, unchanged) + an EMA teacher + one extra student pass on a patch-masked target image trained on hard teacher pseudo-labels, classification/objectness losses only.
- Both parts need target images. A "MIC without the unlabeled stream" keeps only supervised weak-augmentation training (plus an EMA copy that has no effect on the loss).
- The local ALDI++ already uses MIC's signature ingredient: the same block masking (ratio 0.5, 32 px) on the unlabeled student view. A MIC second arm therefore overlaps with ALDI++ on masking and on the teacher-student skeleton.
- Official code deviates from the paper in several ways (quality weight, colour augmentation, an inherited SADA bug); see section 1.

1. THE DETECTION METHOD

Base and detector
- Base UDA method: SADA, "adversarial training on image and instance level" (P Sec. 4.1 "Object Detection"; P Supp. B).
- Detector: Faster R-CNN, ResNet-50 + FPN, in a maskrcnn-benchmark fork of sa-da-faster (D/README.md "Acknowledgements").
- Init: ImageNet R-50 (`catalog://ImageNetPretrained/MSRA/R-50`), no source burn-in (D/configs/da_faster_rcnn/e2e_da_faster_rcnn_R_50_FPN_masking_cs.yaml L3). Stem + res2 frozen, frozen BN (D/maskrcnn_benchmark/config/defaults.py L106, L288-290).
- Benchmark: Cityscapes -> Foggy Cityscapes, 8 classes, mAP@0.5 (P Sec. 4.1). Only fog level beta = 0.02 is used (D/tools/cityscapes/convert_foggy_cityscapes_to_coco.py L157).

Paper hyperparameters (P Sec. 4.1 "Object Detection" and "MIC Parameters")
- LR 0.0025, 60k iterations, lambda_adv = 0.1, batch size 2, "same parameters as in [8]".
- Patch size b = 64 by default, divided by 2 for half-resolution methods including SADA, so 32 for detection.
- Mask ratio r = 0.5 for detection (0.7 elsewhere), because objects are sparse.
- EMA alpha = 0.9 for detection (0.999 for segmentation).
- lambda_M = 1; pseudo-label box threshold delta = 0.8 "following [14, 52]" (UMT, Adaptive Teacher).
- Colour augmentation: brightness, contrast, saturation, hue, blur.

One training iteration (D/maskrcnn_benchmark/engine/trainer.py, `do_mask_da_train`, L200-322)
- Batch: 1 source + 1 target image. `IMS_PER_BATCH: 2` is halved per domain (D/maskrcnn_benchmark/data/build.py L117-122).
- Teacher update comes first: EMA over the whole state_dict, constant alpha 0.9, copied from the student at iteration 0 (trainer.py L236; D/maskrcnn_benchmark/modeling/teacher.py L19-38). No alpha warm-up. The teacher is not reloaded on resume, so resume is not exact.
- Teacher (eval mode) predicts on the unmasked target tensor (L237), using standard test post-processing: score >= 0.05, NMS 0.5, 100 detections (defaults.py L205-211).
- Pseudo-label rule: keep boxes with score >= 0.8, hard class labels; images with no surviving box are dropped from the masked pass (trainer.py L238, L325-345).
- Student pass 1 (source + unmasked target):
  - Supervised RPN/ROI losses on source only. Target images are skipped in the RPN loss (D/maskrcnn_benchmark/modeling/rpn/loss.py L62-64) and masked out of the ROI loss (D/maskrcnn_benchmark/modeling/roi_heads/box_head/loss.py L193-198).
  - SADA losses on both domains.
- Student pass 2 (masked target, pseudo-labels flagged as labeled, `with_DA_ON=False`; trainer.py L243-246):
  - Kept: ROI classification CE and RPN objectness BCE, each times `PSEUDO_LABEL_LAMBDA` = 1.0.
  - Zeroed: both box-regression losses (trainer.py L259-265).
  - A maintainer's reason for dropping regression: it follows SADA and the regression head is more robust to shift (https://github.com/lhoyer/MIC/issues/88).
- Final loss = sum of all terms with weight 1 (L267-269).
- The evaluated model is the student `model_final`, not the teacher (D/tools/train_net.py L263-266; D/README.md "Testing").

Masking (D/maskrcnn_benchmark/modeling/masking.py L111-125)
- Grid of round(H/32) x round(W/32) cells, a cell is kept if U(0,1) > 0.5, nearest-neighbour upsampled, multiplied into the image.
- It is applied to the normalised, padded batch tensor, so masked pixels equal the dataset mean colour, not black.
- The masked view comes from the same tensor the teacher sees, so geometry is identical.

Quality weight: code differs from the paper
- Paper: the classification quality estimate, Eq. 10 = max softmax of the teacher on the full image, is applied "to each bounding box in the classification branches" (P Sec. 3.2).
- Code, ROI: weight = max softmax of the student's own logits on the masked image, detached, per sampled proposal (box_head/loss.py L205-209, `PSEUDO_LABEL_WEIGHT: 'prob'`).
- Code, RPN: weight = sigmoid of the student's objectness logit, not detached (rpn/loss.py L140-145).
- ALDI's re-implementation copies the ROI form only (AX/aldi/model.py L85-93).

Colour augmentation: effectively frozen per run
- Settings: jitter strength 0.2, probability 0.2, blur on (train_net.py L97-98).
- The jitter and blur decisions are drawn once in `Masking.__init__`, not per iteration (masking.py L99-109).
- With the default `--seed 1` (train_net.py L208, L261), Python's first two draws are 0.134 and 0.847. That gives jitter never applied (needs > 0.2) and blur always applied (needs > 0.5), with sigma ~ U(0.15, 1.15) per call (masking.py L74-90).
- UNVERIFIED: I computed the two draws but did not exhaustively check that nothing else consumes Python `random` between seeding and construction.
- The detection `denorm` omits the /255 that the segmentation code has (masking.py L47-48 vs https://github.com/lhoyer/MIC/blob/master/seg/mmseg/models/utils/dacs_transforms.py L40-41), so jitter would act on 0-255 BGR values if it ever fired.

Other augmentation
- Resize + horizontal flip 0.5 only, for both domains (D/maskrcnn_benchmark/data/transforms/build.py L5-28).

2. MIC PROPER vs INHERITED FROM SADA

Inherited unchanged
- `da_heads.py` and `da_heads/loss.py` are byte-identical to https://github.com/yuhuayc/sa-da-faster (compared with `cmp`).
- Image-level domain classifier: one per FPN level, 5 levels, 1x1 conv 256->512->1; BCE on maps upsampled to the P2 size (D/maskrcnn_benchmark/modeling/da_heads/da_heads.py L11-51; da_heads/loss.py L85-101).
- Instance-level domain classifier: one per pyramid level, FC 1024->1024->1024->1 with dropout 0.5, on box-head features of 256 randomly sampled proposals per image (da_heads.py L131-191; loss.py L112-114).
- Consistency regulariser: L1 between ROI-pooled image-level domain probability and instance-level probability (loss.py L116-121).
- Gradient-reversal weights scale only the gradient into the features; the loss terms themselves have weight 1 (da_heads.py L215-218).
- "Scale-aware" means separate discriminators per pyramid level. This is read from the code and a maintainer comment; the SADA paper is paywalled, so its own formulation is UNVERIFIED (abstract only: https://link.springer.com/article/10.1007/s11263-021-01447-x).
- Also inherited: detector, single-scale 800/1600 input, SGD schedule, 1:1 batches, ImageNet init.

Inherited bug
- `return result` sits inside the level loop of `DAInsHead.forward` (da_heads.py L191), so only level-0 RoIs get a discriminator output.
- Maintainers confirmed it; the fixed re-run gave 47.4 vs 47.6 mAP and they kept the bug for consistency (https://github.com/lhoyer/MIC/issues/22).
- ALDI's port keeps it deliberately (AX/aldi/sada.py L358-361).

Added by MIC (diff against sa-da-faster)
- 8 config keys, the EMA teacher, the masking module, `do_mask_da_train`, the 'prob' loss weighting, and the `with_DA_ON` flag.

"MIC without the unlabeled target stream"
- The masked-consistency loss needs target images and teacher pseudo-labels; all three SADA losses need target images. Neither survives.
- What remains: supervised Faster R-CNN on the labeled stream with resize + flip, and an EMA(0.9) copy that never enters the loss (and is not the evaluated model in the official code).
- So the control arm would be essentially fine-tuning with source replay, much thinner than the ALDI++ replay arm, which keeps strong augmentation, random erasing and the EMA teacher (/media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/train.py:127, :141, :231).
- ALDI states the same rule: "any technique that does not need target-domain data to run should also be used by source-only and oracle models" (A Sec. 6.1). It found method-specific source-only models nearly identical, except SADA's, which is weaker for lack of EMA (A App. A.7, Fig. 10).
- A possible intermediate control: mask labeled images and train on ground truth. The segmentation code has this (`source_only` / `separatesrc`, no quality weight: https://github.com/lhoyer/MIC/blob/master/seg/mmseg/models/uda/masking_consistency_module.py L91-109). The detection code has no such mode, and no published ALDI config sets `LABELED_MIC_AUG: True` (checked all 119 YAMLs on `main` and `extras`).

3. OFFICIAL DETECTION CONFIG

Only one config exists: D/configs/da_faster_rcnn/e2e_da_faster_rcnn_R_50_FPN_masking_cs.yaml.

| Group | Values |
|---|---|
| Model | `GeneralizedRCNN`, `R-50-FPN`, `OUT_CHANNELS` 256, `NUM_CLASSES` 9 |
| RPN | strides (4, 8, 16, 32, 64); pre-NMS top-N train 2000, test 1000; post-NMS test 1000 |
| ROI | `BATCH_SIZE_PER_IMAGE` 256; pooler 7x7, sampling ratio 2; `FPN2MLPFeatureExtractor` |
| SADA | `DA_IMG_GRL_WEIGHT` 0.025 (0.01 in SADA's own Sim10k config); `DA_INS_GRL_WEIGHT` 0.1; `COS_WEIGHT` 0.1 |
| MIC | `MIC_ON` True; `MASKING_AUGMENTATION` True; `PSEUDO_LABEL_THRESHOLD` 0.8; `PSEUDO_LABEL_LAMBDA` 1.0; `PSEUDO_LABEL_WEIGHT` 'prob'; `MASKING_BLOCK_SIZE` 32; `MASKING_RATIO` 0.5; `TEACHER_ALPHA` 0.9 |
| Input | min 800, max 1600 (train and test); `SIZE_DIVISIBILITY` 32 |
| Solver | `BASE_LR` 0.0025; `WEIGHT_DECAY` 1e-4; `STEPS` (30000, 40000); `MAX_ITER` 60000; `IMS_PER_BATCH` 2; checkpoint every 10000 |

Unset keys fall back to defaults.py:
- SGD momentum 0.9, bias LR x2, bias weight decay 0, gamma 0.1, linear warm-up over 500 iterations from 1/3 (L362-378).
- MIC defaults if the keys are absent: threshold 0.7, lambda 0.5, weight 'none', augmentation off (L39-46).
- Pixel mean [102.98, 115.95, 122.77], std 1, BGR 0-255 (L61-65).

4. LICENSE AND FRAMEWORK
- det/LICENSE is the MIT License: "Copyright (c) 2022 ETH Zurich, Lukas Hoyer and MPI for Informatics, Haoran Wang; Copyright (c) 2018 Facebook" (D/LICENSE).
- There is no repository-root LICENSE. cls/ is MIT; seg/ is Apache-2.0 with exceptions (https://github.com/lhoyer/MIC/blob/master/seg/LICENSES.md).
- sa-da-faster is MIT (https://github.com/yuhuayc/sa-da-faster/blob/master/LICENSE).
- Framework: maskrcnn-benchmark (deprecated), via sa-da-faster at commit e60f4ec. "Tested under Debian 11 with Python 3.9 and PyTorch 1.12.0"; install pins python 3.9.7, pytorch 1.12.0, torchvision 0.13.0, cudatoolkit 11.3, timm 0.6.11, kornia 0.5.8, einops 0.4.1 (D/README.md, D/INSTALL.md).
- The ALDI repository has no license file (root tree: .gitignore, .gitmodules, README.md, aldi, configs, docs, pyproject.toml, tests, tools). This matches the statement in /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/docs/overleaf/sections/02_data_method.tex:150.

5. REPORTED RESULTS AND REPRODUCIBILITY

Original paper, Cityscapes -> Foggy Cityscapes, mAP@0.5 (P Table 5)

| Method | Bus | Bicycle | Car | Mcycle | Person | Rider | Train | Truck | mAP |
|---|---|---|---|---|---|---|---|---|---|
| SADA | 50.3 | 45.4 | 62.1 | 32.4 | 48.5 | 52.6 | 31.5 | 29.5 | 44.0 |
| MIC (SADA) | 52.4 | 47.5 | 67.0 | 40.6 | 50.9 | 55.3 | 33.7 | 33.9 | 47.6 |

- Gain +3.6 mAP. There is no detection ablation and no seed variance in the paper or supplement.

ALDI re-implementation (A Tables 12-14; AP50 on CS -> Foggy CS, all three fog levels)

| Setting | Source-only | SADA | MIC | AT | ALDI++ | Oracle |
|---|---|---|---|---|---|---|
| R50-FPN, ImageNet init | 51.9 | 42.9 | 54.0 (published 47.6) | 61.0 | 63.9 | 62.4 |
| R50-FPN, COCO init | 59.1 | 54.2 | 61.7 | 63.3 | 66.8 | 67.2 |
| ViTDet-B | 68.1 | 54.4 | 70.6 | 66.6 | 71.0 | 74.5 |

- Under fair settings MIC gains about +2 to +2.6 AP50 over a fair source-only model; SADA alone falls below source-only.
- Other benchmarks, COCO init: Sim10k -> CS, MIC 73.1 vs source-only 76.8; CFC Kenai -> Channel, MIC 75.5 vs 66.7 (A Table 13).
- ALDI's MIC settings (A Table 10; AX/configs/cityscapes/cityscapes_priorart/MIC-Cityscapes.yaml; AX/configs/cityscapes/MeanTeacher-Cityscapes.yaml L21-26):
  - no burn-in; source augmentation flip + multi-scale; target student view flip, multi-scale, jitter, blur, MIC mask;
  - batch 1:1; threshold + NMS; hard labels on ROI class and RPN objectness only;
  - SADA image + instance alignment; EMA alpha 0.9; quality weight on.
- Quality weight "makes performance slightly worse (AP50 on Foggy Cityscapes of 62.8 vs. 63.1 without)" (A App. B.3.2). Which setting produced those two numbers is UNVERIFIED; they differ from the 61.7 in Table 13.
- ImageNet-init MIC needed LR 0.01: "diverges with 0.06" (AX/configs/cityscapes/cityscapes_pretraining/MIC-Cityscapes_ImageNet.yaml L5).
- ALDI notes that AT and MIC were originally scored on different ground-truth test labels (A App. A.6, Fig. 9).

Notes from the MIC issue tracker
- A wrong annotation file gave 10.8 AP50; correct files reproduce the paper. That run logged 60k iterations in 9:26:56, 0.567 s/it, GPU not stated (https://github.com/lhoyer/MIC/issues/14).
- The SADA loss weights are task-sensitive. A user reported Kitti -> CS at about 46 car AP, and about 48 with the three DA weights at 0; the maintainer advised re-tuning per task (https://github.com/lhoyer/MIC/issues/45).

Cost
- For hosts without an EMA teacher, MIC "reduces training speed by 75%" (1.40 -> 0.81 it/s, segmentation) with +3% memory (P Sec. 4.5, Table 10).
- My estimate for this project (UNVERIFIED): a MIC-style step without SADA costs about the same as the local ALDI++ step; adding SADA needs an extra student pass on the unmasked target images.

6. MIC WITH LABELED TARGET DATA
- No use of MIC in semi-supervised or few-shot domain-adaptive detection was found. The search was limited, so absence is UNVERIFIED.
- Closest evidence, all semantic segmentation:
  - Fully supervised target training plus MIC: DAFormer on Cityscapes 77.6 -> 77.9 mIoU (+0.3), against +2.3 in UDA (P Table 9).
  - MIC on labeled source images only: 71.1 vs 73.8 for the host on GTA -> CS (-2.7), and 66.5 vs 65.3 on CS -> ACDC (+1.2) (P Table 6).
- The SSDA segmentation paper arXiv 2411.18728 extends DAFormer, not MIC; its text has no mention of MIC (https://arxiv.org/html/2411.18728v1).

7. BIBLIOGRAPHY
- MIC: L. Hoyer, D. Dai, H. Wang, L. Van Gool, "MIC: Masked Image Consistency for Context-Enhanced Domain Adaptation," Proc. IEEE/CVF CVPR, June 2023, pp. 11721-11732; arXiv:2212.01322 (https://openaccess.thecvf.com/content/CVPR2023/html/Hoyer_MIC_Masked_Image_Consistency_for_Context-Enhanced_Domain_Adaptation_CVPR_2023_paper.html). It matches the existing entry at /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/docs/overleaf/references.bib:10-16.
- SADA (not yet in references.bib): Y. Chen, H. Wang, W. Li, C. Sakaridis, D. Dai, L. Van Gool, "Scale-Aware Domain Adaptive Faster R-CNN," International Journal of Computer Vision, vol. 129, no. 7, pp. 2223-2243, 2021, doi:10.1007/s11263-021-01447-x.
- ALDI is now published: Transactions on Machine Learning Research, 03/2025, OpenReview id ssXSrZ94sR (A, first page). references.bib:27-34 still lists it as a 2024 arXiv preprint.

SIDE FACT: WHAT ALDI / ALDI++ BORROWS FROM MIC

Borrowed
- Only the masking augmentation, on the target student view. ALDI++ target augmentation is "F, M, J, B, MIC"; the source side uses cutout instead (A Table 10).
- ALDI++ config: `UNLABELED_MIC_AUG: True`, `UNLABELED_INCLUDE_RANDOM_ERASING: False`, `LABELED_MIC_AUG: False` (AM/configs/cityscapes/ALDI-Best-Cityscapes.yaml L18-22); `MIC_RATIO` 0.5, `MIC_BLOCK_SIZE` 32 (AM/aldi/config.py L20-23).
- It is applied after the photometric strong augmentations, on the raw image, so masked pixels are black (AM/aldi/aug.py L29-35, L154-176).
- Ablation of the student target view, AP50 on Foggy CS: weak 52.6; + jitter 59.0; + jitter + erase 63.1; + jitter + MIC 64.3 (A Table 1a). MIC masking is worth +1.2 over random erasing.

Not borrowed
- Quality weight: implemented only for the MIC re-implementation, and it hurt.
- SADA alignment: all feature alignment is disabled in ALDI++ (A Sec. 4).
- Hard class-only pseudo-labels: ALDI++ uses soft distillation on all four outputs, including box regression.
- EMA 0.9 without burn-in: ALDI++ uses burn-in and alpha 0.9996 (AM/aldi/config.py L28).
- Evaluating the student: ALDI++ evaluates the teacher.

Local implementation
- Same masking, 0.5 / 32 px, on the unlabeled student view only: /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/augment.py:82-87 and /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/train.py:245.
- Labeled images get erasing and no mask (train.py:231).
- Threshold 0.8 is used only for sampling (/media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/scripts/bdd_adapt/distill.py:4-5, :19).

Overlap, if MIC is the second method
- Shared with the local ALDI++: EMA teacher-student skeleton, the 0.5 / 32 px masked student view, the 0.8 threshold, 1:1 labeled:unlabeled batches.
- New in MIC:
  1. SADA adversarial alignment, which is feature alignment rather than mean-teacher;
  2. hard pseudo-labels with class/objectness losses only, plus the confidence weight;
  3. fast EMA 0.9 with no burn-in (starting from this project's source checkpoint would itself be a deviation);
  4. weak-only labeled augmentation;
  5. student evaluated.
- A MIC arm therefore adds a "mean-teacher + adversarial alignment, hard-label" data point but is not independent of ALDI++, and its replay arm collapses to roughly fine-tuning with source replay (section 2).

Downloaded sources are in /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad (subfolders mic_dl, mic_dl2, mic_pdf, aldi_dl, aldi_extras, aldi_cfgs, aldi_pdf, sada_dl); this is temporary and outside the repository.
