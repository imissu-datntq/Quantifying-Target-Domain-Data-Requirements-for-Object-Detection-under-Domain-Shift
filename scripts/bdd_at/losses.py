"""Adaptive Teacher losses on torchvision FasterRCNN internals.

detector_losses repeats the train-mode GeneralizedRCNN.forward (transform -> backbone -> rpn ->
roi_heads) and also returns the FPN features, so the discriminator can read P2 without a second
pass. pseudo_label_losses is the hard-label self-training term: the EMA teacher (eval, no grad)
detects on the weak view; detections >= threshold become targets for the student on the strong
view; only RoI classification and RPN objectness are kept (no box regression on pseudo-labels).
"""
from __future__ import annotations

import torch

from bdd_adapt.distill import THRESHOLD, pseudo_labels


def _check_boxes(targets: list[dict]) -> None:
    for target in targets:
        boxes = target["boxes"]
        if boxes.numel() and bool((boxes[:, 2:] <= boxes[:, :2]).any()):
            raise ValueError("Degenerate target box")


def detector_losses(model, images: list[torch.Tensor], targets: list[dict]) -> tuple[dict, dict]:
    """The four supervised torchvision losses and the feature dict of the same forward."""
    if not model.training:
        raise ValueError("Model must be in train mode")
    image_list, targets = model.transform(images, targets)
    _check_boxes(targets)
    features = model.backbone(image_list.tensors)
    proposals, rpn_losses = model.rpn(image_list, features, targets)
    _, roi_losses = model.roi_heads(features, proposals, image_list.image_sizes, targets)
    return {**roi_losses, **rpn_losses}, features


def backbone_features(model, images: list[torch.Tensor]) -> dict:
    """Transform + backbone/FPN only (the target-domain alignment pass)."""
    image_list, _ = model.transform(images)
    return model.backbone(image_list.tensors)


def pseudo_label_losses(student, teacher, weak: list[torch.Tensor], strong: list[torch.Tensor],
                        threshold: float = THRESHOLD) -> tuple[dict, dict]:
    """Hard pseudo-label losses (classification + objectness only) and diagnostics."""
    if not student.training or teacher.training:
        raise ValueError("Student must be in train mode and the teacher in eval mode")
    with torch.no_grad():
        images_t, _ = teacher.transform(weak)
        features_t = teacher.backbone(images_t.tensors)
        targets = pseudo_labels(teacher, images_t, features_t, threshold)
    images_s, _ = student.transform(strong)
    if images_s.tensors.shape != images_t.tensors.shape or images_s.image_sizes != images_t.image_sizes:
        raise ValueError("Weak and strong views must share geometry")
    # Pseudo boxes are already in the model-input frame: call rpn / roi_heads directly, never
    # through transform again (it would rescale the boxes whenever the resize is not the identity).
    _check_boxes(targets)
    features = student.backbone(images_s.tensors)
    proposals, rpn_losses = student.rpn(images_s, features, targets)
    _, roi_losses = student.roi_heads(features, proposals, images_s.image_sizes, targets)
    losses = {"loss_pseudo_cls": roi_losses["loss_classifier"], "loss_pseudo_obj": rpn_losses["loss_objectness"]}
    return losses, {"pseudo_boxes": sum(len(t["boxes"]) for t in targets)}
