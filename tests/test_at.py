"""Direction 2 port: Adaptive Teacher losses, discriminator, views and the update step (CPU)."""
from __future__ import annotations

import copy
import hashlib
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from bdd_adapt.augment import generator_for, strong  # noqa: E402
from bdd_adapt import train as aldi_train  # noqa: E402
from bdd_at import train as at_train  # noqa: E402
from bdd_at.align import ImageDiscriminator, build_discriminator, domain_loss, grad_reverse  # noqa: E402
from bdd_at.losses import detector_losses, pseudo_label_losses  # noqa: E402
from bdd_pipeline.model import freeze_batch_norm  # noqa: E402

# sha256 prefixes recorded by every existing ALDI++ run: the frozen package must not change.
FROZEN_ADAPT = {"__init__.py": "e993d603", "augment.py": "9e48e21a", "distill.py": "44b8364a", "grid.py": "a3d87c4b",
                "train.py": "1986380e"}


def small_detector(seed: int = 0):
    torch.manual_seed(seed)
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=11, min_size=128, max_size=128)
    freeze_batch_norm(model.backbone)
    return model


def images(count: int, seed: int = 1) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.rand((3, 128, 128), generator=generator) for _ in range(count)]


def target() -> dict:
    return {"boxes": torch.tensor([[10.0, 12.0, 70.0, 80.0]]), "labels": torch.tensor([3])}


def labeled_batches() -> list[tuple]:
    a, b = images(2)
    return [("source", [a], [target()], [0]), ("target", [b], [target()], [0])]


def sgd(student, discriminator):
    groups = [{"params": [p for p in student.parameters() if p.requires_grad]}]
    if discriminator is not None:
        groups.append({"params": list(discriminator.parameters())})
    return torch.optim.SGD(groups, lr=0.01, momentum=0.9)


def run_update(student, teacher, discriminator, unlabeled, domain_weight=0.1):
    optimizer = sgd(student, discriminator)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return at_train.update(student, teacher, discriminator, optimizer, scaler, nullcontext, labeled_batches(), unlabeled,
                           seed=0, device=torch.device("cpu"), ema_alpha=0.9, unsup_weight=1.0,
                           domain_weight=domain_weight, clip=10.0, amp=False, step=0), optimizer


class LossTest(unittest.TestCase):
    def test_detector_losses_match_model_forward(self):
        model = small_detector().train()
        batch, targets = images(2), [target(), target()]
        torch.manual_seed(5)
        expected = model(batch, [dict(t) for t in targets])
        torch.manual_seed(5)
        losses, features = detector_losses(model, batch, targets)
        self.assertEqual(set(losses), set(expected))
        for key in expected:
            self.assertEqual(float(losses[key]), float(expected[key]))
        self.assertEqual(features["0"].shape[1:], (256, 32, 32))  # P2: 256 channels, stride 4

    def test_pseudo_losses_keep_classification_only(self):
        student, teacher = small_detector().train(), small_detector().eval()
        weak = images(2)
        losses, info = pseudo_label_losses(student, teacher, weak, [w.clone() for w in weak], threshold=0.0)
        self.assertEqual(set(losses), {"loss_pseudo_cls", "loss_pseudo_obj"})
        self.assertGreater(info["pseudo_boxes"], 0)
        sum(losses.values()).backward()
        self.assertIsNone(student.roi_heads.box_predictor.bbox_pred.weight.grad)
        self.assertIsNone(student.rpn.head.bbox_pred.weight.grad)
        self.assertGreater(float(student.roi_heads.box_predictor.cls_score.weight.grad.abs().sum()), 0)
        self.assertGreater(float(student.rpn.head.cls_logits.weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_no_pseudo_labels_is_finite_and_targets_reach_the_loss(self):
        student, teacher = small_detector().train(), small_detector().eval()
        weak = images(2)
        torch.manual_seed(3)
        empty, info = pseudo_label_losses(student, teacher, weak, weak, threshold=1.01)
        torch.manual_seed(3)
        full, _ = pseudo_label_losses(student, teacher, weak, weak, threshold=0.0)
        self.assertEqual(info["pseudo_boxes"], 0)
        self.assertTrue(all(torch.isfinite(v) for v in empty.values()))
        self.assertNotEqual(float(empty["loss_pseudo_cls"]), float(full["loss_pseudo_cls"]))

    def test_modes_and_geometry_are_enforced(self):
        student, teacher = small_detector().train(), small_detector().eval()
        weak = images(2)
        with self.assertRaises(ValueError):
            pseudo_label_losses(student, copy.deepcopy(teacher).train(), weak, weak)
        with self.assertRaises(ValueError):
            pseudo_label_losses(student, teacher, weak, weak[:1])


class AlignTest(unittest.TestCase):
    def test_discriminator_shape_and_parameter_count(self):
        discriminator = ImageDiscriminator()
        self.assertEqual(discriminator(torch.zeros(2, 256, 23, 40)).shape, (2, 1, 23, 40))
        self.assertEqual(sum(p.numel() for p in discriminator.parameters()), 1_033_857)

    def test_reversal_negates_the_feature_gradient_only(self):
        discriminator = ImageDiscriminator(8)
        feature = torch.randn(1, 8, 6, 6, requires_grad=True)
        loss, _ = domain_loss(discriminator, feature, 1.0)
        loss.backward()
        reversed_feature = feature.grad.clone()
        reversed_weights = [p.grad.clone() for p in discriminator.parameters()]
        feature.grad = None
        discriminator.zero_grad()
        logits = discriminator(feature).float()
        torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones_like(logits)).backward()
        self.assertTrue(torch.allclose(reversed_feature, -feature.grad))
        self.assertGreater(float(feature.grad.abs().sum()), 0)
        for a, b in zip(reversed_weights, (p.grad for p in discriminator.parameters())):
            self.assertTrue(torch.allclose(a, b))
        self.assertTrue(torch.equal(grad_reverse(feature), feature))

    def test_domain_labels(self):
        discriminator = ImageDiscriminator(8)
        for parameter in discriminator.parameters():
            torch.nn.init.zeros_(parameter)
        discriminator.layers[-1].bias.data.fill_(20.0)  # every location says "target"
        feature = torch.zeros(1, 8, 4, 4)
        target_loss, target_accuracy = domain_loss(discriminator, feature, 1.0)
        source_loss, source_accuracy = domain_loss(discriminator, feature, 0.0)
        self.assertLess(float(target_loss), 1e-6)
        self.assertGreater(float(source_loss), 10)
        self.assertEqual((target_accuracy, source_accuracy), (1.0, 0.0))

    def test_discriminator_init_is_seeded_and_leaves_the_global_rng(self):
        torch.manual_seed(7)
        before = torch.rand(3)
        torch.manual_seed(7)
        first = build_discriminator(0)
        after = torch.rand(3)
        self.assertTrue(torch.equal(before, after))
        same, other = build_discriminator(0), build_discriminator(1)
        self.assertTrue(torch.equal(first.layers[0].weight, same.layers[0].weight))
        self.assertFalse(torch.equal(first.layers[0].weight, other.layers[0].weight))


class UpdateTest(unittest.TestCase):
    def test_labeled_views_order_and_source_rows(self):
        views, targets, source_rows = at_train.labeled_views(labeled_batches(), 0, torch.device("cpu"))
        a, b = images(2)
        self.assertEqual(len(views), 4)
        self.assertTrue(torch.equal(views[2], a) and torch.equal(views[3], b))  # weak = stream image
        self.assertTrue(torch.equal(views[0], strong(a, generator_for(0, "source", 0), erase=True, mic=False)))
        self.assertTrue(torch.equal(views[1], strong(b, generator_for(0, "target", 0), erase=True, mic=False)))
        self.assertEqual(source_rows, [2])  # the weak SOURCE view only; never the labeled target image
        self.assertTrue(torch.equal(targets[0]["boxes"], targets[2]["boxes"]))

    def test_streams_are_the_aldi_port_objects(self):
        self.assertIs(at_train.Stream, aldi_train.Stream)
        self.assertIs(at_train.labeled_plan, aldi_train.labeled_plan)
        self.assertIs(at_train.run_updates, aldi_train.run_updates)

    def test_adapt_update_steps_student_discriminator_and_teacher(self):
        student = small_detector()
        teacher = copy.deepcopy(student).eval()
        discriminator = build_discriminator(0)
        d_before = copy.deepcopy(discriminator.state_dict())
        t_before = copy.deepcopy(teacher.state_dict())
        weak = images(2, seed=9)
        (values, diagnostics, info), optimizer = run_update(student, teacher, discriminator, (weak, [0, 1]))
        self.assertEqual(len(optimizer.param_groups), 2)
        for key in ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg", "loss_pseudo_cls",
                    "loss_pseudo_obj", "loss_D_src", "loss_D_tgt"):
            self.assertIn(key, values)
        self.assertIn("pseudo_boxes", diagnostics)
        self.assertFalse(info["amp_step_skipped"])
        self.assertTrue(any(not torch.equal(d_before[k], v) for k, v in discriminator.state_dict().items()))
        key = "roi_heads.box_predictor.cls_score.weight"
        expected = 0.9 * t_before[key] + 0.1 * student.state_dict()[key]
        self.assertTrue(torch.allclose(teacher.state_dict()[key], expected, atol=1e-7))
        self.assertFalse(teacher.training)

    def test_replay_update_uses_no_teacher_forward_and_no_discriminator(self):
        student = small_detector()
        teacher = copy.deepcopy(student).eval()
        teacher.forward = None  # any teacher forward would raise
        teacher.backbone.forward = None
        (values, diagnostics, info), optimizer = run_update(student, teacher, None, None)
        self.assertEqual(set(values), {"loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"})
        self.assertEqual(diagnostics, {})
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertNotIn("grad_norm_D", info)

    def test_domain_weight_scales_only_the_discriminator_path(self):
        gradients = []
        for weight in (0.1, 0.2):
            student = small_detector()
            teacher = copy.deepcopy(student).eval()
            discriminator = build_discriminator(0)
            optimizer = sgd(student, discriminator)
            optimizer.zero_grad()
            views, targets, rows = at_train.labeled_views(labeled_batches(), 0, torch.device("cpu"))
            torch.manual_seed(1)
            _, features = detector_losses(student.train(), views, targets)
            loss, _ = domain_loss(discriminator, features["0"][rows], 0.0)
            (weight * loss).backward()
            gradients.append(discriminator.layers[0].weight.grad.clone())
        self.assertTrue(torch.allclose(2 * gradients[0], gradients[1], rtol=1e-4, atol=1e-9))


class ProvenanceTest(unittest.TestCase):
    def test_frozen_packages_unchanged(self):
        for name, prefix in FROZEN_ADAPT.items():
            digest = hashlib.sha256((SCRIPTS / "bdd_adapt" / name).read_bytes()).hexdigest()
            self.assertTrue(digest.startswith(prefix), name)

    def test_provenance_lists_three_packages_and_entry_scripts(self):
        files = at_train.provenance()
        for expected in ("bdd_at/train.py", "bdd_at/losses.py", "bdd_at/align.py", "bdd_adapt/train.py",
                         "bdd_adapt/distill.py", "bdd_pipeline/model.py", "bdd_pipeline/evaluation.py", "train_at.py"):
            self.assertIn(expected, files)

    def test_stage_names_are_distinct_from_the_aldi_port(self):
        self.assertEqual(at_train.STAGES, ("at-adapt", "at-noalign", "at-replay"))
        self.assertFalse(set(at_train.STAGES) & {"adapt", "replay", "fine-tune", "source"})


if __name__ == "__main__":
    unittest.main()
