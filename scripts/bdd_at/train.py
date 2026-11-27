"""Resumable Adaptive Teacher runs from the source model: `at-adapt`, `at-noalign`, `at-replay`.

Per update the labeled stream gives 2 images (2 source at N=0; 1 source + 1 labeled target at N>0),
each used in a strong and a weak (flip-only) view: one supervised forward on 4 image-views.
`at-adapt` adds an unlabeled stream of 2 target-train images read without annotations: hard
pseudo-labels from the EMA teacher (classification + objectness only) and an image-level domain
discriminator on FPN P2 (weak source = 0, weak unlabeled target = 1; labeled target images are
never a discriminator input). `at-noalign` is `at-adapt` without the discriminator. `at-replay`
is the control arm: no unlabeled stream, hence no pseudo-labels and no discriminator.

Streams, seeds, flips and the strong view are imported unchanged from the ALDI++ port, so update s
reads the same images as the ALDI++ run with the same seed. The EMA teacher is the kept model
(last.pt["model"]); the discriminator is saved under its own key. One backward per pass.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from prepare_revised_bdd100k import DOMAINS, sha256
from bdd_adapt.augment import generator_for, strong
from bdd_adapt.distill import THRESHOLD, ema_update
from bdd_adapt.train import (LABELED_PER_STEP, PILOT_VAL_IMAGES, UNLABELED_PER_STEP, Stream, labeled_plan, loader,
                             run_updates)
from bdd_pipeline.artifacts import (SCHEMA, atomic_checkpoint, atomic_json, environment, load_checkpoint,
                                    random_state, restore_random_state, seed_everything)
from bdd_pipeline.data import BDDDetection, BDDImages, domain_rows, nested_rows, read_manifests, selection_rows
from bdd_pipeline.evaluation import evaluate_model
from bdd_pipeline.model import MODEL_CONTRACT, build_model
from bdd_pipeline.training import choose_device

from .align import DOMAIN_LEVEL, SOURCE_DOMAIN, TARGET_DOMAIN, build_discriminator, domain_loss
from .losses import backbone_features, detector_losses, pseudo_label_losses

STAGES = ("at-adapt", "at-noalign", "at-replay")
SCRIPTS = Path(__file__).resolve().parents[1]


def provenance() -> dict:
    """sha256 of this package, of the two frozen packages it imports and of the entry scripts."""
    files = {}
    for package in ("bdd_at", "bdd_adapt", "bdd_pipeline"):
        for path in sorted((SCRIPTS / package).glob("*.py")):
            files[f"{package}/{path.name}"] = sha256(path)
    for name in ("train_at.py", "prepare_revised_bdd100k.py"):
        files[name] = sha256(SCRIPTS / name)
    return files


def labeled_views(batches: list[tuple], seed: int, device) -> tuple[list, list, list[int]]:
    """[strong(x) ...] + [weak(x) ...], targets duplicated, and the rows of the weak SOURCE views.

    `batches` is a list of (stream name, images, targets, indices). The strong view is the same call
    as the ALDI++ port; the weak view is the stream image (flip only).
    """
    weak, strong_views, targets, source_rows = [], [], [], []
    for name, images, batch_targets, indices in batches:
        for image, target, k in zip(images, batch_targets, indices):
            image = image.to(device, non_blocking=True)
            if name == "source":
                source_rows.append(len(weak))
            weak.append(image)
            strong_views.append(strong(image, generator_for(seed, name, k), erase=True, mic=False))
            targets.append({key: value.to(device) for key, value in target.items()})
    count = len(weak)
    return strong_views + weak, targets + [dict(t) for t in targets], [count + row for row in source_rows]


def update(student, teacher, discriminator, optimizer, scaler, autocast, labeled: list[tuple], unlabeled, *,
           seed: int, device, ema_alpha: float, unsup_weight: float, domain_weight: float, clip: float,
           amp: bool, step: int) -> tuple[dict, dict, dict]:
    """One update. Returns (loss values, diagnostics, step info). `unlabeled` is (images, indices) or None."""
    student.train()
    optimizer.zero_grad(set_to_none=True)
    values, diagnostics = {}, {}
    images, targets, source_rows = labeled_views(labeled, seed, device)
    with autocast():
        supervised, features = detector_losses(student, images, targets)
        loss = sum(supervised.values())
        if discriminator is not None:
            source_loss, accuracy = domain_loss(discriminator, features[DOMAIN_LEVEL][source_rows], SOURCE_DOMAIN)
            loss = loss + domain_weight * source_loss
            values["loss_D_src"] = float(source_loss.detach())
            diagnostics["D_accuracy_src"] = accuracy
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite supervised loss at step {step}")
    scaler.scale(loss).backward()
    values.update({key: float(value.detach()) for key, value in supervised.items()})
    if unlabeled is not None:
        batch_images, indices = unlabeled
        weak = [image.to(device, non_blocking=True) for image in batch_images]
        strong_views = [strong(image, generator_for(seed, "unlabeled", k), erase=True, mic=False)
                        for image, k in zip(weak, indices)]
        with autocast():
            pseudo, info = pseudo_label_losses(student, teacher, weak, strong_views)
            pseudo_loss = unsup_weight * sum(pseudo.values())
        if not torch.isfinite(pseudo_loss):
            raise FloatingPointError(f"Nonfinite pseudo-label loss at step {step}")
        scaler.scale(pseudo_loss).backward()
        values.update({key: float(value.detach()) for key, value in pseudo.items()})
        diagnostics.update(info)
        if discriminator is not None:
            with autocast():
                target_loss, accuracy = domain_loss(discriminator, backbone_features(student, weak)[DOMAIN_LEVEL],
                                                    TARGET_DOMAIN)
                weighted = domain_weight * target_loss
            if not torch.isfinite(weighted):
                raise FloatingPointError(f"Nonfinite domain loss at step {step}")
            scaler.scale(weighted).backward()
            values["loss_D_tgt"] = float(target_loss.detach())
            diagnostics["D_accuracy_tgt"] = accuracy
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), clip, error_if_nonfinite=not amp)
    info = {"grad_norm": float(norm) if torch.isfinite(norm) else None}
    if discriminator is not None:
        d_norm = torch.nn.utils.clip_grad_norm_(discriminator.parameters(), clip, error_if_nonfinite=not amp)
        info["grad_norm_D"] = float(d_norm) if torch.isfinite(d_norm) else None
    # A skipped AMP step is detected by the scaler lowering its scale: this also covers a non-finite
    # discriminator gradient, which the student's norm cannot show.
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    info["amp_step_skipped"] = bool(scaler.get_scale() < before) or info["grad_norm"] is None
    ema_update(teacher, student, ema_alpha)
    return values, diagnostics, info


def pilot_validation(manifests: dict, limit: int) -> list:
    """The fixed lighting-val subset of the 2026-11-03 pilot (bdd_adapt/train.py:113-117)."""
    validation = sorted(selection_rows(manifests, "lighting"), key=lambda row: row["name"])
    random.Random(0).shuffle(validation)
    return validation[:limit or PILOT_VAL_IMAGES]


def train(args: argparse.Namespace) -> dict:
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("AMP in this pipeline requires CUDA")
    budget = int(args.budget)
    if budget < 0:
        raise ValueError("Budget must be >= 0")
    uses_unlabeled = args.stage in ("at-adapt", "at-noalign")
    uses_discriminator = args.stage == "at-adapt"
    if uses_unlabeled and args.domain == "source":
        raise ValueError("Adaptation needs a target domain")
    if args.stage == "at-replay" and args.domain == "source" and budget:
        raise ValueError("Source-domain replay is the N=0 control only")
    if uses_discriminator and not args.domain_loss_weight > 0:
        raise ValueError("at-adapt needs --domain-loss-weight > 0 (use at-noalign for no discriminator)")
    if not uses_discriminator and args.domain_loss_weight:
        raise ValueError("--domain-loss-weight is for at-adapt only")
    if args.eval_every_updates and args.domain != "lighting":
        raise ValueError("Only lighting val may be used for decisions (pilot)")
    if (args.limit_pool or args.source_checkpoint is None) and not args.smoke:
        raise ValueError("Pool limits / random initialization only with --smoke")
    if not 0 < args.ema_alpha < 1 or args.floor_updates < 1 or args.unsup_loss_weight <= 0:
        raise ValueError("Invalid EMA alpha / update floor / unsupervised weight")
    root = args.dataset_root.resolve()
    metadata, manifests = read_manifests(root)
    source_rows = domain_rows(manifests, "train", "source")
    pool = domain_rows(manifests, "train", args.domain) if args.domain != "source" else []
    labeled_target = nested_rows(pool, str(budget), args.seed) if budget else []
    unlabeled = pool if uses_unlabeled else []
    validation = pilot_validation(manifests, args.limit_val) if args.eval_every_updates else []
    if args.limit_pool:
        source_rows, unlabeled = source_rows[:args.limit_pool], unlabeled[:args.limit_pool]
    total = run_updates(args.floor_updates, budget)
    source = load_checkpoint(args.source_checkpoint) if args.source_checkpoint else None
    if source and (source["config"]["stage"] != "source" or source["config"]["manifest_sha256"] != metadata["manifest_sha256"]):
        raise ValueError("Source checkpoint stage/dataset mismatch")
    if source and not args.smoke and (source["config"]["smoke"] or not source.get("training_completed", False)):
        raise ValueError("Research runs require the completed non-smoke source checkpoint")
    views = LABELED_PER_STEP * 2
    methods = {"at-adapt": "Adaptive Teacher (hard pseudo-labels cls+obj, image-level discriminator on P2, weak+strong labeled views, EMA teacher)",
               "at-noalign": "Adaptive Teacher without the discriminator (hard pseudo-labels cls+obj, weak+strong labeled views, EMA teacher)",
               "at-replay": "Adaptive Teacher control: weak+strong labeled views and EMA teacher, no unlabeled stream, no pseudo-labels, no discriminator"}
    config = {"stage": args.stage, "method": methods[args.stage], "domain": args.domain, "budget": str(budget), "seed": args.seed,
              "implementation_sha256": provenance(),
              "runtime_packages": environment()["packages"], "manifest_sha256": metadata["manifest_sha256"],
              "initialization": "source-checkpoint" if source else "none",
              "source_checkpoint_sha256": sha256(args.source_checkpoint) if source else None,
              "source_images": len(source_rows), "labeled_target_images": len(labeled_target),
              "unlabeled_target_images": len(unlabeled), "target_unlabeled_labels_accessed": False,
              "labeled_stream": [list(item) for item in labeled_plan(budget)], "labeled_views_per_update": views,
              "unlabeled_per_update": UNLABELED_PER_STEP if unlabeled else 0,
              "floor_updates": args.floor_updates, "total_updates": total, "epochs": None, "floor_steps": args.floor_updates,
              "effective_batch_size": views + (UNLABELED_PER_STEP if unlabeled else 0),
              "lr": args.lr, "lr_schedule": "linear warmup then constant", "warmup_updates": args.warmup_updates,
              "momentum": args.momentum, "weight_decay": args.weight_decay, "clip_grad_norm": args.clip_grad_norm,
              "ema_alpha": args.ema_alpha, "pseudo_label_threshold": THRESHOLD if unlabeled else None,
              "unsup_loss_weight": args.unsup_loss_weight if unlabeled else None,
              "domain_loss_weight": args.domain_loss_weight if uses_discriminator else None,
              "pilot_lock_sha256": sha256(args.pilot_lock) if args.pilot_lock else None,
              "discriminator": {"level": "P2 (key 0)", "architecture": "4x conv3x3 256-256-128-128-1, LeakyReLU 0.2",
                                "gradient_reversal": -1.0, "inputs": "weak source = 0, weak unlabeled target = 1"}
              if uses_discriminator else None,
              "components": {"pseudo_label_loss": bool(unlabeled), "discriminator": uses_discriminator},
              "backward": "per pass",
              "augmentation": {"labeled": "flip; strong view = strong photometric + random erasing; weak view = flip only",
                               "unlabeled_teacher": "flip", "unlabeled_student": "same flip + strong photometric + random erasing"},
              "kept_model": "final EMA teacher", "amp": args.amp, "device_type": device.type,
              "val_images": len(validation), "eval_every_updates": args.eval_every_updates,
              "save_every_updates": args.save_every_updates, "smoke": args.smoke, "limit_pool": args.limit_pool,
              "workers": args.workers, "threads": args.threads}
    if args.dry_run:
        print(json.dumps({"validated_configuration": config, "test_annotations_accessed": False}, indent=2))
        return config
    checkpoint = load_checkpoint(args.resume) if args.resume else None
    if checkpoint and checkpoint["config"] != config:
        raise ValueError(f"Resume configuration differs: {[k for k in config if checkpoint['config'].get(k) != config[k]]}")
    run = args.output_dir.resolve()
    if args.resume and args.resume.resolve() != run / "last.pt":
        raise ValueError("Exact resume must use last.pt in the original run directory")
    if run.exists() and any(run.iterdir()) and checkpoint is None:
        raise FileExistsError(f"Use a new output directory or --resume: {run}")
    seed_everything(args.seed)
    student = build_model("none").to(device)
    initial = checkpoint["student"] if checkpoint else source["model"] if source else None
    if initial is not None:
        student.load_state_dict(initial)
    teacher = copy.deepcopy(student)
    if checkpoint:
        teacher.load_state_dict(checkpoint["model"])
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    discriminator = build_discriminator(args.seed).to(device) if uses_discriminator else None
    if discriminator is not None and checkpoint:
        discriminator.load_state_dict(checkpoint["discriminator"])
    groups = [{"params": [p for p in student.parameters() if p.requires_grad]}]
    if discriminator is not None:
        groups.append({"params": list(discriminator.parameters())})
    optimizer = torch.optim.SGD(groups, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    streams = {"source": Stream(BDDDetection(root, "train", source_rows), "source", args.seed, True)}
    if labeled_target:
        streams["target"] = Stream(BDDDetection(root, "train", labeled_target), "target", args.seed, True)
    if unlabeled:
        streams["unlabeled"] = Stream(BDDImages(root, "train", unlabeled), "unlabeled", args.seed, False)
    val_data = BDDDetection(root, "val", validation) if validation else None
    run.mkdir(parents=True, exist_ok=True)
    if checkpoint is None:
        atomic_json(run / "config.json", config)
        atomic_json(run / "environment.json", environment())
        atomic_json(run / "model_contract.json", MODEL_CONTRACT)
        atomic_json(run / "selected_images.json", {"labeled_target": [r["name"] for r in labeled_target],
                                                   "unlabeled_target": [r["name"] for r in unlabeled],
                                                   "val": [r["name"] for r in validation]})
    step = checkpoint["global_step"] if checkpoint else 0
    processed = checkpoint["processed_images"] if checkpoint else 0
    training_seconds = checkpoint["training_seconds"] if checkpoint else 0.0
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        restore_random_state(checkpoint["random_state"])
    log_path = run / "training.jsonl"
    if checkpoint and log_path.exists():
        lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if json.loads(line)["step"] <= step]
        log_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    def validate(at: int) -> dict | None:
        if val_data is None or (at % args.eval_every_updates and at != total) or (run / f"validation_step_{at}.json").exists():
            return None
        metrics, _ = evaluate_model(teacher, val_data, device, batch_size=4, workers=args.workers, amp=args.amp)
        metrics.update(split="val", domain="lighting", step=at, model="ema_teacher", smoke=args.smoke)
        atomic_json(run / f"validation_step_{at}.json", metrics)
        print(f"val step={at} reliable_AP50_95={metrics['reliable_AP50_95']}", flush=True)
        return metrics

    validate(step)
    limit = min(total, step + (args.stop_after_updates or total))
    pin = device.type == "cuda"
    plan = labeled_plan(budget)
    loaders = {name: loader(streams[name], count, step, limit, args.workers, pin) for name, count in plan}
    if unlabeled:
        loaders["unlabeled"] = loader(streams["unlabeled"], UNLABELED_PER_STEP, step, limit, args.workers, pin)
    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if args.amp else nullcontext
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    invocation_start = time.perf_counter()
    while step < limit:
        if device.type == "cuda":
            torch.cuda.synchronize()
        tick = time.perf_counter()
        lr = args.lr * (0.1 + 0.9 * (step + 1) / args.warmup_updates if step < args.warmup_updates else 1.0)
        for group in optimizer.param_groups:
            group["lr"] = lr
        labeled = [(name, *next(loaders[name])) for name, _ in plan]
        unlabeled_batch = None
        if unlabeled:
            batch_images, _, indices = next(loaders["unlabeled"])
            unlabeled_batch = (batch_images, indices)
        values, diagnostics, info = update(
            student, teacher, discriminator, optimizer, scaler, autocast, labeled, unlabeled_batch, seed=args.seed,
            device=device, ema_alpha=args.ema_alpha, unsup_weight=args.unsup_loss_weight,
            domain_weight=args.domain_loss_weight, clip=args.clip_grad_norm, amp=args.amp, step=step)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        training_seconds += elapsed
        processed += views + (UNLABELED_PER_STEP if unlabeled else 0)
        step += 1
        metrics = validate(step)
        record = {"step": step, "loss": sum(values.values()), "losses": values, "lr": lr, **info, "seconds": elapsed,
                  "diagnostics": diagnostics, "validation": None if metrics is None else metrics["reliable_AP50_95"]}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        if step % args.save_every_updates == 0 or step == limit:
            atomic_checkpoint(run / "last.pt", {
                "schema": SCHEMA, "model_contract": MODEL_CONTRACT, "config": config,
                "model": teacher.state_dict(), "student": student.state_dict(),
                "discriminator": None if discriminator is None else discriminator.state_dict(),
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "global_step": step, "random_state": random_state(), "processed_images": processed,
                "training_seconds": training_seconds, "training_completed": step >= total, "trained_updates": step})
        if step % 25 == 0 or step == limit:
            print(f"step={step}/{total} loss={record['loss']:.4f} seconds={elapsed:.2f} {diagnostics}", flush=True)
    result = {"completed": step >= total, "smoke": args.smoke, "global_step": step, "total_updates": total,
              "processed_images": processed, "training_seconds": training_seconds,
              "training_images_per_second": processed / training_seconds if training_seconds else None,
              "seconds_per_update": training_seconds / step if step else None,
              "invocation_wall_seconds": time.perf_counter() - invocation_start,
              "peak_cuda_memory_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
              "last_checkpoint": str(run / "last.pt"), "kept_model": "last.pt['model'] (EMA teacher)",
              "test_labels_accessed": False, "target_unlabeled_labels_accessed": False}
    atomic_json(run / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--dataset-root", type=Path, default=Path("data/bdd100k_revised"))
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--stage", choices=STAGES, required=True)
    cli.add_argument("--domain", choices=DOMAINS, required=True)
    cli.add_argument("--budget", default="0", help="Labeled target images (0 = unsupervised)")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--source-checkpoint", type=Path)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--floor-updates", type=int, required=True, help="T; the run lasts max(T, 2N) updates")
    cli.add_argument("--ema-alpha", type=float, default=0.9996)
    cli.add_argument("--unsup-loss-weight", type=float, default=1.0)
    cli.add_argument("--domain-loss-weight", type=float, default=0.0, help="at-adapt only; required there")
    cli.add_argument("--pilot-lock", type=Path, help="pilot_lock.json whose sha256 is recorded in the run config")
    cli.add_argument("--lr", type=float, default=0.001)
    cli.add_argument("--warmup-updates", type=int, default=50)
    cli.add_argument("--momentum", type=float, default=0.9)
    cli.add_argument("--weight-decay", type=float, default=0.0005)
    cli.add_argument("--clip-grad-norm", type=float, default=10.0)
    cli.add_argument("--amp", action="store_true")
    cli.add_argument("--eval-every-updates", type=int, default=0, help="Pilot only: EMA teacher on the lighting-val subset")
    cli.add_argument("--limit-val", type=int, default=0, help="Smoke only")
    cli.add_argument("--save-every-updates", type=int, default=500)
    cli.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    cli.add_argument("--workers", type=int, default=0)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--limit-pool", type=int, default=0, help="Smoke only: cap source/unlabeled pools")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--stop-after-updates", type=int)
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if min(args.save_every_updates, args.threads, args.warmup_updates) < 1 or min(args.workers, args.limit_pool, args.eval_every_updates) < 0:
        cli.error("Invalid save/thread/warmup/worker/limit settings")
    if args.limit_val and not args.smoke:
        cli.error("--limit-val is smoke only")
    train(args)
