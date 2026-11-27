"""Local GPU: the Adaptive Teacher grid (direction 2, branch alt-2; .agent/DECISIONS.md 2026-11-28).

Blocks, in launch order: A (N=100) and B (N=10): at-adapt and at-replay, 3 shifts, seeds 0/1/2;
C (N=0): at-adapt seeds 0/1 per shift and one source-only at-replay; N (optional, descriptive):
at-noalign, seed 0, N in {10, 100}. The discriminator weight comes from runs/local/at/pilot_lock.json
and the driver refuses without a lock. Per run: skip if the final-test predictions exist, resume an
interrupted run from last.pt, predict with the EMA teacher (no labels opened), drop the checkpoint.
A run that raises a non-finite loss is recorded in failed.json and not retried. Re-running is safe.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("compound", "weather", "lighting")
FLOOR_UPDATES, EMA_ALPHA, SEEDS = 2000, 0.9996, (0, 1, 2)
BLOCKS = ("A", "B", "C", "N")
DEFAULT_BLOCKS = ("A", "B", "C")


def rows(blocks: tuple[str, ...] = DEFAULT_BLOCKS) -> list[dict]:
    out = []
    for block, budget in (("A", 100), ("B", 10)):
        if block in blocks:
            out += [dict(block=block, stage=stage, domain=domain, budget=budget, seed=seed)
                    for domain in TARGETS for stage in ("at-adapt", "at-replay") for seed in SEEDS]
    if "C" in blocks:
        out += [dict(block="C", stage="at-adapt", domain=domain, budget=0, seed=seed) for domain in TARGETS for seed in (0, 1)]
        out.append(dict(block="C", stage="at-replay", domain="source", budget=0, seed=0))
    if "N" in blocks:
        out += [dict(block="N", stage="at-noalign", domain=domain, budget=budget, seed=0)
                for budget in (100, 10) for domain in TARGETS]
    for row in out:
        row["run_id"] = f"{row['stage']}_{row['domain']}_N{row['budget']}_s{row['seed']}"
    if len({row["run_id"] for row in out}) != len(out):
        raise ValueError("Duplicate run ids")
    return out


def train_arguments(row: dict, weight: float, lock: Path, dataset: Path, output: Path, source: Path) -> list[str]:
    arguments = ["--dataset-root", str(dataset), "--output-dir", str(output), "--stage", row["stage"],
                 "--domain", row["domain"], "--budget", str(row["budget"]), "--seed", str(row["seed"]),
                 "--source-checkpoint", str(source), "--floor-updates", str(FLOOR_UPDATES), "--ema-alpha", str(EMA_ALPHA),
                 "--pilot-lock", str(lock), "--save-every-updates", "500", "--workers", "4", "--threads", "4", "--amp",
                 "--device", "cuda"]
    return arguments + (["--domain-loss-weight", str(weight)] if row["stage"] == "at-adapt" else [])


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def run(arguments: list[str], log_path: Path) -> int:
    with log_path.open("a", encoding="utf-8") as sink:
        return subprocess.call(arguments, cwd=ROOT, stdout=sink, stderr=subprocess.STDOUT)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--blocks", nargs="+", choices=BLOCKS, default=list(DEFAULT_BLOCKS))
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "bdd100k_revised")
    cli.add_argument("--source", type=Path, default=ROOT / "runs" / "local" / "source" / "source_seed0" / "best.pt")
    cli.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "local" / "at")
    args = cli.parse_args()
    plan = rows(tuple(args.blocks))
    lock_path = args.output_dir / "pilot_lock.json"
    weight = json.loads(lock_path.read_text())["domain_loss_weight"] if lock_path.exists() else None
    if args.dry_run:
        for row in plan:
            print(row["block"], row["run_id"])
        print(f"{len(plan)} runs; locked weight: {weight}")
        return
    if weight is None:
        raise ValueError(f"No locked discriminator weight in {lock_path}: the pilot rule did not allow a grid")
    grid, logs = args.output_dir / "grid", args.output_dir / "logs"
    grid.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    guard = (args.output_dir / "driver.lock").open("w")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    python = sys.executable
    summary_path = args.output_dir / "grid_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"runs": {}, "failed": {}}
    log(f"AT grid: {len(plan)} runs, blocks {args.blocks}, discriminator weight {weight}")
    for index, row in enumerate(plan, 1):
        run_id, folder = row["run_id"], grid / row["run_id"]
        predictions, train_dir = folder / "predictions", folder / "train"
        if (predictions / "prediction_manifest.json").exists() or (folder / "failed.json").exists():
            continue
        shutil.rmtree(predictions, ignore_errors=True)
        log(f"[{index}/{len(plan)}] {run_id}")
        if train_dir.exists() and not (train_dir / "last.pt").exists():
            shutil.rmtree(train_dir)
        result_path = train_dir / "result.json"
        done = result_path.exists() and json.loads(result_path.read_text()).get("completed") and (train_dir / "last.pt").exists()
        if not done:
            arguments = [python, "scripts/train_at.py"] + train_arguments(row, weight, lock_path, args.dataset_root, train_dir, args.source)
            if (train_dir / "last.pt").exists():
                arguments += ["--resume", str(train_dir / "last.pt")]
            train_log = logs / f"{run_id}_train.log"
            code = run(arguments, train_log)
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            if code or not result.get("completed"):
                if "FloatingPointError" in train_log.read_text(encoding="utf-8", errors="replace"):
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "failed.json").write_text(json.dumps({"reason": "non-finite loss", "log": str(train_log)}))
                    summary["failed"][run_id] = "non-finite loss"
                    summary_path.write_text(json.dumps(summary, indent=2))
                    log(f"{run_id}: non-finite loss, recorded and not retried")
                    continue
                raise RuntimeError(f"{run_id} failed (exit {code}); see {train_log}")
        result = json.loads(result_path.read_text())
        if result["global_step"] != FLOOR_UPDATES:
            raise RuntimeError(f"{run_id}: {result['global_step']} updates, expected {FLOOR_UPDATES}")
        code = run([python, "scripts/predict_frcnn.py", "--dataset-root", str(args.dataset_root), "--checkpoint", str(train_dir / "last.pt"),
                    "--output-dir", str(predictions), "--device", "cuda", "--amp", "--batch-size", "4", "--workers", "4"],
                   logs / f"{run_id}_predict.log")
        if code:
            raise RuntimeError(f"{run_id}: prediction failed (exit {code}); see logs/{run_id}_predict.log")
        (train_dir / "last.pt").unlink()
        summary["runs"][run_id] = {"updates": result["global_step"], "seconds_per_update": result["seconds_per_update"]}
        log(f"{run_id}: {json.dumps(summary['runs'][run_id])}")
        summary_path.write_text(json.dumps(summary, indent=2))
    log("AT GRID COMPLETE")


if __name__ == "__main__":
    main()
