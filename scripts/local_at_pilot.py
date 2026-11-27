"""Local GPU: Adaptive Teacher pilot on lighting val only (direction 2, branch alt-2).

Runs `at-adapt`, lighting, seed 0, N in {0, 100} at one discriminator weight (0.1, the paper's value;
0.01 only as the pre-registered fallback when 0.1 is set aside for instability), 2,000 updates, EMA
teacher on the fixed 1,000-image lighting-val subset every 500 updates. `--micro` instead runs one
50-update check (N=100) that validates at steps 0 and 50. No test or weather/compound val image is
read. Re-running is safe: finished runs are skipped, an interrupted one resumes from last.pt. The
rule is applied afterwards by scripts/at_pilot_lock.py. Needs the user's GPU approval.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = {"floor_updates": 2000, "budgets": (0, 100), "eval_every_updates": 500, "weights": (0.1, 0.01)}
MICRO = {"floor_updates": 50, "budget": 100, "eval_every_updates": 50}


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def runs(weight: float, micro: bool) -> list[dict]:
    if micro:
        return [dict(name=f"micro_lighting_N{MICRO['budget']}_w{weight}", budget=MICRO["budget"], weight=weight,
                     floor=MICRO["floor_updates"], every=MICRO["eval_every_updates"])]
    return [dict(name=f"at-adapt_lighting_N{budget}_w{weight}", budget=budget, weight=weight,
                 floor=PILOT["floor_updates"], every=PILOT["eval_every_updates"]) for budget in PILOT["budgets"]]


def arguments(row: dict, folder: Path, dataset: Path, source: Path) -> list[str]:
    return [sys.executable, "scripts/train_at.py", "--dataset-root", str(dataset), "--output-dir", str(folder),
            "--stage", "at-adapt", "--domain", "lighting", "--budget", str(row["budget"]), "--seed", "0",
            "--source-checkpoint", str(source), "--floor-updates", str(row["floor"]),
            "--domain-loss-weight", str(row["weight"]), "--eval-every-updates", str(row["every"]),
            "--save-every-updates", "500", "--device", "cuda", "--amp", "--workers", "4", "--threads", "4"]


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--weight", type=float, default=0.1, choices=PILOT["weights"])
    cli.add_argument("--micro", action="store_true", help="50-update check before the pilot")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "bdd100k_revised")
    cli.add_argument("--source", type=Path, default=ROOT / "runs" / "local" / "source" / "source_seed0" / "best.pt")
    cli.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "local" / "at")
    args = cli.parse_args()
    pilot_dir, logs = args.output_dir / ("micro" if args.micro else "pilot"), args.output_dir / "logs"
    rows = runs(args.weight, args.micro)
    if args.dry_run:
        for row in rows:
            print(row["name"], " ".join(arguments(row, pilot_dir / row["name"], args.dataset_root, args.source)))
        return
    pilot_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    for row in rows:
        folder = pilot_dir / row["name"]
        result_path = folder / "result.json"
        if result_path.exists() and json.loads(result_path.read_text())["completed"]:
            continue
        if folder.exists() and not (folder / "last.pt").exists():
            shutil.rmtree(folder)
        command = arguments(row, folder, args.dataset_root, args.source)
        if (folder / "last.pt").exists():
            command += ["--resume", str(folder / "last.pt")]
        log(f"train {row['name']}")
        with (logs / f"{row['name']}.log").open("a", encoding="utf-8") as sink:
            code = subprocess.call(command, cwd=ROOT, stdout=sink, stderr=subprocess.STDOUT)
        if code:
            # A non-finite loss is a result of the rule (the weight is set aside), not a reason to retry.
            atomic = folder / "failed.json"
            folder.mkdir(parents=True, exist_ok=True)
            atomic.write_text(json.dumps({"exit_code": code, "log": str(logs / (row["name"] + ".log"))}))
            log(f"{row['name']} FAILED (exit {code}); recorded in {atomic}")
            continue
        (folder / "last.pt").unlink(missing_ok=True)  # the pilot keeps curves and logs only
        result = json.loads(result_path.read_text())
        log(f"{row['name']}: {result['seconds_per_update']:.3f} s/update, "
            f"peak {result['peak_cuda_memory_allocated_bytes'] / 2 ** 30:.2f} GiB")
    log("AT MICRO RUN COMPLETE" if args.micro else
        "AT PILOT COMPLETE: run scripts/at_pilot_lock.py runs/local/at/pilot --output runs/local/at/pilot_lock.json")


if __name__ == "__main__":
    main()
