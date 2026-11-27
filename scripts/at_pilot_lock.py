"""Apply the pre-registered Adaptive Teacher pilot rule (.agent/DECISIONS.md, 2026-11-28) mechanically.

Input: runs/local/at/pilot with at-adapt_lighting_N{0,100}_w{weight} folders. CPU, read-only unless
--output is given. The discriminator weight is 0.1 unless both 0.1 runs exist and the weight is set
aside; then 0.01 if its runs exist and it is not set aside; otherwise there is no lock.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DELTA = 0.005
STEP0_REFERENCE, STEP0_TOLERANCE = 0.2497, 0.001   # ALDI++ pilot step-0 value: same source model, same path
FIRST_UPDATE_PSEUDO_BOXES = 21                      # lighting, seed 0: fixed by the source model and the stream
MAX_SKIPPED_FRACTION, SKIP_COUNT_FROM = 0.01, 50
T, BUDGETS, WEIGHTS = 2000, (0, 100), (0.1, 0.01)
UNTRAINED_ABOVE, WINS_BELOW, WINS_ACCURACY = 1.336, 1.0, 0.9


def curve(folder: Path) -> dict[int, float]:
    points = {}
    for path in folder.glob("validation_step_*.json"):
        metrics = json.loads(path.read_text())
        points[int(metrics["step"])] = metrics["reliable_AP50_95"]
    return dict(sorted(points.items()))


def liveness(records: list[dict]) -> dict:
    """untrained / discriminator wins / contested, from L_D^src + L_D^tgt and the location accuracy."""
    sums = [r["losses"]["loss_D_src"] + r["losses"]["loss_D_tgt"] for r in records]
    windows = [sum(sums[i:i + 100]) / 100 for i in range(0, len(sums) - 99, 100)]
    late = [r for r in records if r["step"] > T - 500]
    late_loss = sum(r["losses"]["loss_D_src"] + r["losses"]["loss_D_tgt"] for r in late) / len(late)
    accuracy = sum((r["diagnostics"]["D_accuracy_src"] + r["diagnostics"]["D_accuracy_tgt"]) / 2 for r in late) / len(late)
    label = ("untrained" if min(windows) > UNTRAINED_ABOVE else
             "discriminator wins" if late_loss < WINS_BELOW and accuracy > WINS_ACCURACY else "contested")
    return {"class": label, "min_100_update_mean": min(windows), "mean_last_500": late_loss, "balanced_accuracy_last_500": accuracy}


def run_report(folder: Path) -> dict:
    if (folder / "failed.json").exists() or not (folder / "result.json").exists():
        return {"present": folder.exists(), "failed": (folder / "failed.json").exists(), "completed": False}
    records = [json.loads(line) for line in (folder / "training.jsonl").read_text().splitlines()]
    result, config, points = json.loads((folder / "result.json").read_text()), json.loads((folder / "config.json").read_text()), curve(folder)
    skipped = sum(r["amp_step_skipped"] for r in records if r["step"] > SKIP_COUNT_FROM) / max(1, len(records) - SKIP_COUNT_FROM)
    boxes = [r["diagnostics"]["pseudo_boxes"] for r in records]
    clipped = sum((r["grad_norm"] or 0) > config["clip_grad_norm"] for r in records) / len(records)
    return {"present": True, "failed": False, "completed": bool(result["completed"]) and result["global_step"] == T,
            "curve": points, "step0": points.get(0), "at_T": points.get(T), "skipped_fraction_after_50": skipped,
            "first_update_pseudo_boxes": boxes[0], "mean_pseudo_boxes_per_image": sum(boxes) / len(boxes) / 2,
            "clipped_fraction": clipped, "seconds_per_update": result["seconds_per_update"],
            "peak_cuda_memory_gib": result["peak_cuda_memory_allocated_bytes"] / 2 ** 30, "liveness": liveness(records),
            "port_checks": {"step0_matches_reference": points.get(0) is not None and abs(points[0] - STEP0_REFERENCE) <= STEP0_TOLERANCE,
                            "first_update_pseudo_boxes_match": boxes[0] == FIRST_UPDATE_PSEUDO_BOXES},
            "implementation_sha256": config["implementation_sha256"], "domain_loss_weight": config["domain_loss_weight"]}


def weight_report(pilot: Path, weight: float) -> dict:
    runs = {budget: run_report(pilot / f"at-adapt_lighting_N{budget}_w{weight}") for budget in BUDGETS}
    started = all(r["present"] for r in runs.values())
    reasons = []
    for budget, r in runs.items():
        if r["failed"]:
            reasons.append(f"N={budget}: non-finite loss or crash recorded")
        elif r["completed"] and r["skipped_fraction_after_50"] > MAX_SKIPPED_FRACTION:
            reasons.append(f"N={budget}: {r['skipped_fraction_after_50']:.3%} of updates skipped after update 50")
    unstable = bool(reasons)
    zero = runs[0]
    degraded = bool(zero["completed"] and zero["at_T"] < zero["step0"] - DELTA)
    if degraded:
        reasons.append(f"N=0 teacher at {T} is {zero['step0'] - zero['at_T']:.4f} below its step-0 value")
    complete = all(r["completed"] for r in runs.values())
    port_ok = complete and all(all(r["port_checks"].values()) for r in runs.values())
    return {"weight": weight, "runs": {str(k): v for k, v in runs.items()}, "started": started, "complete": complete,
            "unstable": unstable, "n0_degraded": degraded, "port_checks_passed": port_ok, "set_aside_reasons": reasons}


def lock(pilot: Path) -> dict:
    reports = {str(w): weight_report(pilot, w) for w in WEIGHTS}
    first, second = reports["0.1"], reports["0.01"]
    chosen, status = None, None
    if not first["started"]:
        status = "pilot at 0.1 has not been run"
    elif first["complete"] and not first["port_checks_passed"]:
        status = "PORT DEFECT at 0.1: fix with a failing test first, repeat the pilot, record it in DECISIONS.md"
    elif first["complete"] and not first["unstable"] and not first["n0_degraded"]:
        chosen, status = 0.1, "locked at 0.1"
    elif first["unstable"]:
        if not second["started"]:
            status = "0.1 set aside for instability: run the fallback pilot with --weight 0.01"
        elif second["complete"] and not second["port_checks_passed"]:
            status = "PORT DEFECT at 0.01"
        elif second["complete"] and not second["unstable"] and not second["n0_degraded"]:
            chosen, status = 0.01, "locked at 0.01 (0.1 set aside for instability)"
        elif second["complete"] or second["unstable"]:
            status = "NO GRID: both weights set aside"
        else:
            status = "fallback pilot at 0.01 incomplete"
    elif first["n0_degraded"]:
        status = "NO GRID: under this protocol Adaptive Teacher lowers lighting-val mAP at N = 0 at weight 0.1 (stop and report)"
    else:
        status = "pilot at 0.1 incomplete"
    return {"rule": ".agent/DECISIONS.md 2026-11-28", "domain_loss_weight": chosen, "status": status, "delta": DELTA,
            "floor_updates": T, "ema_alpha": 0.9996, "weights": reports}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot_dir", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = lock(args.pilot_dir)
    text = json.dumps(report, indent=2)
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"{args.output} exists: a lock is written once")
        args.output.write_text(text)
        print(f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    print(json.dumps({k: report[k] for k in ("domain_loss_weight", "status")}, indent=2))


if __name__ == "__main__":
    main()
