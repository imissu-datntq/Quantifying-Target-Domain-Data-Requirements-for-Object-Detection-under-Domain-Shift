"""Pre-freeze checklist for the Adaptive Teacher grid (DECISIONS 2026-11-28; checklist F), read-only.

Each item is checked from the runs' own files under runs/local/at. Prints one line per item and
exits non-zero if any fails. Opens no label file and writes nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from local_at_grid import FLOOR_UPDATES, rows  # noqa: E402
from prepare_revised_bdd100k import sha256  # noqa: E402


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "local" / "at")
    cli.add_argument("--blocks", nargs="+", default=["A", "B", "C", "N"])
    cli.add_argument("--aldi-grid", type=Path, default=ROOT / "runs" / "local" / "rq5" / "grid")
    args = cli.parse_args()
    out, plan = args.output_dir, rows(tuple(args.blocks))
    lock_path = out / "pilot_lock.json"
    lock = json.loads(lock_path.read_text())
    failed = {r["run_id"] for r in plan if (out / "grid" / r["run_id"] / "failed.json").exists()}
    expected = [r for r in plan if r["run_id"] not in failed]
    results, hashes, checkpoints, identities = [], set(), set(), set()

    def item(name: str, ok: bool, detail: str = "") -> None:
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")

    manifests = sorted((out / "grid").glob("*/predictions/prediction_manifest.json"))
    item("1 manifest count", len(manifests) == len(expected), f"{len(manifests)} of {len(expected)} (failed runs: {sorted(failed)})")
    item("1 chain log complete", "AT GRID COMPLETE" in (out / "chain.log").read_text(), "")
    item("1 no manifest under pilot or micro", not list(out.glob("pilot/**/prediction_manifest.json")) and not list(out.glob("micro/**/prediction_manifest.json")))
    bad = []
    reference_predict = None
    for row in expected:
        folder = out / "grid" / row["run_id"]
        try:
            manifest = json.loads((folder / "predictions" / "prediction_manifest.json").read_text())
            config = json.loads((folder / "train" / "config.json").read_text())
            selected = json.loads((folder / "train" / "selected_images.json").read_text())
            run = manifest["run"]
            ok = (run["completed"] and run["global_step"] == run["total_updates"] == FLOOR_UPDATES and manifest["test_labels_accessed"] is False
                  and (run["stage"], run["domain"], int(run["budget"]), run["seed"]) == (row["stage"], row["domain"], row["budget"], row["seed"])
                  and config["ema_alpha"] == 0.9996 and config["eval_every_updates"] == 0 and config["val_images"] == 0
                  and not config["smoke"] and config["limit_pool"] == 0 and config["pilot_lock_sha256"] == sha256(lock_path)
                  and (config["domain_loss_weight"] == lock["domain_loss_weight"] if row["stage"] == "at-adapt" else config["domain_loss_weight"] is None)
                  and (config["unsup_loss_weight"] == 1.0 if row["stage"] != "at-replay" else selected["unlabeled_target"] == [])
                  and all(sha256(folder / "predictions" / f["file"]) == f["sha256"] for f in manifest["files"].values())
                  and not (folder / "train" / "last.pt").exists())
            aldi = args.aldi_grid / f"{row['stage'].replace('at-adapt', 'adapt').replace('at-replay', 'replay').replace('at-noalign', 'adapt')}_{row['domain']}_N{row['budget']}_s{row['seed']}" / "train"
            if (aldi / "selected_images.json").exists() and row["budget"]:
                ok = ok and json.loads((aldi / "selected_images.json").read_text())["labeled_target"] == selected["labeled_target"]
            if row["stage"] != "at-replay" and (aldi / "training.jsonl").exists():
                first = lambda p: json.loads(p.read_text().splitlines()[0])["diagnostics"]["pseudo_boxes"]
                ok = ok and first(aldi / "training.jsonl") == first(folder / "train" / "training.jsonl")
            hashes.add(json.dumps(config["implementation_sha256"], sort_keys=True))
            checkpoints.add(manifest["checkpoint_sha256"])
            identities.add((run["stage"], run["domain"], run["budget"], run["seed"]))
            reference_predict = reference_predict or manifest["implementation_sha256"]
            ok = ok and manifest["implementation_sha256"] == reference_predict
        except (FileNotFoundError, KeyError, IndexError) as error:
            ok = False
            print(f"      {row['run_id']}: {type(error).__name__} {error}")
        if not ok:
            bad.append(row["run_id"])
    item("2-3-5-6 per-run checks (identity, updates, config, lock, hashes of files, pairing, no last.pt)", not bad, f"bad: {bad}" if bad else "")
    item("2 distinct checkpoints and identities", len(checkpoints) == len(identities) == len(expected))
    pilot = {json.dumps(json.loads(p.read_text())["implementation_sha256"], sort_keys=True) for p in out.glob("pilot/*/config.json")}
    item("4 one implementation hash set over grid and pilot", len(hashes | pilot) == 1, f"{len(hashes | pilot)} sets")
    aldi_manifest = next(args.aldi_grid.glob("*/predictions/prediction_manifest.json"), None)
    item("4 prediction code equals the ALDI++ grid's", aldi_manifest is not None and
         json.loads(aldi_manifest.read_text())["implementation_sha256"] == reference_predict)
    current = {f"{p.parent.name}/{p.name}": sha256(p) for d in ("bdd_at", "bdd_adapt", "bdd_pipeline") for p in sorted((ROOT / "scripts" / d).glob("*.py"))}
    recorded = json.loads(next(iter(hashes))) if hashes else {}
    item("4 working tree equals the recorded hashes", all(recorded.get(k) == v for k, v in current.items()))
    print("ALL PASS" if all(results) else "CHECKLIST FAILED")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
