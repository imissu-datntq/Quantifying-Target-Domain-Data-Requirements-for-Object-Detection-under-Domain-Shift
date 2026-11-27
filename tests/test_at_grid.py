"""Direction 2: the Adaptive Teacher grid driver and the pilot lock rule (no GPU, synthetic pilot folders)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import at_pilot_lock as lock_rule  # noqa: E402
import local_at_grid as grid  # noqa: E402
import local_at_pilot as pilot  # noqa: E402
from bdd_at.train import parser  # noqa: E402


class GridTest(unittest.TestCase):
    def test_block_counts_and_order(self):
        rows = grid.rows(("A", "B", "C", "N"))
        self.assertEqual(Counter(r["block"] for r in rows), {"A": 18, "B": 18, "C": 7, "N": 6})
        self.assertEqual([r["block"] for r in rows], ["A"] * 18 + ["B"] * 18 + ["C"] * 7 + ["N"] * 6)
        self.assertEqual(len(grid.rows()), 43)

    def test_three_seeds_in_both_arms_at_headline_budgets(self):
        rows = grid.rows()
        for budget in (10, 100):
            for domain in grid.TARGETS:
                for stage in ("at-adapt", "at-replay"):
                    seeds = sorted(r["seed"] for r in rows if (r["stage"], r["domain"], r["budget"]) == (stage, domain, budget))
                    self.assertEqual(seeds, [0, 1, 2])

    def test_n0_block(self):
        block = [r for r in grid.rows() if r["block"] == "C"]
        adapt = [r for r in block if r["stage"] == "at-adapt"]
        self.assertEqual(sorted((r["domain"], r["seed"]) for r in adapt), sorted((d, s) for d in grid.TARGETS for s in (0, 1)))
        self.assertEqual([(r["stage"], r["domain"], r["budget"], r["seed"]) for r in block if r["stage"] != "at-adapt"],
                         [("at-replay", "source", 0, 0)])

    def test_run_ids_unique_and_stages_distinct_from_aldi(self):
        rows = grid.rows(("A", "B", "C", "N"))
        self.assertEqual(len({r["run_id"] for r in rows}), len(rows))
        self.assertFalse({r["stage"] for r in rows} & {"adapt", "replay"})
        self.assertEqual(len({(r["stage"], r["domain"], r["budget"], r["seed"]) for r in rows}), len(rows))

    def test_train_arguments_parse_with_the_trainer_parser(self):
        for row in grid.rows(("A", "B", "C", "N")):
            args = parser().parse_args(grid.train_arguments(row, 0.1, Path("lock.json"), Path("d"), Path("o"), Path("s.pt")))
            self.assertEqual((args.stage, args.domain, int(args.budget), args.seed), (row["stage"], row["domain"], row["budget"], row["seed"]))
            self.assertEqual((args.floor_updates, args.ema_alpha, args.lr, args.warmup_updates, args.amp), (2000, 0.9996, 0.001, 50, True))
            self.assertEqual(args.domain_loss_weight, 0.1 if row["stage"] == "at-adapt" else 0.0)
            self.assertEqual(args.eval_every_updates, 0)

    def test_pilot_runs(self):
        rows = pilot.runs(0.1, micro=False)
        self.assertEqual([(r["budget"], r["weight"], r["floor"], r["every"]) for r in rows], [(0, 0.1, 2000, 500), (100, 0.1, 2000, 500)])
        command = pilot.arguments(rows[0], Path("f"), Path("d"), Path("s.pt"))
        args = parser().parse_args(command[2:])
        self.assertEqual((args.stage, args.domain, args.seed, args.eval_every_updates), ("at-adapt", "lighting", 0, 500))


def write_run(pilot_dir: Path, budget: int, weight: float, *, step0=0.2497, at_t=0.2560, first_boxes=21, skipped=0,
              d_loss=1.2, accuracy=0.7, failed=False) -> None:
    folder = pilot_dir / f"at-adapt_lighting_N{budget}_w{weight}"
    folder.mkdir(parents=True)
    if failed:
        (folder / "failed.json").write_text("{}")
        return
    for step, value in ((0, step0), (500, step0), (1000, step0), (1500, at_t), (2000, at_t)):
        (folder / f"validation_step_{step}.json").write_text(json.dumps({"step": step, "reliable_AP50_95": value}))
    records = [{"step": s, "amp_step_skipped": 50 < s <= 50 + skipped, "grad_norm": 9.0,
                "losses": {"loss_D_src": d_loss / 2, "loss_D_tgt": d_loss / 2},
                "diagnostics": {"pseudo_boxes": first_boxes if s == 1 else 24, "D_accuracy_src": accuracy, "D_accuracy_tgt": accuracy}}
               for s in range(1, 2001)]
    (folder / "training.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    (folder / "result.json").write_text(json.dumps({"completed": True, "global_step": 2000, "seconds_per_update": 1.08,
                                                    "peak_cuda_memory_allocated_bytes": 5 * 2 ** 30}))
    (folder / "config.json").write_text(json.dumps({"clip_grad_norm": 10.0, "implementation_sha256": {}, "domain_loss_weight": weight}))


class LockTest(unittest.TestCase):
    def lock(self, build) -> dict:
        with tempfile.TemporaryDirectory() as folder:
            build(Path(folder))
            return lock_rule.lock(Path(folder))

    def test_locks_the_paper_value_when_stable(self):
        report = self.lock(lambda d: [write_run(d, n, 0.1) for n in (0, 100)])
        self.assertEqual(report["domain_loss_weight"], 0.1)
        self.assertEqual(report["weights"]["0.1"]["runs"]["0"]["liveness"]["class"], "contested")

    def test_no_selection_on_validation_map(self):
        def build(d):
            for n in (0, 100):
                write_run(d, n, 0.1, at_t=0.2500)
                write_run(d, n, 0.01, at_t=0.2700)  # better on val, must not be chosen
        self.assertEqual(self.lock(build)["domain_loss_weight"], 0.1)

    def test_n0_degradation_stops_without_fallback(self):
        def build(d):
            write_run(d, 0, 0.1, at_t=0.2497 - 0.0051)
            write_run(d, 100, 0.1)
        report = self.lock(build)
        self.assertIsNone(report["domain_loss_weight"])
        self.assertIn("NO GRID", report["status"])
        self.assertNotIn("fallback", report["status"])

    def test_degradation_within_delta_is_allowed(self):
        def build(d):
            write_run(d, 0, 0.1, at_t=0.2497 - 0.0049)
            write_run(d, 100, 0.1)
        self.assertEqual(self.lock(build)["domain_loss_weight"], 0.1)

    def test_instability_asks_for_the_fallback_then_locks_it(self):
        def unstable(d):
            write_run(d, 0, 0.1, failed=True)
            write_run(d, 100, 0.1)
        report = self.lock(unstable)
        self.assertIsNone(report["domain_loss_weight"])
        self.assertIn("run the fallback pilot", report["status"])

        def with_fallback(d):
            unstable(d)
            for n in (0, 100):
                write_run(d, n, 0.01)
        self.assertEqual(self.lock(with_fallback)["domain_loss_weight"], 0.01)

    def test_skipped_updates_set_a_weight_aside(self):
        def build(d):
            write_run(d, 0, 0.1, skipped=25)  # 25 of 1,950 > 1%
            write_run(d, 100, 0.1)
        self.assertIn("run the fallback pilot", self.lock(build)["status"])

    def test_both_set_aside_means_no_grid(self):
        def build(d):
            for weight in (0.1, 0.01):
                write_run(d, 0, weight, failed=True)
                write_run(d, 100, weight)
        report = self.lock(build)
        self.assertIsNone(report["domain_loss_weight"])
        self.assertIn("NO GRID", report["status"])

    def test_port_defect_blocks_the_lock(self):
        for kwargs in ({"step0": 0.2520, "at_t": 0.2580}, {"first_boxes": 20}):
            def build(d, kwargs=kwargs):
                write_run(d, 0, 0.1, **kwargs)
                write_run(d, 100, 0.1)
            report = self.lock(build)
            self.assertIsNone(report["domain_loss_weight"])
            self.assertIn("PORT DEFECT", report["status"])

    def test_liveness_classes(self):
        untrained = self.lock(lambda d: [write_run(d, n, 0.1, d_loss=1.38, accuracy=0.5) for n in (0, 100)])
        wins = self.lock(lambda d: [write_run(d, n, 0.1, d_loss=0.2, accuracy=0.99) for n in (0, 100)])
        self.assertEqual(untrained["weights"]["0.1"]["runs"]["0"]["liveness"]["class"], "untrained")
        self.assertEqual(wins["weights"]["0.1"]["runs"]["0"]["liveness"]["class"], "discriminator wins")

    def test_nothing_run_yet(self):
        self.assertIn("has not been run", self.lock(lambda d: None)["status"])


if __name__ == "__main__":
    unittest.main()
