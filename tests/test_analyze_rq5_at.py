"""Direction 2 analysis: rule G applied mechanically, and regression against the tracked ALDI++ tables."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_rq5_at as at  # noqa: E402

SCORED = ROOT / "runs" / "local"
TREES = ["--ft-scored", str(SCORED / "campaign" / "scored"), "--aldi-scored", str(SCORED / "rq5" / "scored"),
         "--aldi-revision-scored", str(SCORED / "revision" / "scored")]


def cell(gain=0.06, share=0.85, low=0.8, high=0.9, d=0.009, d_low=0.007, d_high=0.011, seeds=3, undefined=0):
    return {"seeds": seeds, "gain": gain, "share": share, "share_ci_low": low, "share_ci_high": high,
            "distill_part": d, "distill_part_ci_low": d_low, "distill_part_ci_high": d_high,
            "undefined_replicates": undefined, "replicates": 1000}


GOOD_CONTROL = {"estimate": 0.009, "ci_low": 0.007}
ALL = lambda value: {d: value for d in at.TARGETS}


class RuleTest(unittest.TestCase):
    def test_cell_status_first_match(self):
        self.assertEqual(at.cell_status(None), "missing")
        self.assertEqual(at.cell_status(cell(seeds=2)), "missing")
        self.assertEqual(at.cell_status(cell(gain=0.0)), "no advantage")
        self.assertEqual(at.cell_status(cell(gain=-0.02, share=1.2, low=1.1, high=1.3)), "no advantage")
        self.assertEqual(at.cell_status(cell(gain=0.004, share=None, low=None, high=None)), "undetermined")
        self.assertEqual(at.cell_status(cell(undefined=51)), "undetermined")
        self.assertEqual(at.cell_status(cell(undefined=50)), "supported")
        self.assertEqual(at.cell_status(cell(share=0.3, low=0.2, high=0.45)), "contradicted")
        self.assertEqual(at.cell_status(cell(share=0.55, low=0.45, high=0.65)), "inconclusive")
        self.assertEqual(at.cell_status(cell(share=0.45, low=0.4, high=0.55)), "inconclusive")

    def test_stream_label(self):
        self.assertEqual(at.stream_label(cell()), "adds")
        self.assertEqual(at.stream_label(cell(d=0.004, d_low=0.002, d_high=0.006)), "none")
        self.assertEqual(at.stream_label(cell(d=0.006, d_low=-0.001, d_high=0.012)), "none")
        self.assertEqual(at.stream_label(cell(d=-0.006, d_low=-0.009, d_high=-0.003)), "harms")
        self.assertEqual(at.stream_label(cell(d=-0.006, d_low=-0.012, d_high=0.001)), "none")

    def test_verdicts(self):
        good = ALL(GOOD_CONTROL)
        self.assertEqual(at.verdict(ALL(cell()), good)["verdict"], "REPLICATED")
        mixed = {**ALL(cell()), "weather": cell(share=0.3, low=0.2, high=0.45), "lighting": cell(gain=-0.01)}
        result = at.verdict(mixed, good)
        self.assertEqual((result["verdict"], result["shifts"]), ("NOT REPLICATED", ["weather"]))  # contradiction comes first
        self.assertEqual(at.verdict({**ALL(cell()), "lighting": cell(gain=-0.01)}, good)["verdict"], "NO ADVANTAGE")
        self.assertEqual(at.verdict({**ALL(cell()), "compound": cell(share=0.55, low=0.45, high=0.65)}, good)["verdict"], "NOT DETERMINED")
        self.assertEqual(at.verdict({"compound": cell(), "weather": cell()}, good)["verdict"], "NOT DETERMINED")

    def test_a_harmful_or_non_adapting_method_is_not_a_confirmation(self):
        harmful = cell(share=1.2, low=1.1, high=1.3, d=-0.01, d_low=-0.013, d_high=-0.007)
        result = at.verdict({**ALL(cell()), "lighting": harmful}, ALL(GOOD_CONTROL))
        self.assertEqual((result["verdict"], result["stream_harms"]), ("NOT A TEST", ["lighting"]))
        no_gain = {**ALL(GOOD_CONTROL), "weather": {"estimate": 0.002, "ci_low": -0.001}}
        result = at.verdict(ALL(cell()), no_gain)
        self.assertEqual((result["verdict"], result["positive_control_failed"]), ("NOT A TEST", ["weather"]))
        self.assertEqual(at.verdict(ALL(cell()), {})["verdict"], "NOT A TEST")  # no N = 0 runs: the control is not shown


def relabelled_tree(folder: Path) -> Path:
    """An 'AT' scored tree made of the ALDI++ runs with the stage renamed: the same numbers under the AT stage names."""
    tree = folder / "at_scored"
    for source, keep in ((SCORED / "rq5" / "scored", lambda run: run["budget"] in ("0", "10", "100") and run["domain"] != "source"),
                         (SCORED / "revision" / "scored", lambda run: run["stage"] == "replay" and run["budget"] in ("10", "100"))):
        for metrics_path in sorted(source.glob("*/*/metrics.json")):
            metrics = json.loads(metrics_path.read_text())
            if metrics["run"]["stage"] not in ("adapt", "replay") or not keep(metrics["run"]):
                continue
            metrics["run"]["stage"] = "at-" + metrics["run"]["stage"]
            target = tree / f"{source.parent.name}_{metrics_path.parent.parent.name}" / metrics_path.parent.name
            target.mkdir(parents=True)
            (target / "metrics.json").write_text(json.dumps(metrics))
            shutil.copy(metrics_path.parent / "bootstrap_class_ap.npy", target / "bootstrap_class_ap.npy")
    return tree


@unittest.skipUnless((SCORED / "rq5" / "scored").exists(), "tracked scored outputs not present")
class RegressionTest(unittest.TestCase):
    def test_aldi_rows_reproduce_the_tracked_table_and_a_relabelled_copy_replicates(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            summary = at.main(TREES + ["--at-scored", str(relabelled_tree(folder)), "--output-dir", str(folder / "out")])
            rows = list(csv.DictReader((folder / "out" / "methods_replay_share.csv").open()))
            tracked = {(r["domain"], r["budget"]): r for r in csv.DictReader((ROOT / "docs/results/rq5/rq5_replay_share.csv").open())}
            for row in rows:
                reference = tracked[(row["domain"], row["budget"])]
                for key in ("share", "share_ci_low", "share_ci_high", "distill_part", "gain"):
                    self.assertAlmostEqual(float(row[key]), float(reference[key]), places=12, msg=(row["method"], row["domain"], key))
            self.assertEqual(len(rows), 12)
            for method in ("ALDI++", "AT"):
                self.assertEqual({n: v["verdict"] for n, v in summary["methods"][method].items()}, {"10": "REPLICATED", "100": "REPLICATED"})
            cross = list(csv.DictReader((folder / "out" / "methods_cross.csv").open()))
            self.assertEqual(len(cross), 12)
            self.assertTrue(all(float(r["estimate"]) == 0.0 and r["differs"] == "False" for r in cross))
            with self.assertRaises(FileExistsError):
                at.main(TREES + ["--output-dir", str(folder / "out")])

    def test_refuses_a_foreign_stage_in_the_at_tree(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaises(ValueError):
                at.main(TREES + ["--at-scored", str(SCORED / "rq5" / "scored"), "--output-dir", str(Path(name) / "out")])


if __name__ == "__main__":
    unittest.main()
