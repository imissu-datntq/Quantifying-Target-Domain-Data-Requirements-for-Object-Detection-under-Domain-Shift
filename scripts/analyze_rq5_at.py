"""Direction 2 (branch alt-2): the control-arm decomposition for Adaptive Teacher, next to ALDI++.

Applies rule G of .agent/DECISIONS.md (2026-11-28) mechanically. For each method, shift and headline
budget N in {10, 100}: gain = adapt - FT, d = adapt - replay, share = (replay - FT) / gain, from
analyze_rq5.replay_share with the same per-row generators as analyze_rq5.py (so the ALDI++ rows equal
rq5_replay_share.csv). Cell status, stream label, the positive control at N = 0 and the verdict per
budget follow the rule text; nothing is selected or pooled. analyze_rq5.py is imported, not edited.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_campaign import load, write_csv
from analyze_rq5 import (DELTA, HEADLINE_BUDGETS, MAX_UNDEFINED_FRACTION, TARGETS, arm_runs, headline_check,
                         merge_replay_seeds, paired_delta, quotable, replay_share, row_rng, select, shared_resamples,
                         split_revision)
from bdd_pipeline.campaign import MATCHED_POOL
from bdd_pipeline.recovery import paired_difference

METHODS = {"ALDI++": ("adapt", "replay"), "AT": ("at-adapt", "at-replay")}
AT_STAGES = {"at-adapt", "at-replay", "at-noalign"}
SEEDS_REQUIRED = 3
RULE = ("DECISIONS 2026-11-28, rule G. Cell status, first match: missing (< 3 common seeds); no advantage (gain <= 0); "
        "undetermined (0 < gain < 0.005 or > 5% undefined replicates); supported (share > 0.5, lower 95% bound > 0.5); "
        "contradicted (upper bound < 0.5); inconclusive. Stream label from d = adapt - replay: adds (d >= 0.005, lower "
        "bound > 0); harms (d <= -0.005, upper bound < 0); none. Positive control: adapt(0) - source model >= 0.005 "
        "with lower bound > 0. Verdict per budget, first match: NOT REPLICATED (a shift contradicted); NO ADVANTAGE; "
        "NOT DETERMINED; NOT A TEST (all supported but a shift has 'harms' or fails the positive control); REPLICATED. "
        "share > 0.5 is the same as d < replay - FT.")
INDEPENDENCE = ("The two control arms differ only by the un-augmented view of the labeled images; the second method "
                "replicates the decomposition with a different unlabeled-stream mechanism, not with an independent control.")


def cell_status(row: dict | None) -> str:
    if row is None or row["seeds"] < SEEDS_REQUIRED:
        return "missing"
    if row["gain"] <= 0:
        return "no advantage"
    if row["gain"] < DELTA or row["undefined_replicates"] > MAX_UNDEFINED_FRACTION * row["replicates"]:
        return "undetermined"
    if row["share"] > 0.5 and row["share_ci_low"] > 0.5:
        return "supported"
    if row["share_ci_high"] < 0.5:
        return "contradicted"
    return "inconclusive"


def stream_label(row: dict) -> str:
    if row["distill_part"] >= DELTA and row["distill_part_ci_low"] > 0:
        return "adds"
    if row["distill_part"] <= -DELTA and row["distill_part_ci_high"] < 0:
        return "harms"
    return "none"


def adapts(control: dict | None) -> bool:
    return control is not None and control["estimate"] >= DELTA and control["ci_low"] > 0


def verdict(cells: dict[str, dict | None], controls: dict[str, dict | None]) -> dict:
    """Rule G4 at one budget. cells: shift -> share row (with status, stream); controls: shift -> N=0 control."""
    status = {d: cell_status(cells.get(d)) for d in TARGETS}
    by = lambda *names: [d for d in TARGETS if status[d] in names]
    harms = [d for d in TARGETS if status[d] == "supported" and stream_label(cells[d]) == "harms"]
    no_control = [d for d in TARGETS if not adapts(controls.get(d))]
    if by("contradicted"):
        name, shifts = "NOT REPLICATED", by("contradicted")
    elif by("no advantage"):
        name, shifts = "NO ADVANTAGE", by("no advantage")
    elif by("missing", "undetermined", "inconclusive"):
        name, shifts = "NOT DETERMINED", by("missing", "undetermined", "inconclusive")
    elif harms or no_control:
        name, shifts = "NOT A TEST", sorted(set(harms) | set(no_control), key=TARGETS.index)
    else:
        name, shifts = "REPLICATED", list(TARGETS)
    return {"verdict": name, "shifts": shifts, "status": status, "stream_harms": harms,
            "positive_control_failed": no_control}


def method_arms(entries: list[dict], stages: tuple[str, str], domain: str) -> tuple[dict, dict]:
    adapt = arm_runs(entries, stages[0], domain, domain)
    replay = arm_runs(entries, stages[1], domain, domain)
    return adapt, replay


def main(argv: list[str] | None = None) -> dict:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--ft-scored", type=Path, required=True, help="campaign scored tree (source model and FT)")
    cli.add_argument("--aldi-scored", type=Path, required=True, help="RQ5 grid scored tree (ALDI++)")
    cli.add_argument("--aldi-revision-scored", type=Path, required=True, help="revision scored tree (ALDI++ replay seeds 1/2)")
    cli.add_argument("--at-scored", type=Path, help="Adaptive Teacher scored tree; without it only the ALDI++ rows are written")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=0)
    args = cli.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {args.output_dir}")
    trees = [args.ft_scored, args.aldi_scored, args.aldi_revision_scored] + ([args.at_scored] if args.at_scored else [])
    resamples = shared_resamples([json.loads(path.read_text(encoding="utf-8")) for tree in trees
                                  for path in sorted(tree.glob("*/*/metrics.json"))])
    ft_entries, aldi_entries = load(args.ft_scored), load(args.aldi_scored)
    aldi_extra = split_revision(load(args.aldi_revision_scored))["replay_seeds"]
    at_entries = load(args.at_scored) if args.at_scored else []
    foreign = sorted({e["run"]["stage"] for e in at_entries} - AT_STAGES)
    if foreign or any(e["run"]["stage"] in AT_STAGES for e in aldi_entries + ft_entries):
        raise ValueError(f"Stages in the wrong tree: {foreign or 'AT stage in an ALDI++/FT tree'}")
    source_model = {e["domain"]: e for e in ft_entries if e["run"]["stage"] == "source"}
    shares, shares_vs_source, controls, cross, noalign, cells = [], [], [], [], [], {}
    control_of = {name: {} for name in METHODS}
    for index, domain in enumerate(TARGETS):
        zero = source_model[domain]
        ft = {int(b): runs for b, runs in select(ft_entries, "fine-tune", domain, domain).items()
              if b != "full" and int(b) != MATCHED_POOL}
        arms = {}
        adapt, replay = method_arms(aldi_entries, METHODS["ALDI++"], domain)
        arms["ALDI++"] = (adapt, merge_replay_seeds(replay, arm_runs(aldi_extra, "replay", domain, domain)))
        if at_entries:
            arms["AT"] = method_arms(at_entries, METHODS["AT"], domain)
        for name, (adapt, replay) in arms.items():
            control = paired_delta(adapt.get(0, {}), {}, "reliable", row_rng(args.seed + 20, index, list(METHODS).index(name)), zero=zero)
            control_of[name][domain] = control
            if control is not None:
                controls.append({"method": name, "domain": domain, "seeds": control["seeds"], "adapt_N0_minus_source": control["estimate"],
                                 "ci_low": control["ci_low"], "ci_high": control["ci_high"], "adapts": adapts(control)})
            for n in HEADLINE_BUDGETS:
                row = replay_share(adapt.get(n, {}), replay.get(n, {}), ft.get(n, {}), row_rng(args.seed + 2, index, n))
                cells[(name, n, domain)] = row
                if row is not None:
                    shares.append({"method": name, "domain": domain, "budget": n, **row, "quotable": quotable(row),
                                   "status": cell_status(row), "stream": stream_label(row)})
                versus_source = replay_share(adapt.get(n, {}), replay.get(n, {}), {}, row_rng(args.seed + 4, index, n), zero=zero)
                if versus_source is not None:
                    shares_vs_source.append({"method": name, "domain": domain, "budget": n, "reference": "source model",
                                             **versus_source, "quotable": quotable(versus_source)})
        if at_entries:
            for n in HEADLINE_BUDGETS:
                for arm, slot in (("adapt", 0), ("replay", 1)):
                    result = paired_delta(arms["AT"][slot].get(n, {}), arms["ALDI++"][slot].get(n, {}), "reliable",
                                          row_rng(args.seed + 21, index, n, slot))
                    if result is not None:
                        cross.append({"domain": domain, "budget": n, "difference": f"{arm}_AT - {arm}_ALDI++", "seeds": result["seeds"],
                                      "estimate": result["estimate"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                                      "differs": abs(result["estimate"]) >= DELTA and (result["ci_low"] > 0 or result["ci_high"] < 0)})
                plain = arm_runs(at_entries, "at-noalign", domain, domain).get(n, {}).get(0)
                full, control = arms["AT"][0].get(n, {}).get(0), arms["AT"][1].get(n, {}).get(0)
                if plain and full and control:  # seed 0 only: descriptive, test-resample interval
                    for label, a, b in (("alignment: at-adapt - at-noalign", full, plain), ("pseudo-labels: at-noalign - at-replay", plain, control)):
                        noalign.append({"domain": domain, "budget": n, "seed": 0, "difference": label,
                                        **paired_difference(a["points"]["reliable"], a["boots"]["reliable"],
                                                            b["points"]["reliable"], b["boots"]["reliable"])})
    summary = {"rule": RULE, "independence": INDEPENDENCE, "test_resamples": resamples, "methods": {}}
    for name in METHODS:
        if name == "AT" and not at_entries:
            continue
        rows = [r for r in shares if r["method"] == name]
        per_budget = {}
        for n in HEADLINE_BUDGETS:
            result = verdict({d: cells.get((name, n, d)) for d in TARGETS}, control_of[name])
            check = headline_check(rows, n)
            if (result["verdict"] in ("REPLICATED", "NOT A TEST")) != check["supported"]:
                raise AssertionError(f"Rule G and headline_check disagree for {name} at N = {n}")
            per_budget[str(n)] = {**result, "headline_check": check}
        summary["methods"][name] = per_budget
    args.output_dir.mkdir(parents=True, exist_ok=True)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seed_list"} for r in rows]
    write_csv(args.output_dir / "methods_replay_share.csv", strip(shares))
    write_csv(args.output_dir / "methods_replay_share_vs_source.csv", strip(shares_vs_source))
    write_csv(args.output_dir / "methods_positive_control.csv", controls)
    write_csv(args.output_dir / "methods_cross.csv", cross)
    write_csv(args.output_dir / "at_noalign.csv", noalign)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({m: {n: v["verdict"] for n, v in b.items()} for m, b in summary["methods"].items()}, indent=2))
    return summary


if __name__ == "__main__":
    main()
