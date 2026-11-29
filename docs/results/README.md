# Result tables and figures

A tracked copy of the final analysis outputs, so that the report can be written from a clone. The originals are in `runs/local/campaign/analysis_rev2/` and `runs/local/rq5/analysis_rev2/`, which are not tracked. Copied on 2026-11-23; every file is byte-identical to its original.

The numbers are explained in [`../results_local_rq1_rq4_vi.md`](../results_local_rq1_rq4_vi.md) and [`../results_rq5_vi.md`](../results_rq5_vi.md). The rules behind them are in `.agent/DECISIONS.md` (2026-11-21 onwards).

## `campaign/`: fine-tuning curves, thresholds and ceilings

The column `analysis` separates the ceilings: `full-pool` and `matched-pool` use the 3-epoch ceiling, `full-pool-e12` and `matched-pool-e12` the 12-epoch ceiling.

| File | Content |
| --- | --- |
| `rq1_drop.csv` | Zero-shot drop per shift and class, with CI; 3-epoch ceiling and residual gap |
| `summary.json` | Key `interaction`: compound-vs-sum interaction with its detection limit; reliable thresholds, fits and denominators |
| `recovery_points.csv` | Recovery per rung with CI, and the count of undefined bootstrap replicates |
| `thresholds.csv` | N_BE, N75, N90: point, status, CI band, ladder bracket, fit estimate |
| `fits.csv`, `fit_holdout.csv` | Log-linear fit on the positive region and its held-out check |
| `recovery_denominator.csv` | Ceiling minus zero-shot, with CI and its ratio to the 0.01 floor |
| `ceiling_e12_vs_e3.csv` | Paired difference between the 12-epoch and the 3-epoch ceiling |
| `forgetting.csv`, `forgetting_e12.csv` | Change on the source test set after fine-tuning |
| `controls.csv` | COCO-initialized controls |
| `recovery_<shift>.png` | Recovery against the 3-epoch ceiling. The title only says "the full-pool ceiling": say "3-epoch" in the caption |
| `recovery_<shift>_e12.png` | Recovery against the 12-epoch ceiling, lighting and compound |

`recovery_weather_e12.png` is left out on purpose: weather against the 12-epoch ceiling is reported as not determined.

## `rq5/`: ALDI++, the replay control and fine-tuning

| File | Content |
| --- | --- |
| `rq5_replay_share.csv` | Share of ALDI++'s advantage over fine-tuning that replay reproduces (the headline) |
| `rq5_replay_share_vs_source.csv` | The same share measured from the source model |
| `rq5_vs_zero_shot.csv` | Gain of each arm over the source model |
| `rq5_matched_passes.csv`, `rq5_matched_passes_per_class.csv` | N = 1,000 with matched labeled passes |
| `rq5_replay_share_matched.csv` | Shares under matched passes |
| `rq5_delta.csv`, `rq5_delta_per_class.csv` | ALDI++ minus fine-tuning per budget; absolute mAP |
| `rq5_equivalent_budget.csv` | Label-equivalent budget N_eq |
| `rq5_attribution.csv` | Seed-0 split: adapt − replay and replay − fine-tuning |
| `rq5_forgetting.csv`, `rq5_forgetting_revision.csv` | Change on the source test set |
| `summary.json` | Headline check, matched-pass reading, crossover |
| `rq5_<shift>.png` | The three arms over the budget, with the matched-pass points |

## Refreshing the copy

Rerun the two analysis commands in the repository README ("Reproducing the Runs"), then copy the CSV, JSON and PNG files here again, except `recovery_weather_e12.png`.

## `at/`: Adaptive Teacher as a second method (branch `alt-2`)

Copied on 2026-11-29 from `runs/local/at/analysis/`; byte-identical. Explained in [`../results_direction2_vi.md`](../results_direction2_vi.md); rule G is in `.agent/DECISIONS.md` (2026-11-28).

| File | Content |
| --- | --- |
| `methods_replay_share.csv` | Replay share against fine-tuning for ALDI++ and AT, N = 10 and 100, with cell status and stream label |
| `methods_replay_share_vs_source.csv` | The same decomposition against the source model |
| `methods_positive_control.csv` | `adapt` at N = 0 minus the source model, per method and shift |
| `methods_cross.csv` | AT minus ALDI++ for the adapt and the replay arm |
| `at_noalign.csv` | Seed 0, descriptive: discriminator and pseudo-label contributions |
| `summary.json` | Rule text, independence statement and the verdict per method and budget |
