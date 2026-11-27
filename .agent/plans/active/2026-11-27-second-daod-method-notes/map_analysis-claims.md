RQ5 ANALYSIS AND CLAIM RULES: NOTES FOR A SECOND DA METHOD (read-only; no script executed, no GPU, no web used, so no URL claims)

R = /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift
A = R/scripts/analyze_rq5.py (900 lines), C = R/scripts/analyze_campaign.py, T = R/tests/test_analyze_rq5.py, D = R/.agent/DECISIONS.md, N = R/docs/results_rq5_vi.md
Branch state: HEAD = main = origin/main = alt-2 = 407d60d; origin/alt-1 = cd70eb0 (main is its ancestor). alt-1's scripts (analyze_retention.py etc.) are NOT on alt-2.

## 1. Loading, run keys, duplicate-key hazard

Loading
- A:149 imports `load, write_csv` from analyze_campaign. `load(directory)` (C:148-163) globs `<scored>/*/*/metrics.json`, i.e. `<label>/<test domain>/metrics.json`, plus the sibling `bootstrap_class_ap.npy` (1,000 x 10). It stops if `bootstrap.class_order != CLASSES` (C:153). Entry = `{"run": metrics["run"], "domain": <TEST domain>, "points": {reliable, all, <class>}, "boots": {...}}`; `boots["reliable"]` = mean of the 4 reliable class columns (C:158).
- main() takes three trees: `--ft-scored` (campaign), `--da-scored` (RQ5 grid), optional `--revision-scored` (A:645-648, 657, 663). Real command: R/README.md:168.
- `shared_resamples` (A:211-229, called A:658-660) reads every metrics.json of all trees and stops unless there is one (bootstrap seed, resamples) and one image count per test domain. Current value: seed 20261030, 1,000 resamples, 354 scored sets, images compound 756 / lighting 4869 / source 2650 / weather 933 (R/docs/results/rq5/summary.json, key `test_resamples`). A second method must be scored with the same bootstrap seed and image lists or the script stops.

Keys
- `metrics["run"]` is fixed by `run_identity` in R/scripts/predict_frcnn.py:28-34: stage, domain, budget (string), seed, initialization, epochs, floor_steps, total_updates, effective_batch_size, lr, warmup_updates, amp, smoke, manifest_sha256, source_checkpoint_sha256, global_step, completed. There is NO method field and NO ema_alpha; the training config's "method" string (R/scripts/bdd_adapt/train.py:126-127) is not carried into the scored output. predict_frcnn.py is hash-recorded and "not edited" (R/README.md:92).
- `select(entries, stage, run_domain, eval_domain)` (A:242-249) gives budget-as-recorded -> seed -> entry; `seeds_of` (A:232-239) raises "Duplicate seed" if two entries share stage, training domain, test domain, budget and seed. `arm_runs` (A:252-254) is the same with int budgets.
- In main(): source model = campaign entries with stage "source", keyed by test domain (A:661). FT = stage "fine-tune" with run.domain == test domain (A:673); budget "full" is popped as the 3-epoch ceiling (A:674); budget 1738 is dropped from the ladder (A:675). adapt/replay = stages "adapt"/"replay" from the DA tree (A:676-677). Replay at N = 0 is ONE run with run.domain "source", budget "0", scored on every target (A:678-680; folder `042_replay_source_N0_seed0` has compound, lighting, source, weather).
- `epochs` is never read by analyze_rq5.py (grep: none in code). `total_updates` is read only for revision runs (A:269, 293, 317).

Hazard
- Folder labels are `{index}_{stage}_{domain}_N{budget}_seed{seed}` (R/scripts/freeze_evaluation_plan.py:57): no epochs, no total_updates. I counted 22 (stage, domain, budget, seed) keys with more than one (tree, epochs, total_updates): 9 adapt N=1000 (rq5 2,000 updates vs revision 3,000), 3 replay N=1000 seed 0, and 10 fine-tune (E=3 vs E=12; `fine-tune lighting/weather 1738 seed 1` is twice inside the revision tree, E=12 and E=3).
- Guards: revision entries never join `da_entries` (A:662-663). `revision_kind` (A:257-277) classifies by run fields only: replay, N in {10,100}, 2,000 updates -> "replay_seeds"; adapt or replay, N = 1,000, 3,000 updates -> "matched"; other stages -> None (skipped); any other adapt/replay run raises ValueError (A:275-277; T:518-537). `split_revision` (A:280-301) rejects a duplicate (stage, domain, budget, total_updates, seed) per test domain and a missing reliable value. `merge_replay_seeds` (A:304-322) rejects a seed present on both sides and mixed total_updates. FT side: C:185-217, 253-267.
- Consequence for a second method: if its trainer writes stage "adapt"/"replay", its scored runs are indistinguishable from ALDI++ by run fields at the same domain/budget/seed/length. They must stay in a separate scored tree that is never loaded into the same `select` as ALDI++, or use new stage names (then main() cannot read them, see 6).

## 2. Definitions and code paths

All intervals: 95% percentile (`tail()` A:202-203), on reliable mAP50:95 unless a class is named.

Delta(N) = DA - FT
- `paired_delta` (A:325-341), called A:695-696. Seeds = common seeds of adapt and FT at N; at N = 0 every adapt seed is paired with the source model (`zero`). Estimate = mean of per-seed differences. Bootstrap: `differences` [seed, replicate] of bootstrap vectors; replicate t draws len(seeds) seed indices with replacement and averages the differences at test resample t (A:336-339). Returns None if a point is missing.
- Draw order matters: one `default_rng(args.seed)` (A:654) runs through shifts (compound, weather, lighting; A:154), budgets and the 5 keys (A:168), then N_eq and band draws.
- Recovery units: delta / (3-epoch full-pool mean - mAP(0)), only if the denominator >= 0.01 (A:688-689, 705). This is not the 12-epoch mAP_c (A:117-123, D:386).
- Rule text D:189: "Δ(N) = DA − FT, paired by sampling seed. Its CI comes from the hierarchical bootstrap on FT's test resamples (seed 20261030)."

Meaningful advantage
- A:703: `estimate >= DELTA and ci_low > 0`, DELTA = 0.005 (A:156). D:190.
- Crossover N_x: `crossover` (A:548-559), smallest tested N from which no larger tested N is meaningful (D:191). Note: `crossover([])` raises IndexError (A:558), so every shift needs at least one adapt budget.

N_eq
- `equivalent_budget` (A:562-575): log-linear inverse of the FT seed-mean curve, last rung below the target ("sustained" crossing); "<= N_min", "> full pool". FT curve = ladder rungs below the pool plus the 3-epoch full-pool mean (`ft_curve` A:578-582). Bootstrap: FT seeds redrawn per rung from `default_rng(seed + 1)` (A:585-594, 691), DA seeds from the main rng (A:712-730). The sustained-crossing detail was added after the 2026-11-03 rule and is disclosed (D:286; N:75).

Attribution (seed 0 only)
- A:732-742, budgets (0, 10, 100, 1000) (A:157). adapt - replay, replay - FT, adapt - FT on seed 0 of each arm via `bdd_pipeline.recovery.paired_difference` (R/scripts/bdd_pipeline/recovery.py:186-192): test-resample CI only. At N = 0 FT is the source model (A:734). D:193.

Replay share against FT
- `replay_share` (A:344-388), called A:745-749 with `row_rng(seed + 2, shift index, n)`. Seeds = common to adapt, replay, FT (at N = 0: adapt and replay; A:358). gain = adapt - reference, replay_part = replay - reference, distill_part = adapt - replay, each a seed mean. share = replay_part / gain: a ratio of seed means, not a mean of ratios (T:267-285).
- Undefined: point share is None when |gain| < delta (A:378; boundary inclusive, |gain| == delta is defined, T:319-328). Per replicate NaN where |gain_rep| < delta (A:380); counted in `undefined_replicates` and left out of the percentiles (A:381-384). No interval if the point share is None or every replicate is undefined (A:382). A non-finite bootstrap value raises (A:366-368).
- One seed draw serves all three arms (triples; A:370; T:242-265).
- `direction` = "advantage" if gain > 0 else "deficit" (A:386). `majority_not_adaptation` = share > 0.5 and ci_low > 0.5, both strict (A:387; T:302-317). It can be True for a deficit (T:209-219).
- `quotable` (A:391-393): share defined and undefined_replicates <= 0.05 x replicates (MAX_UNDEFINED_FRACTION A:160).

Replay share against the source model
- Same function with `zero=source model`, budgets (10, 100, 1000) (A:161), stream `seed + 4` (A:750-755). File rq5_replay_share_vs_source.csv.

Against no fine-tuning
- `versus_zero_shot` (A:418-436; A:756-761): seed-mean mAP(N) - mAP(0) per arm, stream `seed + 3`. Arm names must be in STREAM_ARMS (A:180, 429) or `.index` raises.

Headline check
- `headline_check(rows, budget)` (A:396-415), run on the against-FT shares only, for HEADLINE_BUDGETS = (10, 100) (A:158, 815). `supported` = majority in all 3 shifts AND min paired seeds over shifts >= 3 AND direction == "advantage" in all shifts AND largest undefined fraction <= 0.05 (A:412-413). The seed count is the share row's `seeds`, i.e. seeds common to adapt, replay AND FT, so adapt also needs 3 seeds.

Matched passes at N = 1,000
- Arms "adapt_matched"/"replay_matched" = stage adapt/replay, N = 1,000, 3,000 updates, from the revision tree only, never pooled with the 2,000-update runs (A:176-178, 686-687).
- `matched_pass_rows` (A:449-478): six comparisons (A:181-182), each a `paired_delta` with its own stream `row_rng(seed + 5, shift, index)`; per class with `seed + 6` (A:776-779).
- Reading on `adapt_matched - FT` only: `matched_pass_reading` (A:439-446): "FT ahead from N = 1,000 stands" iff difference <= -0.005 and ci_high < 0; otherwise withdrawn. Applied per shift (D:381; N:172).
- `matched_share_rows` (A:506-523): share at N = 1,000 from the matched arms, against FT and the source model, plus `expected_undefined_fraction` (A:493-503).
- EMA caveat fixed in the rule text: teacher keeps 0.9996^3000 = 0.30 of the source init (A:108-111, 191-197).

Forgetting / source retention
- A:762-771: per shift, stage (adapt, replay, fine-tune) and budget: seed mean of reliable mAP on the SOURCE test set and its change against the source model on the source test set (reference about 0.3422). FT rows only at budgets the adapt arm has (A:767). No CI. Revision version via `source_test_rows` (A:526-537, 782-787).
- Needs every run scored on "source" as well as on its target: 2 scoring entries per run.

## 3. Claim rules governing the headline (quoted)

- D:294: "The headline is the control arm: *most of what domain adaptation gives at small labeled budgets is not adaptation.* It is tied to ALDI's thesis (Kay et al., CVPR 2024) that reported DAOD gains depend on implementation and baseline choices."
- D:291: "Every rule below was written before any revision run existed and before any new test label was read. The analysis rules were written **after** the existing curves had been seen, so they are descriptive, not confirmatory."
- D:316: "**Replay share.** share(N) = (replay − FT) / (adapt − FT) on reliable mAP, over the sampling seeds common to all three arms, paired by seed. CI: the shared test resamples, seeds redrawn as triples. Undefined where |adapt − FT| < δ = 0.005, for the point value and for each replicate. Reported at N ∈ {10, 100, 1000}; N = 0 is tabulated separately (FT is then the source model)."
- D:320: "**Headline.** "Most of the gain is not adaptation" is supported at budget N when share(N) > 0.5 with the lower 95% bound above 0.5 in all three shifts, with three replay seeds. It is stated only for labeled budgets; at N = 0 the seed-0 shares are 0.17–0.55 and the claim is not made."
- D:343: "**Headline rule, direction and budgets.** "Most of the gain is not adaptation" is evaluated at N = 10 and N = 100 only, and additionally requires adapt − FT > 0 in all three shifts. A share above 0.5 of a *deficit* (N = 1,000 today) is not evidence for the headline; it is reported in the matched-pass section."
- D:344: "**Baseline of the share.** The share is defined against FT (2026-11-21). FT at N ≤ 50 is below the source model, so at N = 10 the same numbers read differently against the source model: there the replay arm gains about 0 and the whole of ALDI++'s small gain is distillation. Both readings are reported side by side (`rq5_replay_share.csv`, `rq5_vs_zero_shot.csv`), and the headline is worded as a statement about the advantage **over fine-tuning**."
- D:345: "**Share with undefined replicates.** A share is quoted with its interval only when at most 5% of its bootstrap replicates are undefined (|gain| < δ). Otherwise it is reported as not determined, with the fraction."
- D:321 (matched passes): "if the upper 95% bound is below 0 and the estimate is ≤ −δ, "FT is ahead from N = 1,000" stands. Otherwise the crossover claim is withdrawn and the report says there is no meaningful difference at N = 1,000."
- D:337: replay at N = 1,000 at 2,000 updates "stays seed 0 only, so share(1,000) over three seeds exists only under matched passes; this is disclosed, not filled."
- D:386-387: RQ5 tables keep the 3-epoch full-pool mean as reference, labelled "FT full pool, 3 epochs", not "ceiling"; "`quotable` stays as recorded (the bootstrap draw of the default seed)".
- D:404: paper title scope: "the headline may only be stated against fine-tuning."
- Code copy of the rule: CLAIM_RULE A:162-167 (also summary.json `claim_rule`).
- R/CLAUDE.md: headline = "most of what domain adaptation gives over fine-tuning at small labeled budgets (tested at N = 10 and N = 100) is not adaptation"; "state the headline only as far as they allow".
- Wording in the note: N:19 (descriptive; seed-0 shares had been seen), N:23 (at N = 10 the headline must come with the source-model reading), N:159 (the independent confirmation is the two new replay seeds).

Gap for this branch: no existing rule says when the claim extends from "ALDI++" to "mean-teacher methods in general". CLAIM_RULE is method-agnostic ("adapt"), but a generalisation rule (same rule passed by method 2 at N = 10 and 100 in all three shifts; what is said if it fails or is mixed) has to be written and committed before any method-2 run is scored. For method 2 the rule can be written before any of its results exist, unlike 2026-11-21.

## 4. ALDI++ numbers to compare with (reliable mAP50:95, final test)

Sources: R/docs/results/rq5/rq5_delta.csv (Delta, FT, adapt), rq5_vs_zero_shot.csv (replay mean, seeds), rq5_replay_share.csv (share), rq5_attribution.csv (seed 0).
Seeds: adapt 2 at N = 0, 3 otherwise; FT 3; replay 3 at N = 10/100, seed 0 only at N = 0 and 1000. At N = 0 "FT" is the source model. Shares at N = 0 and 1000 are seed-0 only.

| shift | N | FT | adapt | replay | Delta = adapt - FT (95% CI) | share vs FT (95% CI) | undefined / 1000 |
|---|---|---|---|---|---|---|---|
| lighting | 0 | 0.2438 | 0.2529 | 0.2476 | +0.0091 (0.0076, 0.0109) | 0.387 (0.284, 0.454) | 0 |
| lighting | 10 | 0.1826 | 0.2531 | 0.2442 | +0.0704 (0.0677, 0.0730) | 0.875 (0.850, 0.902) | 0 |
| lighting | 100 | 0.2444 | 0.2599 | 0.2577 | +0.0154 (0.0138, 0.0174) | 0.861 (0.782, 0.905) | 0 |
| lighting | 1000 | 0.2726 | 0.2616 | 0.2616 | -0.0111 (-0.0122, -0.0093) | 1.048 (0.949, 1.159), deficit | 0 |
| weather | 0 | 0.3201 | 0.3256 | 0.3232 | +0.0055 (0.0033, 0.0074) | 0.545 (0.310, 0.746), not quotable | 287 |
| weather | 10 | 0.2659 | 0.3232 | 0.3197 | +0.0573 (0.0496, 0.0655) | 0.939 (0.910, 0.962) | 0 |
| weather | 100 | 0.3136 | 0.3272 | 0.3258 | +0.0137 (0.0091, 0.0187) | 0.898 (0.808, 1.037) | 0 |
| weather | 1000 | 0.3319 | 0.3287 | 0.3286 | -0.0032 (-0.0053, -0.0009) | undefined, deficit | 926 |
| compound | 0 | 0.2194 | 0.2304 | 0.2212 | +0.0111 (0.0084, 0.0141) | 0.170 (-0.043, 0.347) | 1 |
| compound | 10 | 0.1690 | 0.2303 | 0.2202 | +0.0613 (0.0539, 0.0677) | 0.835 (0.805, 0.863) | 0 |
| compound | 100 | 0.2229 | 0.2385 | 0.2348 | +0.0157 (0.0118, 0.0195) | 0.759 (0.619, 0.853) | 0 |
| compound | 1000 | 0.2522 | 0.2405 | 0.2399 | -0.0117 (-0.0142, -0.0092) | 0.971 (0.820, 1.147), deficit | 0 |

- Delta is meaningful at N = 0, 10, 100 in every shift, not at 1000; crossover (100, 1000] everywhere (summary.json `domains.*.crossover`).
- Lighting N = 5000: FT 0.2858, adapt 0.2762, Delta -0.0096 (-0.0108, -0.0081); no replay run.
- distill_part (adapt - replay, 3 seeds): N = 10: lighting +0.0088 (0.0066, 0.0108), weather +0.0035 (0.0022, 0.0050), compound +0.0101 (0.0082, 0.0121). N = 100: +0.0021 (0.0014, 0.0034), +0.0014 (-0.0004, 0.0031), +0.0038 (0.0023, 0.0057).
- Headline in summary.json: `headline_supported_all_shifts` {10: true, 100: true}; `replay_seeds_available` {10: 3, 100: 3}; `direction_all_shifts` advantage; `largest_undefined_fraction` 0.0.
- Share against the source model (rq5_replay_share_vs_source.csv), N = 10 / 100 / 1000: lighting 0.046 (-0.090, 0.214) / 0.867 (0.805, 0.908) / 0.974 (0.925, 1.030); weather undefined (908/1000) / 0.804 (0.571, 1.066; 29 undefined) / 1.001 (0.857, 1.237); compound 0.071 (-0.219, 0.287) / 0.803 (0.721, 0.881) / 1.018 (0.923, 1.123).
- Matched passes, 3 seeds (rq5_matched_passes.csv), adapt_matched - FT: lighting -0.0076 (-0.0091, -0.0058) stands; weather -0.0021 (-0.0038, +0.0002) withdrawn; compound -0.0074 (-0.0097, -0.0047) stands. adapt_matched - replay_matched: -0.0012 (-0.0021, -0.0002) / -0.0005 (-0.0022, +0.0011) / -0.0016 (-0.0035, +0.0007). Matched means adapt/replay: lighting 0.2650/0.2662, weather 0.3298/0.3304, compound 0.2447/0.2463.
- Matched share vs FT (rq5_replay_share_matched.csv): lighting 0.837 (0.740, 0.979); weather undefined (999/1000); compound 0.787 (0.558, 1.060), 40/1000 undefined, expected fraction 0.042.
- Change on the source test set (rq5_forgetting.csv, rq5_forgetting_revision.csv), compound / weather / lighting: FT N = 10 -0.055 / -0.058 / -0.055; FT N = 100 -0.022 / -0.018 / -0.019; FT N = 1000 -0.016 / -0.006 / -0.012; adapt N = 10 -0.0032 / -0.0026 / -0.0039; adapt N = 100 -0.0018 / -0.0009 / -0.0018; adapt N = 1000 -0.0014 / -0.0001 / -0.0010; replay (3 seeds) N = 10 -0.0032 / -0.0031 / -0.0033; N = 100 -0.0004 / +0.0001 / -0.0007.
- N_eq at DA N = 0/10/100/1000: lighting 160/162/236/272 (5000: 1556); weather 349/242/451/575; compound 153/152/242/300 (rq5_equivalent_budget.csv).
- 3-epoch full-pool reference: lighting 0.2960, weather 0.3355, compound 0.2572.

## 5. Runs needed for a second method

Facts used: ALDI++ grid R/scripts/bdd_adapt/grid.py:10-14, 29-51 (adapt N = 0 seeds 0/1; adapt N in 10/100/1000, plus 5000 on lighting, seeds 0/1/2; replay seed 0 at N = 0, 10, 100, 1000). Run length max(T, 2N), T = 2,000 (R/scripts/bdd_adapt/train.py:38-40; D:181). Labeled stream 1 source + 1 target, or 2 source at N = 0 (train.py:85-86). Measured: adapt about 0.60-0.62 s/update, replay about 0.245 s/update; wall per 2,000-update run including prediction about 24 min (adapt) and 11.5-15 min (replay) (R/runs/local/rq5_grid.log, R/runs/local/revision.log). Method-2 cost per update is UNVERIFIED.

Minimal set for the headline rule exactly as written (and side by side with ALDI++ at both budgets)
- adapt2: N in {10, 100} x 3 shifts x seeds 0/1/2 = 18 runs, on FT's nested subsets (pairing is by sampling seed with the campaign FT runs).
- replay2: same grid, 18 runs. Three seeds in BOTH arms are required, because the counted seeds are those common to adapt, replay and FT.
- Total 36 runs. At ALDI++ length and timings: 72,000 updates, about 6 h (adapt) + 2.5 h (replay) of training, about 11 h wall with prediction.
- The rule is evaluated per budget, so one budget alone is 18 runs, but then only one of the two ALDI++ cells is replicated.
- No new FT run is needed: FT N = 10/100 has seeds 0/1/2 in the campaign tree; the source model is there too.
- From the same 36 runs, at no extra training: Delta(10), Delta(100), meaningful flags, N_eq, seed-0 attribution, share against the source model, gain over zero-shot. With a second scoring entry per run on the source test set: forgetting.
- Scoring: 36 entries (target only) or 72 (with source), in a new frozen plan scored once with bootstrap seed 20261030 and 1,000 resamples. This would be the fourth opening of the held-out labels (pattern D:329, 361); it needs user approval. A fourth scored directory is not covered by the tracking exception in R/CLAUDE.md.

Additional runs for the secondary tables (ALDI++ equivalents)
- N = 0: adapt2 seeds 0/1 x 3 shifts = 6 runs; replay2 one source-only run (seed 0) scored on source and the 3 targets.
- N = 1,000 at the original length: adapt2 9 runs; replay2 3 runs (seed 0). Gives Delta(1000), crossover, seed-0 share of the deficit.
- N = 1,000 matched passes (3,000 updates): adapt2 9 + replay2 9 runs, about 54,000 updates.
- Lighting N = 5,000: adapt2 3 runs x 10,000 updates, about 5 h at 0.6 s/update. ALDI++ has no replay there.
- Forgetting: no training, only the source-test scoring entry per run.
- Full mirror of ALDI++ = 46 (grid) + 30 (revision RQ5 runs) = 76 runs; ALDI++ grid training was about 18 h (D:277).
- A hyperparameter lock for method 2 is separate: the ALDI++ pilot was 4 runs x 6,000 updates on a 1,000-image lighting-val subset under a rule written first (D:176-181, 263-276). Weather and compound val must never be used.

ALDI++ cells by seed count
- 3 seeds: adapt at N = 10, 100, 1000, 5000 (lighting); replay at N = 10, 100 (seed 0 grid, seeds 1/2 revision); adapt_matched and replay_matched at N = 1,000; FT ladder rungs.
- 2 seeds: adapt at N = 0; FT full-pool (3-epoch) reference.
- 1 seed: replay at N = 0 (one source-only run shared by all shifts); replay at N = 1,000 with 2,000 updates; the whole attribution table (seed 0 by definition, A:733); share rows at N = 0 and N = 1000 (seed_list [0]); `replay_matched - replay_original`.
- None: replay at lighting N = 5,000.

## 6. Reuse of analyze_rq5.py

Import safety
- `main()` is behind `if __name__ == "__main__"` (A:899-900) with argparse inside main (A:644-653). T:24-31 imports it with `scripts/` on sys.path, and alt-1's analyze_retention.py imports it (origin/alt-1:scripts/analyze_retention.py:93-95). Importing pulls torch on CPU via bdd_pipeline.data (R/scripts/bdd_pipeline/data.py:13).

Reusable as they are (pure, no stage or layout assumption)
- `paired_delta` (A:325), `replay_share` (A:344), `quotable` (A:391), `headline_check` (A:396; needs rows with domain, budget, seeds, majority_not_adaptation, direction, undefined_replicates, replicates; uses module TARGETS), `matched_pass_reading` (A:439), `expected_undefined_fraction` (A:493), `matched_share_rows` (A:506), `source_test_rows` (A:526), `readings_by_shift` (A:481), `crossover` (A:548), `equivalent_budget` (A:562), `ft_curve` / `ft_curve_replicates` (A:578, 585), `row_rng` (A:206), `shared_resamples` (A:211), `seeds_of` / `select` / `arm_runs` (A:232-254; stage is a parameter), `stale_tables` (A:540), `tail` (A:202); constants DELTA, HEADLINE_BUDGETS, HEADLINE_REPLAY_SEEDS, MAX_UNDEFINED_FRACTION, TARGETS, KEYS. Also `analyze_campaign.load`, `write_csv`, `write_tables` (C:148, 751, 760).
- A cross-method row (adapt2 - adapt1, replay2 - replay1, paired by sampling seed and test resample) is one `paired_delta(adapt2[n], adapt1[n], "reliable", rng)` call; no such table exists today.

Need a wrapper or care
- `versus_zero_shot` (A:418): arm names must be in STREAM_ARMS (A:429), so call it per method with the keys "FT", "adapt", "replay".
- `matched_pass_rows` (A:449): the arms dict must have exactly the keys adapt_matched, replay_matched, adapt_original, replay_original, FT (A:181-182), otherwise KeyError.
- `revision_kind` / `split_revision` (A:257-301): hard-code stages adapt/replay, N in (10, 100) at 2,000 updates, N = 1,000 at 3,000 updates (A:174-178). A method-2 tree with stage "adapt" at N = 10 and 2,000 updates raises ValueError; a tree with new stage names is silently skipped (A:266-267). A different locked T breaks ORIGINAL_UPDATES.
- `merge_replay_seeds` (A:304): generic, but only needed if replay seeds are split over two trees.
- `plot` (A:597-640): labels "ALDI++ adapt" and the title "ALDI++ vs fine-tuning" are hard-coded (A:607, 636), also MATCHED_LABELS (A:198-199). CLAIM_RULE and MATCHED_PASS_RULE texts name 0.9996 (A:191-197).
- `main()` (A:643-896): hard-codes stages "source", "fine-tune", "adapt", "replay" (A:661, 673, 676-678, 763-765), `ft.pop("full")` (A:674), replay N = 0 as run.domain "source" budget "0" (A:678), and the output file names.

Two workable routes
1. Method 2 writes the same stage names into its own scored tree. Then `analyze_rq5.main(["--ft-scored", <campaign>, "--da-scored", <method-2 scored>, "--output-dir", <new dir>, "--no-plots"])` runs unmodified and produces every table. Without `--revision-scored`, `replay_seeds = replay` (A:683), so the headline check sees 3 replay seeds if they are all in that tree. Matched-pass runs (same stage, N, seed, 3,000 updates) cannot sit in the same tree (`seeds_of` duplicate, A:236-237); they go in a second tree passed as `--revision-scored`, which then may contain only replay N in {10,100} seeds not in the first tree and N = 1,000 at 3,000 updates. Risk: identity rests on the directory alone, since the run fields carry no method.
2. Method 2 writes its own stage names. Then a new `scripts/analyze_*.py` re-implements the roughly 150-line loop of main() around the pure functions, or relabels entries before calling them (`{**e, "run": {**e["run"], "stage": ...}}`).
Either way a new script is needed for the side-by-side table and figure; analyze_rq5.py itself should not be edited (its outputs are pinned byte for byte by T:1196-1238).

Constraint on the training code (relevant to stage names): bdd_adapt runs record `implementation_sha256` over every `*.py` in `scripts/bdd_adapt/` (train.py:129), and `--stage` accepts only adapt/replay (train.py:298). Adding a file there changes the recorded hash set, so method-2 code has to live outside that folder (R/CLAUDE.md: never edit bdd_pipeline/ or bdd_adapt/).

Test pattern to copy: synthetic scored trees written by `MainTest.write` / `build` (T:1103-1156); 239 test functions exist under R/tests.

## 7. alt-1 as a template

Plan: origin/alt-1:.agent/plans/active/2026-11-24-direction-1-analyses.md (136 lines)
- Header bullets (lines 3-6): Status (with the user's approval quote), Inputs, "No new training, no new scoring, no held-out label read", Status of the rules ("written before any of these three analyses was run, but after the curves, thresholds and RQ5 tables had been seen. They are descriptive, not confirmatory").
- Sections: Purpose and observable outcome (with "Done means"), Scope and non-goals, Shared conventions (load with `analyze_campaign.load`, tell runs apart by run fields, bootstrap convention, fresh output directory), one section per analysis, Ordered work (6 steps; step 6 is the approval gate), Validation, Commands (for after approval), Progress (dated log).
- Each analysis section: definitions, output file names and columns, a "Reading (descriptive)" paragraph with the exact sentence to be said per outcome (line 59, line 74), a "Limit/Caveat, stated with the result" (lines 74, 101), figures.
- It omits several sections that R/.agent/PLANS.md:8-11 requires (context, discoveries, decisions, recovery/interfaces/dependencies, outcome). The revision plan on main, R/.agent/plans/active/2026-11-21-lecturer-review-revision.md, has all of them and phases with GPU and scoring gates (headings at lines 8, 21, 36, 74, 92, 103-158, 171, 179, 186, 193, 210); it is the closer template for a branch with new runs.

Pre-registration on alt-1
- The rules lived in the plan and were committed with the code (3465e7c) before the results commit (e7615d2). One DECISIONS entry was written with the run.
- main's stricter pattern for new runs: rules in DECISIONS before any run (D:289-329), a "plan frozen" entry before labels are read (D:356-362), then a results entry that separates rules applied as written from rules decided after seeing results (D:372-389). The method entry of 2026-11-03 (D:159-193) is the template for introducing a method: Method, Why, Deviations, Pilot rule written before any pilot result, Grid, Analysis.

DECISIONS entry on alt-1 (origin/alt-1:.agent/DECISIONS.md:415-429), title "Direction 1 of the lecturer's follow-up: rules, run and results (descriptive)"
- Request (user, date, branch); Rules (pointer to plan sections; "every reading is descriptive, not confirmatory"); Run (approval quote, machine, `--seed 0`, inputs, outputs copied byte-identical to `docs/results/direction1/`, note path); Results read by the rules (numbers with intervals); Claim rules for these results, worded "May say ... Must not say ...", "Always state ...".

Other files alt-1 touched
- Result note docs/results_direction1_vi.md: restates the lecturer's points, a "Dữ liệu" paragraph, a "Luật đọc kết quả" paragraph saying the readings are descriptive, a summary table (lecturer's point -> result), per-analysis sections ending in "Cách đọc" and "Lưu ý", then "Tái lập".
- New top section in .agent/HANDOFF.md, a checklist section in .agent/TODO.md, a new section in docs/results/README.md, tracked copy under docs/results/direction1/.

## Not verified / open
- UNVERIFIED: per-update cost and hyperparameters of Adaptive Teacher or MIC in this pipeline; all time estimates use ALDI++ timings.
- UNVERIFIED: whether method 2's replay arm would differ from ALDI++'s. ALDI++ replay is the labeled stream with strong augmentation and EMA and no unlabeled stream (train.py:112, 126-127). If method 2's labeled-stream recipe is the same, its "own" replay arm is the same experiment as the existing one.
- Local fact relevant to the choice: this ALDI++ port already applies MIC masking to the student's unlabeled view (train.py:126, 142; R/.agent/plans/archive/2026-11-03-rq5-adaptation.md:51), and Adaptive Teacher was set aside in November because its public configs are R101/VGG16 (same file, lines 41-43).
- The lecturer's follow-up text (two directions) is not stored as a file on main or alt-1; alt-1 only refers to it (plan line 10).
