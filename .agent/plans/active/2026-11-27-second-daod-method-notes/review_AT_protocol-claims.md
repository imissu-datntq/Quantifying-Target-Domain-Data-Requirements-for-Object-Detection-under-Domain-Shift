REVIEW OF design_AT.md: protocol, pre-registration, control arm, claims

R = /media/orlab/437478a6-2666-4549-903d-18e9d7d1c34f/orlab/Quocdat/Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift
D = R/.agent/plans/active/2026-11-27-second-daod-method-notes/design_AT.md (D:n = line n)
A = R/scripts/analyze_rq5.py, DEC = R/.agent/DECISIONS.md, T = R/scripts/bdd_adapt/train.py

Method: read-only. No script under scripts/ or phase1_initial/ was executed or imported, nothing on the GPU, no label file opened, `git status` clean at the end. Inline Python (stdlib and numpy) read training logs, CSVs and the tracked scored outputs; the first few of those snippets ran with the repository as working directory, the later ones from the scratchpad. Two throwaway scripts are kept:
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/review_protocol/sim.py
- /tmp/claude-1000/-media-orlab-437478a6-2666-4549-903d-18e9d7d1c34f-orlab-Quocdat-Quantifying-Target-Domain-Data-Requirements-for-Object-Detection-under-Domain-Shift/c6089a74-5691-4aea-bd1c-78c3de66fb6b/scratchpad/review_protocol/step1.py

Notation: rp = replay - FT, gain = adapt - FT, d = adapt - replay, share = rp / gain, delta = 0.005.

====================================================================
1. FINDINGS (most severe first)
====================================================================

1. BLOCKER. The generalisation rule (D:294-307) counts an AT that does not adapt, or whose unlabeled stream hurts, as a second confirmation.
- What is wrong: H_AT(N) is `headline_check` unchanged (D:295). share > 0.5 is the same as d < rp, which every negative d satisfies (A:372-378). A:386-387 and A:412-413 then return supported = True, and D:297 allows "the finding is not specific to ALDI++". D:120(c) says dropping the discriminator from the control "makes the headline harder to pass"; that holds only when d >= 0.
- Evidence that the rule can hardly fail. I re-implemented A:344-388 on the tracked scored trees (it reproduces all six ALDI++ rows at N = 10 and 100 of R/docs/results/rq5/rq5_replay_share.csv) and shifted the adapt arm by a constant. Assumption: AT's control lands where ALDI++'s did (they differ by one view) with the same noise. Step 0.0005.

| N | shift | rp | ALDI++ d | cell passes for d from ... to | below that | above that |
|---|---|---|---|---|---|---|
| 10 | compound | 0.051 | +0.010 | -0.040 to +0.045 | undetermined to -0.051, then no advantage | inconclusive to +0.057, then contradicted |
| 10 | weather | 0.054 | +0.004 | -0.041 to +0.045 | to -0.0535 | to +0.063 |
| 10 | lighting | 0.062 | +0.009 | -0.054 to +0.059 | to -0.0615 | to +0.0645 |
| 100 | compound | 0.012 | +0.004 | -0.0035 to +0.0075 | to -0.0115 | to +0.016 |
| 100 | weather | 0.012 | +0.001 | -0.003 to +0.0095 | to -0.012 | to +0.016 |
| 100 | lighting | 0.013 | +0.002 | -0.0065 to +0.0105 | to -0.013 | to +0.0155 |

  At N = 10 AT would need more than +0.045 AP from the unlabeled stream to fail, four to eight times ALDI++'s whole unsupervised gain (+0.006 to +0.011), and a stream that costs 0.04 AP still passes. N = 100 is the only informative budget.
- A negative d is a realistic outcome: 2PCNet Table 1 (notes; how they ran AT is UNVERIFIED); ALDI reports AT at -4.8 against a fair source-only model on one of three benchmarks and below source-only on ViTDet (R/.agent/plans/active/2026-11-27-second-daod-method-notes/research_aldi-reimpl.md:110, 122).
- D:304 (qualifier from N = 0) only appends a sentence, and it needs block C, which the MINIMAL and Fallback grids omit (D:186-187).
- Fix: rule text G below. A replication needs the share rule, a positive control at N = 0 on the test set and no harmful stream. Block C becomes mandatory.

2. BLOCKER. The pilot gate (D:146-160) has no defined failure path and its first condition does not test the port.
- D:154 "If the gate fails: debug the port" has no definition of a defect, no bound and no exit, and contradicts "There is no second round" in the same line. Every debug round is another look at lighting val.
- Gate 1 (D:151, the N = 0 teacher not more than delta below step 0) was a port check for ALDI++. For AT a correct port can fail it (same priors as finding 1). The fallback is "the user decides" (D:154).
- lambda_dis is chosen first and the gate applied afterwards (D:148, 151): a value that wins on the N = 0 / N = 100 mean but degrades at N = 0 blocks the grid even if the other value passes.
- D:159 offers two pilots (4 runs, or 2 runs with 0.01 only). The second removes the declared selection and contradicts D:86.
- Exact port checks that do not depend on how well AT works exist:
  - step-0 teacher 0.2497 (DEC:267), already gate 3 of D:153;
  - the pseudo-box count at update 1. In the 36 ALDI++ adapt logs of R/runs/local/rq5/grid/adapt_*/train/training.jsonl (line 1) it depends only on (domain, seed) and is identical across N: compound 9 / 10 / 31, weather 6 / 38 / 13, lighting 21 / 24 / 22 for seeds 0 / 1 / 2. The two alpha = 0.9996 pilot logs also show 21. The teacher is the source model and the first two unlabeled images are fixed by the stream. An AT run that imports the streams and `pseudo_labels` unchanged (D:19, 25) must log the same number. Not executed for AT.
- Fix: rule text P below.

3. MAJOR. F3.2 to F3.4 cannot be applied mechanically.
- a. D:299 is inverted: "<share> of its advantage needs the unlabeled stream" must be 1 - share.
- b. D:299 calls every failed share "does not carry over", including an interval that straddles 0.5 (compound N = 100, d between +0.0075 and +0.016 in the table).
- c. 0 < gain < 0.005: share is None (A:378) and direction is "advantage" (A:386). No bullet of D:297-300 fits.
- d. No precedence when the three shifts fall under different bullets.
- e. D:303: "If AT's share exceeds 1 ... the stream lowers mAP by d" fires for any d < 0 and contradicts "no meaningful contribution" for |d| < 0.005 in the same item. A share above 1 is also "Both true" under D:297.
- f. D:297 "Must not say 'in general' without 'the two tested, under this protocol'" permits "in general (the two tested)".
- g. No rule for the cross-budget sentence (abstract, CLAUDE.md headline) when the two budgets differ.
- h. No rule on AT statements at N >= 1,000. `crossover` (A:548-559) would print "> 100 (beyond the largest tested N)" for a three-budget AT arm.
- Fix: G1 to G7.

4. MAJOR. Locking lambda_dis edits a hashed file.
- D:210 puts POLICY ("domain_loss_weight None until locked") in scripts/bdd_at/grid.py, and D:230 hashes every bdd_at file into each run. Writing the lock after the pilot changes that file's hash, so pilot runs and grid runs record different implementations and the gate no longer certifies by hash the code the grid runs.
- ALDI++ avoided this locally only because the local lock equalled the committed values: its pilot and grid configs differ in 5 keys (floor_updates, total_updates, floor_steps, val_images, eval_every_updates), none a hash.
- Fix: no policy value in the hashed package. The driver reads R/runs/local/at/pilot_lock.json, refuses without it, passes `--domain-loss-weight`, and the trainer records the value and the lock file's sha256 in config.json. Alternatively keep grid.py outside the hashed glob.

5. MAJOR. The pre-freeze checklist is not adapted (D:236-238 reuses only the per-run sequence).
- The run identity (R/scripts/predict_frcnn.py:28-34) carries the stage but no lambda_dis, no trainer hash and no evaluation flag. The chosen-lambda pilot runs (lighting, N = 0 and 100, seed 0, 2,000 updates) have the same identity as two grid runs. ALDI++'s pilot differed by total_updates 6,000.
- Freezing refuses duplicate checkpoint hashes only (R/scripts/freeze_evaluation_plan.py:53-54). A duplicate identity would be frozen and scored, then stop the analysis at A:236-237 after the one-shot scoring.
- "Hashes equal the original grids'" has no referent for bdd_at.
- Fix: checklist F below.

6. MAJOR. Choices a pre-registration must close are left open.
- Pilot form (D:159); grid size (D:186-189, four options); the trigger of the fallback (D:318 gives none).
- D:194 "only complete blocks enter the plan": the scored set then depends on where a queue stopped, and finishing later would be a fifth opening.
- Fix text: "Grid = blocks A + B + C, 43 runs, 88 scoring entries. The queue is resumed until all 43 are complete; no subset is frozen; there is one AT plan. The only reduction is decided before the first grid run from the pilot's measured seconds per update: above X s/update for at-adapt (X set by the user now), block B is dropped and the rule is evaluated at N = 100 only."

7. MAJOR. The control arm: keep the definition, change what is claimed from it.
- What feeds the discriminator in the adapt arm: the weak source rows of the labeled forward (label 0; 2 images at N = 0, 1 at N > 0) and the 2 weak unlabeled target images (label 1). Labeled target images in the labeled stream are not fed. The official code would give them label 0 (`all_domain_data = label_data_k`, https://raw.githubusercontent.com/facebookresearch/adaptive_teacher/main/adapteacher/engine/trainer.py). They still reach it with label 1 through the unlabeled pool, which is the whole pool (T:112; R/.agent/plans/active/2026-11-27-second-daod-method-notes/map_adapt-core.md:10). The replay arm has no discriminator.
- Is it fair: it removes everything that reads an unlabeled image, plus the source half of the adversarial loss, which reads none. Dropping that half is right:
  - AT's own burn-in is supervised training on strong + weak labeled views (`label_data_q.extend(label_data_k)`, branch "supervised", same URL);
  - this project already rejected a source-only model with a one-sided discriminator loss (R/phase1_initial/docs/adaptive_teacher_execution.md:72-75);
  - ALDI's trainer has no path for alignment without unlabeled data (https://raw.githubusercontent.com/justinkay/aldi/7764ba2b13408b4650e5156dcabd5b2b5123a38d/aldi/trainer.py). Which config ALDI's App. A.7 used for AT is UNVERIFIED.
- Strongest objection: it is not a second control. It is the ALDI++ replay arm plus the flip-only view of the same two labeled images; streams, strong tensors, EMA, LR and length are identical (D:129-134, confirmed against T:231 and T:112). rp is therefore known before any AT run and the rule tests one number, d_AT.
- Second objection: with N labeled target images a discriminator could be trained without the unlabeled stream (the design's R1). So d is "pseudo-labels plus alignment": an upper bound on what needs unlabeled data when alignment helps, a confound when it hurts.
- Definition that survives: the design's R0, named "AT without the unlabeled stream and the alignment module it feeds (AT's burn-in recipe with the EMA teacher)", with three conditions:
  - d is attributed to "AT's unlabeled-stream components", never to "unlabeled data" or "the discriminator";
  - the thresholds of finding 1 are published with the result (G8);
  - the two controls are stated to differ by one view (G6).
- Optional, for the user: at-adapt with lambda_dis = 0, seed 0, N in {10, 100}, 3 shifts (6 runs) separates alignment from pseudo-labels. Without it G7 forbids any statement about the discriminator.

8. MINOR. Reusing the analyze_rq5 functions: the rule can be evaluated as written (section 3), but these paths raise or mis-pair and need tests.
- `main` on the AT tree: `select(..., "adapt", ...)` is empty and `crossover([])` raises IndexError (A:558). By reading, not executed.
- AT entries through `split_revision`: stages other than adapt/replay are skipped silently (A:266-267, 291-292); relabelled to adapt/replay they raise (A:275-277). Never route AT entries there.
- `headline_check` builds {domain: row} (A:405): rows of two methods in one list silently keep the last one. Call it per method.
- `versus_zero_shot` needs the arm keys FT / adapt / replay (A:429).
- FT entries must come from the campaign tree only; adding the revision tree raises "Duplicate seed" (A:236-237).
- The FULL grid (blocks D and E in one tree) gives two at-adapt runs with the same (domain, 1000, seed), which also raises. Not an issue for A + B + C.

9. MINOR. Failure handling (D:306).
- "Resumed once from its last checkpoint": resume restores the RNG (T:186-192), so a second attempt differs only by GPU nondeterminism, a second draw. The driver model stops the queue at the first failure (R/scripts/local_revision_runs.py:218-220), so "its cell is not determined" has no mechanism.
- Fix text: "A run that raises a non-finite loss is not retried; the driver writes failed.json in the run folder and continues; its cell has fewer than 3 seeds. Crashes, power loss and out-of-memory are resumed from last.pt without limit. The freeze count is 43 minus the recorded failures."

10. MINOR. Records and wording.
- D:238 "fourth local opening": see Corrected values.
- CLAUDE.md lists lighting val as "schedule pilot only"; the AT pilot is a third declared use (after 2026-10-30 and 2026-11-03) and must be named in the DECISIONS entry.
- R/AGENTS.md:21 "rather than reimplementing upstream methods": record the deviation, as DEC:168 did for ALDI++.
- The active plan lacks sections R/.agent/PLANS.md requires: scope and non-goals, validation criteria, interfaces/dependencies.
- D:307 "confirmatory": add that rp is known in advance.
- D:303 applied to ALDI++ labels it "no meaningful contribution" at N = 100 in all three shifts and at weather N = 10 (d = 0.0038, 0.0014, 0.0021; 0.0035), where R/docs/results_rq5_vi.md:156 says small but real. Say whether the labels apply to both methods.

====================================================================
RULE TEXT G (replaces D:295-306)
====================================================================

G0. Scope: AT, shifts compound / weather / lighting, N in {10, 100}, reliable mAP50:95 on the final test. Quantities from `replay_share` with `row_rng(seed + 2, shift index, N)`, seeds common to at-adapt, at-replay and FT. No AT statement at N >= 1,000, about a crossover or about N_x.

G1. Cell status, first match:
1. MISSING: fewer than 3 common seeds.
2. NO ADVANTAGE: gain <= 0.
3. UNDETERMINED: 0 < gain < 0.005, or more than 5% of replicates undefined.
4. SUPPORTED: share > 0.5 and lower 95% bound > 0.5.
5. CONTRADICTED: upper 95% bound < 0.5.
6. INCONCLUSIVE: otherwise.
H_AT(N) = SUPPORTED in all three shifts. A test asserts it equals `headline_check(rows, N)["supported"]`.

G2. Stream label per cell from d (seed-paired, the distill_part interval): ADDS if d >= 0.005 and lower bound > 0; HARMS if d <= -0.005 and upper bound < 0; NONE otherwise.

G3. Positive control per shift (block C): "AT adapts" when at-adapt(0) minus the source model is >= 0.005 with lower 95% bound > 0 (the 2026-11-03 meaningful-advantage rule, seeds 0/1). ALDI++ passes it in all three shifts.

G4. Verdict at budget N, first match; every sentence names the shifts and gives the numbers:
- a. NOT REPLICATED (a shift is CONTRADICTED): "At N, in <shifts>, AT's control arm reproduces less than half of its advantage over fine-tuning (share, CI): the control-arm finding does not carry over to AT there." Same prominence as the headline.
- b. NO ADVANTAGE (a shift has gain <= 0): "AT gives no advantage over fine-tuning at N in <shifts> (adapt - FT, CI); there is nothing to decompose." The headline stays specific to ALDI++ at N.
- c. NOT DETERMINED (a shift is MISSING, UNDETERMINED or INCONCLUSIVE): reported per shift with the reason, the share and the undefined fraction.
- d. NOT A TEST (all three SUPPORTED, but a shift has HARMS or fails G3): "Under this protocol AT's unlabeled-stream components (pseudo-labels and adversarial alignment) [lower mAP by d (CI) | give no measurable unsupervised gain] in <shifts>; its control arm therefore accounts for all of its advantage over fine-tuning. This describes AT under this protocol and is not counted as a second confirmation." "Not specific to ALDI++" is not used.
- e. REPLICATED (otherwise): "For both mean-teacher DAOD methods tested (ALDI++ and Adaptive Teacher), under this protocol, most of the advantage over fine-tuning at N labeled target images is reproduced by the method's own control arm, which has no unlabeled target stream." May add "the finding is not specific to ALDI++".

G5. Across budgets: a summary sentence names only budgets whose verdict is REPLICATED and states the other budget's verdict next to it. Budgets and shifts are never pooled.

G6. Printed next to every share: the share against the source model (DEC:344), d with CI, replay_AT minus replay_ALDI++ with CI, the fraction of clipped updates per arm, and "The two control arms differ only by the un-augmented view of the labeled images; the second method replicates the decomposition with a different unlabeled-stream mechanism, not with an independent control." If |replay_AT - replay_ALDI++| >= 0.005 with an interval excluding 0 in any cell, that sentence is replaced by the measured difference.

G7. Never written: "in general"; "mean-teacher methods" or "DAOD methods" without "the two tested"; "independent replication"; any contribution of the discriminator (no arm isolates it); "unlabeled data hurt".

G8. Stated with the result: share > 0.5 is the same as d < rp, and the d ranges of finding 1.

G9. Nothing is re-tuned or re-run after scoring; one plan, one scoring.

====================================================================
RULE TEXT P (replaces D:147-154)
====================================================================

P1. Runs: at-adapt, lighting, seed 0, N in {0, 100} x lambda_dis in {0.01, 0.1}, 2,000 updates; EMA teacher at updates 0, 500, ..., 2,000 on the fixed 1,000-image lighting-val subset. Four runs; the two-run form is not used.

P2. Port checks, per run, independent of how well AT works: (a) step-0 teacher within 0.001 of 0.2497; (b) pseudo_boxes at update 1 equals 21; (c) the test suite passes at the commit whose hashes the run records. A failed check is a defect: it is fixed with a test that fails before the fix, all four runs are repeated, and the repeat is recorded in DECISIONS. Nothing else justifies a repeat.

P3. A value is set aside if either of its runs raises a non-finite loss, skips more than 1% of its updates after update 50, or leaves the N = 0 teacher at update 2,000 more than 0.005 below its step-0 value.

P4. Among the values not set aside: the higher mean over N in {0, 100} of the teacher's reliable mAP at update 2,000; within 0.005, take 0.01.

P5. Both set aside: no grid, no scoring. Reported as "under this protocol AT [is unstable | lowers lighting-val mAP at N = 0] at both published discriminator weights". No debugging on that ground, no third value, no change of T, alpha, threshold, LR or batch. Another method is a new pre-registration.
- Alternative the user may choose now instead: the N = 0 clause of P3 is only recorded, the grid runs, and G4d decides the wording.
- I recommend the stop: with a degraded N = 0 teacher the best reachable verdict is NOT A TEST, at the cost of about a GPU-day and the fourth opening.

P6. Recorded, not gating: N = 0 gain at 2,000, mean pseudo boxes per image, discriminator loss against 1.386, clipped fraction, seconds per update.

P7. pilot_lock.json holds the chosen value, the curves, the port checks and the bdd_at hashes; the grid driver refuses without it.

====================================================================
CHECKLIST F (before freezing R/runs/local/at/final_plan.json; each item from the run's own files)
====================================================================

1. The log ends with the COMPLETE line; exactly 43 manifests (minus recorded failures) under R/runs/local/at/grid/*/*/predictions/; none under the pilot folder.
2. Each manifest: completed; global_step == total_updates == 2,000; test_labels_accessed false; stage in {at-adapt, at-replay}; (stage, domain, budget, seed) unique over the plan; 43 distinct checkpoint hashes.
3. Each train/config.json: domain_loss_weight equals the lock and the lock's sha256 is recorded (at-adapt), discriminator off (at-replay); unsupervised weight 1.0; ema_alpha 0.9996; eval_every_updates 0 and val_images 0; smoke false; limit_pool 0.
4. Hashes:
   - the bdd_at set is identical in all 43 configs and in the four pilot configs;
   - bdd_adapt and bdd_pipeline entries equal those of the existing grids;
   - the manifest implementation hashes equal an RQ5 manifest's;
   - `git diff` is empty for scripts/bdd_pipeline/, scripts/bdd_adapt/, scripts/bdd_at/, scripts/train_*.py, scripts/predict_frcnn.py, scripts/prepare_revised_bdd100k.py.
5. Pairing: selected_images.json "labeled_target" equals that of the ALDI++ run with the same (domain, N, seed); update-1 pseudo_boxes of every at-adapt run equals the ALDI++ value for its (domain, seed) (finding 2); at-replay has an empty unlabeled list.
6. No last.pt left; no weights kept.
7. Plan: bootstrap {1000, 20261030}; evaluation and manifest hashes equal R/runs/local/campaign/final_plan.json's.
8. After scoring: one .opened marker; 88 entries; `shared_resamples` passes over the four trees.

====================================================================
2. CORRECTED VALUES
====================================================================

- D:299: the part needing the unlabeled-stream components is 1 - share (distill_part / gain), not the share.
- D:238 "fourth local opening": by DEC:262, 329 and 361 the openings are 2026-11-03, 2026-11-06/07 and 2026-11-23, so AT is the fourth opening and the fourth local frozen plan (campaign, RQ5, revision, AT). Public notes say "each frozen plan was scored exactly once" (DEC:368).
- D:187 "MINIMAL (headline rule as written)", 36 runs: enough for the headline rule, not for the generalisation rule; that needs A + B + C, 43 runs, 88 scoring entries.
- D:142 "same labeled exposure per update as ALDI++": one distinct labeled target image per update, but two views of it. Labeled-target view-passes are 4,000 at 2,000 updates, against 2,000 in the ALDI++ arms and 1,000 image-passes for FT at N = 10 and 100 (500 updates x 2).
- D:152 gate "at least 1 pseudo box per image": ALDI++ logs average 10.9 to 13.5 per image over 2,000 updates (4 logs). The exact anchors are the update-1 counts of finding 2.
- D:324 "norms 7.8 to 9.2": in four ALDI++ adapt logs the median pre-clip norm is 9.15 to 9.43 and 35 to 41% of updates exceed the clip of 10; in replay_lighting_N100_s0 the median is 5.87 and 7.6% exceed it. The adapt arm is clipped about five times as often.
- D:148 "more than 1% skipped after update 50": the baseline in five ALDI++ logs is 0 (skips occur only within the first 3 updates).
- D:303 last sentence: "lowers mAP by d" only when d <= -0.005 with upper bound < 0; otherwise "the control reproduces all of AT's advantage within the interval".
- D:154: replaced by P2 to P5. D:159: four runs.
- D:307: "pre-registered before any AT result; rp is known in advance (0.051 to 0.062 at N = 10, 0.012 to 0.013 at N = 100), so the outcome depends on d_AT alone".

====================================================================
3. CONFIRMED
====================================================================

- D:295 restates the headline rule correctly: DEC:320, 343, 345 and A:396-415.
- Three common seeds exist: FT at N = 10 and 100 has seeds 0/1/2 for every shift in R/runs/local/campaign/scored/ (folders 009-014, 035-040, 065-070).
- Same nested subsets: `nested_rows` (R/scripts/bdd_pipeline/data.py:90-96) is used by FT (R/scripts/bdd_pipeline/training.py:68) and by the ALDI++ port (T:111).
- Stage names at-adapt / at-replay pass unrestricted: R/scripts/predict_frcnn.py:28-34, 61; R/scripts/freeze_evaluation_plan.py:55-57; R/scripts/evaluate_frcnn.py:79-97; R/scripts/bdd_pipeline/artifacts.py `load_checkpoint` checks schema and model contract only. AT runs are distinguishable from ALDI++ by `run.stage` in the plan, the labels and the scored metrics.
- A plan frozen today pairs with the three scored trees:
  - bootstrap constant at R/scripts/freeze_evaluation_plan.py:20;
  - resamples depend only on seed and image count (R/scripts/bdd_pipeline/evaluation.py:144-147);
  - the four evaluation hashes in the working tree equal those in R/runs/local/rq5/scored/frozen_plan.json (evaluate_frcnn.py 45fae894, evaluation.py 5455ddda, data.py cdc14465, model.py 5a0a6a5d).
- `row_rng(seed + 2, shift, n)` reproduces the ALDI++ share rows (D:281): my re-implementation matches all six rows, for example compound N = 100: 0.759 (0.619, 0.853).
- The AT control differs from the ALDI++ control only by the weak view (D:130): T:231 is the same strong call and T:112 the same switch.
- No frozen file is edited: the new package is outside the hash globs (T:129; R/scripts/bdd_pipeline/training.py:83).
- The pilot uses lighting val only, on the 2026-11-03 subset (T:113-117); step-0 value 0.2497 (DEC:267); gate formula at R/scripts/rq5_pilot_lock.py:45.
- H_ALDI++ is true at both budgets (DEC:380). 0.9996^2000 = 0.449. Run counts: 18 / 18 / 7 / 18 / 12 / 3 = 76 and A + B + C = 43.

====================================================================
4. VERDICT
====================================================================

No as written; yes after the fixes. The control-arm definition, the stage names, the scored-tree layout, the pairing and the headline rule itself need no change, and the existing rule can be evaluated exactly as written from blocks A + B with a new script around the pure functions. Before pre-registration: (1) replace D:295-306 by rule G and make block C mandatory, because the draft counts a non-adapting or harmful AT as confirmation and cannot realistically fail at N = 10; (2) replace D:147-154 by rule P, because the draft's gate has an unbounded debug loop, tests an outcome instead of the port and leaves the fallback to judgment; (3) fix the grid at A + B + C with one plan and no partial freeze; (4) keep the lambda_dis lock out of the hashed package; (5) adopt checklist F. Four decisions belong to the user now: stop or run when the N = 0 teacher degrades in the pilot (P5), the seconds-per-update threshold of the fallback, whether to add the six-run lambda_dis = 0 arm, and a tracking exception for a fourth scored directory.
