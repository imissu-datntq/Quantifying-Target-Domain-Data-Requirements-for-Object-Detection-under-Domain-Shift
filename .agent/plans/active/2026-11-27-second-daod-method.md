# ExecPlan: a second DAOD method with its own replay arm (direction 2, branch `alt-2`)

- **Status:** recon done, design in progress (2026-11-27). No code, no GPU job, no held-out label read yet.
- **Branch:** `alt-2`, created from `main` at `407d60d` on 2026-11-27. The user said it will **not** be merged into `main` (like `alt-1`).
- **Approval gates still closed:** any GPU job (pilot, grid) and the one-shot scoring (a fourth opening of the held-out labels). Planning does not open them (`.agent/PLANS.md`).

## Purpose and observable outcome

The lecturer's follow-up, direction 2 (quoted by the user on 2026-11-27):

> "1 phương án nữa, hơi tốn kém, là phương pháp DAOD thứ hai kèm nhánh replay riêng. Adaptive Teacher hoặc MIC (trong related work). Nâng từ 'ALDI++ thế nào' thành 'các phương pháp mean-teacher nói chung thế nào'."

Today the headline (most of the small-budget advantage of domain adaptation over fine-tuning is not adaptation) rests on one method, ALDI++. This branch repeats the same decomposition (adapt, replay, fine-tuning) for a second mean-teacher method, with a replay arm built from that method's own recipe.

**Done means:** the second method's adapt and replay arms are trained, predicted, frozen in one plan and scored once; the existing headline rule is evaluated for it exactly as written; a pre-registered generalisation rule says what may be claimed about "mean-teacher methods"; a result note and a cross-method table exist.

## Context (what the recon established)

Full notes of the six recon agents are in `2026-11-27-second-daod-method-notes/` (three read the local code, three researched the web; every claim there carries a file:line or a URL).

- **Nothing existing is retrained.** The source model (`runs/local/source/source_seed0/best.pt`), every fine-tuning run and every ALDI++ run are reused. New runs pair with the existing scored outputs if they use the same nested subsets, seeds and the bootstrap of the frozen plans (seed 20261030, 1,000 resamples).
- **Frozen code.** `scripts/bdd_adapt/` and `scripts/bdd_pipeline/` record their own SHA256 per run and stay byte-identical. The second method lives in a new package that imports from both. `bdd_adapt/train.py` is one monolithic `train()`, so the new package needs its own loop.
- **Run identity has no method field** (`scripts/predict_frcnn.py:28-34`). A second method that reused the stage names `adapt`/`replay` would be indistinguishable from ALDI++ in a plan and in the scored metrics. It needs its own stage names or a strictly separate scored tree (see `map_analysis-claims.md` section 6, `map_drivers-scoring.md` section 3).
- **Measured cost of ALDI++ on this machine:** adapt 0.60 s/update, replay 0.25 s/update, about 3.5 to 7 minutes of prediction overhead per run; the 46-run grid took 21.1 h, the pilot 5.1 h, scoring 94 entries 2.2 h on CPU.
- **Minimal runs for the headline rule as written:** adapt and replay at N = 10 and 100, three shifts, seeds 0/1/2 in both arms = 36 runs (the rule counts seeds common to adapt, replay and FT).

### Adaptive Teacher against MIC (from the web research)

- **MIC (detection variant)** is SADA adversarial alignment plus an EMA teacher plus one extra student pass on a patch-masked target image with hard pseudo-labels. Our ALDI++ port already applies the same masking (ratio 0.5, 32 px) to the unlabeled student view. Without the unlabeled stream MIC keeps only supervised training with weak augmentation, so its replay arm collapses to roughly fine-tuning with source replay. ALDI's re-implementation of MIC also carries two code defects (an inert quality weight and domain-independent SADA image labels).
- **Adaptive Teacher (AT)** differs from ALDI++ in three ingredients: hard pseudo-labels with classification and objectness losses only (no box regression on pseudo-labels), an image-level domain discriminator with gradient reversal (ALDI++ has no alignment), and a labeled stream fed in both a weak and a strong view. Its replay arm (weak and strong labeled views, random erasing, EMA 0.9996, no pseudo-labels, no discriminator input from unlabeled images) is a different experiment from ALDI++'s replay arm.
- **Precedent for "its own control arm":** ALDI, App. A.7 ("method-specific source-only models").
- **Risks found:** AT's discriminator is known to diverge at weight 0.1 (ALDI's R50-FPN re-implementation uses 0.01 on FPN `p2`); 2PCNet reports AT below source-only on BDD100K day to night; the AT authors select the best checkpoint by hand, which our keep-the-final-update protocol does not allow.

## Decisions so far

- **Method: Adaptive Teacher** (recommended by the coordinator, confirmed by the user on 2026-11-27: "chọn Adaptive Teacher, tiếp tục"), following ALDI's R50-FPN re-implementation recipe in the same way the ALDI++ port follows ALDI's configs. Reason: it is the more distinct second method and has a meaningful replay arm of its own; MIC overlaps with ALDI++ and has a degenerate replay arm.
- Everything else (replay-arm definition, hyperparameters, pilot rule, grid, generalisation rule) is decided in the design step below and recorded in `.agent/DECISIONS.md` **before** any run exists.

## Design after review (coordinator's synthesis, 2026-11-28)

Base: `…-notes/design_AT.md`. Changes below come from the two reviews (`review_AT_protocol-claims.md`, `review_AT_fidelity-feasibility.md`); where they are adopted verbatim the review holds the full text. Nothing here is a rule until it is written into `DECISIONS.md`, which happens after the user answers the open decisions and before any run.

**Kept from the draft:** stages `at-adapt` / `at-replay`; new package `scripts/bdd_at/`; same streams, seeds, nested subsets, 2 + 2 images, LR 1e-3, warmup 50, clip 10, AMP, EMA 0.9996, T = 2,000 with max(T, 2N); threshold 0.8, hard labels, classification and objectness losses only, weight 1.0; discriminator of four 3x3 convolutions on FPN P2 (key "0") with gradient reversal −1, fed weak source (label 0) and weak unlabeled target (label 1); labeled target images are never a discriminator input; the replay arm has no pseudo-labels and no discriminator (option R0); final EMA teacher kept.

**Changed:**
1. **Discriminator weight: 0.1 fixed** (the paper's value), replaced by 0.01 only if a 0.1 pilot run raises a non-finite loss or skips more than 1% of its updates after update 50. No selection on val mAP. Reason: at 0.01 with LR 1e-3 and 2,000 updates the discriminator barely trains, and the draft's tie-break would have locked it (fidelity review, finding 1).
2. **Pilot (rule P, adapted):** `at-adapt`, lighting, seed 0, N in {0, 100}, weight 0.1, 2,000 updates, teacher on the fixed 1,000-image lighting-val subset every 500 updates; two more runs at 0.01 only if 0.1 is set aside for instability. Port checks that do not depend on how well AT works: step-0 teacher within 0.001 of 0.2497; pseudo boxes at update 1 equal 21; test suite passes at the recorded hashes. A failed port check is a defect: fix with a failing test first, repeat the pilot, record it. Nothing else justifies a repeat. A 3-minute GPU micro-run with AMP precedes the pilot (finite losses, non-zero discriminator gradients, speed, memory, resume).
3. **Liveness of the alignment term, three classes from the training log:** "untrained", "discriminator wins", "contested". Only "contested" may be described as active alignment; otherwise the arm is named "AT recipe with ineffective alignment".
4. **Generalisation rule G replaces the draft's F3** (protocol review, rule text G0 to G9): per-cell status (missing, no advantage, undetermined, supported, contradicted, inconclusive); stream label from adapt − replay (adds, harms, none); positive control at N = 0; verdict per budget REPLICATED / NOT REPLICATED / NO ADVANTAGE / NOT DETERMINED / NOT A TEST. An AT whose unlabeled stream hurts, or that shows no unsupervised gain, is **not** counted as a second confirmation. Published with the result: share > 0.5 is the same as (adapt − replay) < (replay − FT), so at N = 10 the rule can hardly fail; N = 100 is the informative budget.
5. **Grid fixed at blocks A + B + C: 43 runs** (N = 100, 10, 0), one plan, no partial freeze, 88 scoring entries. Block C is mandatory (rule G needs the N = 0 control). About 23 h of GPU at the estimated 1.05 to 1.15 s/update, 28 h at the pessimistic rate.
6. **No policy value inside the hashed package:** the grid driver reads the locked weight from `runs/local/at/pilot_lock.json` and the trainer records the value and that file's sha256.
7. **Skipped update** is defined by a drop of the GradScaler scale (covers the discriminator); one backward per pass (peak about 4.9 GiB); pseudo boxes kept in the model frame with a geometry guard; teacher and student forwards in the same autocast context.
8. **Tests:** the draft's list plus the fifteen of the fidelity review (finding 12); CPU smoke from the real source checkpoint so that pseudo boxes exist.
9. **Failure handling:** a non-finite loss is not retried; the run is recorded as failed and its cell has fewer seeds. Crashes are resumed from `last.pt`.
10. **Pre-freeze checklist F** of the protocol review is adopted as written.
11. **Disclosures added:** loss weights follow the AT paper, not ALDI's batch-share weighting; discriminator sees weak source only; discriminator outside the EMA; labeled target images get two views per update (4,000 view-passes against 2,000 for ALDI++); the two control arms differ only by the weak labeled view, so this is a replication with a different unlabeled-stream mechanism, not an independent control.

**Open decisions for the user (asked 2026-11-28):**
- If the pilot shows AT lowering lighting-val mAP at N = 0 by more than 0.005: stop and report (coordinator's recommendation), or run the grid and let rule G word it as "not a test".
- Whether to add six runs with the discriminator off (`at-adapt`, weight 0, seed 0, N in {10, 100}, three shifts; about 2.3 h) to separate pseudo-labels from alignment. Without them nothing may be said about the discriminator's contribution.
- Confirmation of the 43-run grid (comes with the GPU go-ahead).

## Ordered work

1. [x] Check `main` for new commits (none; `origin/alt-1` is the only new remote branch), create `alt-2`.
2. [x] Recon: map the ALDI++ port, the run and scoring machinery and the analysis; research AT, MIC and ALDI's re-implementations (workflow `wf_fbd6e32b-61a`, 6 agents).
3. [x] Design: AT design drafted, attacked by two independent reviewers, synthesised above (2026-11-28).
4. [ ] Pre-registration: `DECISIONS.md` entry (method, deviations, replay arm, pilot rule, grid, analysis and generalisation rules), written before any run.
5. [ ] Implementation in a new package with tests and a CPU smoke test (no GPU).
6. [ ] **Gate (user):** GPU pilot on lighting val.
7. [ ] **Gate (user):** GPU grid.
8. [ ] **Gate (user):** freeze one plan, score once (fourth opening of held-out labels).
9. [ ] Analysis script, cross-method table, result note, `docs/results/` copy.

## Progress

- 2026-11-27 09:40: `git fetch`; `main` = `origin/main` = `407d60d`. Branch `alt-2` created.
- 2026-11-27 09:43: recon and design workflow launched (run `wf_fbd6e32b-61a`).
- 2026-11-27 09:58: the six recon agents finished; their notes are saved in `2026-11-27-second-daod-method-notes/`.
- 2026-11-27 10:05: checkpoint commit `65e07d1` (this file, the notes, `HANDOFF.md`, `TODO.md`). Design agents still running.
- 2026-11-27 10:10: the user chose Adaptive Teacher. The MIC design is dropped; only the AT design and its review continue.
- 2026-11-27 10:13: the AT design agent returned (`2026-11-27-second-daod-method-notes/design_AT.md`, a draft, not yet reviewed); the first workflow was stopped to drop the MIC design. Two independent reviewers (protocol and claims; fidelity and feasibility) were launched on the AT design (workflow `wf_7561bd7f-c5f`).
- 2026-11-27 10:26: **paused at 92% of the 5-hour usage** (user instruction; reset at 12:40). The review workflow was stopped before either reviewer returned, so the AT design is still unreviewed. Next step after the reset: relaunch the two reviews (script kept at `~/.claude/projects/<this project>/c6089a74-5691-4aea-bd1c-78c3de66fb6b/workflows/scripts/alt2-at-design-review-wf_7561bd7f-c5f.js`; its two prompts are the lenses "protocol, replay arm and claims" and "fidelity, torchvision feasibility and cost"), then revise the design, write the rules into `DECISIONS.md`, then implement.
- 2026-11-27 13:10: both reviews returned after the reset and were saved (`af55178`). Each found one blocker in the rules (generalisation rule counted a non-adapting AT as confirmation; pilot gate had no exit and the weight tie-break would lock an untrained discriminator); no code-level blocker.
- 2026-11-28 00:50: synthesis written into this plan; open decisions put to the user. User's usage rule for now: stop at 50% of the 5-hour window (weekly usage 81%, reset Monday 2026-11-30 00:00).
- 2026-11-27: usage rule from the user: pause when the 5-hour usage reaches 90% and continue after the reset. The status line records the limits in `~/.claude/statusline-cache/rate-limits.json`; commit a checkpoint before every pause.

## Recovery

- **If the session ends here:** recon, design and reviews are done and saved. Next: get the user's answers to the open decisions, write the `DECISIONS.md` entry from "Design after review" (rule texts G, P and checklist F are in `review_AT_protocol-claims.md`), then implement `scripts/bdd_at/` with the tests listed in the design and in `review_AT_fidelity-feasibility.md` finding 12.
- The workflow journal with the raw agent outputs is outside the repo and may not survive: `~/.claude/projects/<this project>/c6089a74-5691-4aea-bd1c-78c3de66fb6b/subagents/workflows/wf_fbd6e32b-61a/journal.jsonl`.

## Findings outside this branch's scope (for the user)

- **ALDI's venue is TMLR (03/2025), not CVPR 2024.** `README.md:79`, `.agent/DECISIONS.md:161` and `:294`, `docs/results_rq5_vi.md:3` and `:21` and `scripts/bdd_adapt/__init__.py:3` say "CVPR 2024"; `docs/overleaf/references.bib:27` lists it as a 2024 arXiv preprint. `HANDOFF.md` had this as an open item. Official BibTeX: `research_aldi-reimpl.md` section 7. Not changed here (`bdd_adapt/` is hash-frozen; the other files are on `main`).
- **A close related work to cite:** Zhang, Xu, Agrawal, "Simple Supervision Is Hard to Beat: A Bitter Lesson from Sparse Target Labels in Domain-Adaptive Object Detection", arXiv:2606.30795 (reported by the research agent; not read by the coordinator).
