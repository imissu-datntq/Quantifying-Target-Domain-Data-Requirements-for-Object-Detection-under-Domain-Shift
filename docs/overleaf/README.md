# IEEE paper (Overleaf project)

English IEEE-format (IEEEtran, conference, two columns) paper of the study. It is one paper with three sources of numbers:

| Part of the paper | Where the numbers come from | Code and tables |
| --- | --- | --- |
| Curves, thresholds, the ALDI++ decomposition, matched passes, forgetting, COCO control | `docs/bao_cao_ket_qua_cap_nhat_2026-11-23.docx` | `scripts/analyze_campaign.py`, `scripts/analyze_rq5.py`; `docs/results/campaign/`, `docs/results/rq5/` (main) |
| Adaptive Teacher as a second method | `docs/results_direction2_vi.md` (main) | `scripts/bdd_at/`, `scripts/analyze_rq5_at.py`, `docs/results/at/` (branch `alt-2`) |
| Labeled instances, seed spread, source retention | `docs/results_direction1_vi.md` (main) | `scripts/analyze_instances.py`, `scripts/analyze_seed_spread.py`, `scripts/analyze_retention.py`, `docs/results/direction1/` (branch `alt-1`) |

No number is recomputed in the paper. The figures are byte-identical copies of the analysis outputs; refresh them, and the numbers,
whenever an analysis is rerun.

## Import into Overleaf

1. Zip this folder's contents (`main.tex` must be at the top level of the zip). `docs/overleaf_ieee.zip` is such a zip; rebuild it
   after any change here.
2. Overleaf: **New Project → Upload Project** → choose the zip.
3. Menu → Settings: **Compiler: pdfLaTeX**, **Main document: main.tex**. BibTeX runs automatically.

`IEEEtran.cls` and `IEEEtran.bst` are part of Overleaf's TeX Live, so they are not included.

## Layout

| Path | Content |
| --- | --- |
| `main.tex` | Preamble, notation macros, title, abstract, keywords, section includes |
| `sections/01_introduction_related.tex` | I. Introduction, II. Related work |
| `sections/02_data_method.tex` | III. Data and evaluation protocol, IV. Method (detector, schedule, ladder, metrics, ALDI++ and Adaptive Teacher with their replay arms, source retention, design of the instance and seed-spread analyses, which rules were written when) |
| `sections/03_main_results.tex` | V. Main result: the control-arm decomposition on two methods, VI. Target accuracy versus source retention |
| `sections/04_curves_thresholds.tex` | VII. Data-efficiency curves, VIII. Labeled-budget thresholds, IX. What the curves depend on: labeled instances and the choice of subset |
| `sections/05_secondary_discussion_conclusion.tex` | X. Control: COCO initialization, XI. Discussion, XII. Limitations, XIII. Conclusion |
| `sections/06_appendix.tex` | Appendix: reproducibility |
| `references.bib` | Bibliography (ALDI cited as arXiv:2403.12029 only) |
| `figures/` | The eleven figures listed below |

## Figures

| File | Shows | Copied from |
| --- | --- | --- |
| `rq5_lighting.png`, `rq5_compound.png`, `rq5_weather.png` | ALDI++, replay and FT against the labeled budget, per shift | `docs/results/rq5/` |
| `recovery_lighting.png` | Recovery curve, lighting, 3-epoch ceiling | `docs/results/campaign/` |
| `recovery_lighting_e12.png`, `recovery_compound_e12.png` | Recovery against the 12-epoch ceiling | `docs/results/campaign/` |
| `retention_lighting.png`, `retention_compound.png`, `retention_weather.png` | Target recovery against source retention, per shift | `docs/results/direction1/retention/` (branch `alt-1`) |
| `instance_recovery.png` | Per-class recovery against images and against labeled instances | `docs/results/direction1/instances/` (branch `alt-1`) |
| `seed_spread_reliable.png` | SD of reliable mAP over the three sampling seeds against N | `docs/results/direction1/seed_spread/` (branch `alt-1`) |

A figure file that no section includes does no harm in Overleaf.

## Before submission

- The author block in `main.tex` is a placeholder.
- Author lists, venues and pages in `references.bib` were checked against CVF open access, arXiv, Springer and NeurIPS
  proceedings on 2026-11-23. ALDI stays cited as arXiv:2403.12029 only, by the authors' choice.
