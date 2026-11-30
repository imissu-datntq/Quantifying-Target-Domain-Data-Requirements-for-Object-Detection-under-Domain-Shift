# IEEE paper, 8-page version (Overleaf project)

This folder is the **short version** of the paper: IEEEtran conference format, written to fit the usual limit of
8 pages including references. The **full, detailed version** (about 19,600 words, 33 tables, 11 figures) is in
`docs/overleaf/` and is the source of every number here. No number was recomputed for this version.

## Upload to Overleaf

1. Zip the contents of this folder so that `main.tex` is at the top level of the zip.
2. Overleaf: **New Project → Upload Project** → choose the zip.
3. Menu → Settings: **Compiler: pdfLaTeX**, **Main document: main.tex**. BibTeX runs automatically.

`IEEEtran.cls` and `IEEEtran.bst` are part of Overleaf's TeX Live, so they are not included.

## Contents

| Path | Content |
| --- | --- |
| `main.tex` | The whole paper in one file. Preamble, macros, title, author placeholder, abstract and keywords are identical to `docs/overleaf/main.tex`. |
| `references.bib` | Copy of `docs/overleaf/references.bib` (11 references; ALDI cited as arXiv:2403.12029 only). |
| `figures/` | `rq5_lighting.png`, `retention_lighting.png`, `recovery_lighting.png`, copied unchanged from `docs/overleaf/figures/`. |

## The page count has not been checked

No TeX installation was available, so this version **was not compiled locally**. It was written to a budget instead
(running text of at most 4,400 words including the abstract, 7 tables of which 1 is full width, 3 figures at column
width, 11 references). **Check the page count on Overleaf.** If it runs over 8 pages, cut in this order:

1. Table VII (seed-spread slopes): give the three slopes in one sentence in Section VII-B.
2. The "Same pool size (RQ4)" and "COCO initialization" paragraphs in Section VI: shorten each to one sentence.
3. Fig. 3 (`recovery_lighting.png`): Table VI already carries the thresholds.
4. Limitation 7 in Section VIII (the label release) and the last sentence of limitation 2 (the ceiling of the schedule).
5. Section III-G (which rules preceded which data): keep the first and the last sentence and point to the extended version.
6. The table note of Table III (Adaptive Teacher against the source model): the text already states the reading.

Do not cut the caveats inside the claim box, the Adaptive Teacher paragraph in Section III-D, or the
"neither show nor exclude" sentence in Section VII-A; the claims depend on them.

## Before submission

- The author block in `main.tex` is a placeholder.
- After any change to the full paper's numbers, update this version by hand; nothing is generated automatically.
