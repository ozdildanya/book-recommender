# IEEE Project Report

`main.tex` is an IEEE **conference**-format, two-column report (10 pt) that satisfies
the guide's required structure and content:

- Title, Abstract (with keywords), Introduction, Dataset Description, Methodology,
  System Design, Experimental Results and Evaluation, Discussion, Conclusion and
  Future Work, Acknowledgement, References (7 IEEE-style entries)
- 6 figures: preprocessing workflow, recommendation pipeline, real GUI screenshot,
  performance comparison, per-user Precision@5 distribution, ablation chart (the
  last three are drawn with `pgfplots`/TikZ inside `main.tex`, so no extra image files
  are needed)
- 9 tables: dataset summary, sample book content, parameter settings, software
  components, performance evaluation, sample recommendations, per-user metrics,
  content-field ablation, item-to-item example
- All numbers are taken from the actual computed artifacts in `../artifacts/`.

## Compile

Upload this folder (or `report-overleaf.zip`) to Overleaf and compile with `pdflatex`,
or locally:

```powershell
pdflatex main.tex
pdflatex main.tex
```

Run `pdflatex` twice so references and cross-references resolve. `pgfplots` and TikZ
are part of the standard Overleaf/TeX Live installation.

## Length

The report is well over the guide's six-page minimum. If your compiled PDF still shows
fewer than six pages, check that all three PNG files in `figures/` were uploaded and
that the compiler is `pdflatex` with the `IEEEtran` class.

## Before submitting

1. Check the author names and affiliation in the `\author` block; add a second email
   line if both authors need individual addresses.
2. (Optional) To regenerate the GUI screenshot with a different user, run
   `python capture_gui.py` from the project root.
3. To regenerate the ablation numbers, run `python -m src.ablation` from the project
   root; it writes `artifacts/ablation.csv`.
