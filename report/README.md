# IEEE Project Report

The two-column conference paper is in `main.tex`. It uses the generated
`results.tex` tables and the images in `figures/`. The preprocessing and
recommendation pipeline diagrams share a TikZ style in `main.tex`. The
compiled submission is [report.pdf](../report.pdf).

## Compile

From this directory, run `pdflatex main.tex` twice, or run
`tectonic main.tex`. You can also upload `main.tex`, `results.tex`, and the
`figures/` folder to Overleaf and select `main.tex` as the main document.
The report should be at least six pages.

## Refresh data and figures

Use the [rebuild instructions](../README.md#rebuild-from-the-original-goodreads-dataset)
to generate the local Goodreads model. Then run the
[report commands](../README.md#report-experiments) from the project root.
They rerun the work-level ablation, export the tables and charts, and capture
the GUI using the same sample reader as the evaluation table.

The [reproduction note](reproduction.md) records the archive checksums and
compares the edition- and work-level runs.
