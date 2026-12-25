# Content-Based Book Recommendation System (Data Mining Project)

Implements the instructor guide: TF-IDF content features, cosine similarity,
personalised top-5 recommendations, 80/20 evaluation with **Precision@5,
Recall@5 and MAP@5**, and a Tkinter GUI.

## Repository layout

```text
book-recommender/
├── scripts/prepare_data.py     # Build the Goodreads sample
├── src/                       # Recommender, evaluation, GUI and demo
├── tests/                     # Work grouping and evaluation checks
├── report/                    # LaTeX source, generated tables and figures
├── report.pdf                 # Compiled IEEE paper
├── capture_gui.py             # Refresh the report's GUI screenshot
├── config.py                  # Shared paths and experiment settings
└── requirements*.txt          # Dependencies and pinned Windows environment
```

Local runs populate `data/raw/`, `data/processed/`, and `artifacts/`. The first
two hold the original archives and the prepared sample. Training writes the
GUI's fitted model and the evaluation outputs under `artifacts/`. The report
refresh commands update the tables and figures in `report/` from those outputs.

## Setup

Run these PowerShell commands from the repository root. The locked environment
uses Python 3.14.6 on Windows. Use a Python installation with Tkinter.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-lock.txt
& $python -B -c "import tkinter; print(tkinter.TkVersion)"
```

If you already use [uv](https://docs.astral.sh/uv/getting-started/installation/),
`uv venv --python 3.14.6 .venv` and `uv pip sync requirements-lock.txt` are an
optional way to create the same environment.

## Run from the files you have

### Fictional demo

```powershell
& $python -B -m src.gui --demo
```

The demo fits the recommender on a small fictional catalog in memory. Click
**Sample user**, then **Recommend**, or switch to **Similar to a book** and
search for a title such as `The Cold Harbor`.

### Local fitted model

Put your compatible `model.joblib` in `artifacts/` and launch the GUI. It
contains the fitted recommender, book catalog, and user histories. Reuse the
Python and dependency versions from the run that produced it.

```powershell
& $python -B -m src.gui
```

Enter a short user number (`1`–`600`) or a full Goodreads user ID, then click
**Recommend**. Click **Sample user** to fill in a valid number automatically.
Older saved edition-level models open with an edition-level label.

### Local processed dataset

With `books.jsonl`, `interactions.jsonl`, `reviews.jsonl`, and
`dataset_stats.json` in `data/processed/`, build and evaluate the model once,
then launch the GUI. Rerun preparation if the files predate work-ID support.

```powershell
& $python -B -m src.train_evaluate
& $python -B -m src.gui
```

### Rebuild from the original Goodreads dataset

Download the History & Biography subset of the
[UCSD Goodreads Book Graph](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html#datasets).
The project uses these three archives from the dataset authors.

| Official download | Extracted size (approx.) | Records |
|---|---:|---:|
| [goodreads_books_history_biography.json.gz](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_books_history_biography.json.gz) | 1.4 GB | 302,935 |
| [goodreads_interactions_history_biography.json.gz](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_interactions_history_biography.json.gz) | 10.6 GB | 31,479,229 |
| [goodreads_reviews_history_biography.json.gz](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_reviews_history_biography.json.gz) | 2.2 GB | 2,066,193 |

The compressed archives total about 2.75 GB. Save them to `data/raw/` for the
preparation script to read directly. The PowerShell commands below skip
completed files and resume partial downloads.

```powershell
$source = 'https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre'
New-Item -ItemType Directory -Force data/raw | Out-Null
foreach ($kind in 'books', 'interactions', 'reviews') {
    $name = "goodreads_${kind}_history_biography.json.gz"
    $target = "data/raw/$name"
    if (Test-Path -LiteralPath $target -PathType Leaf) { continue }
    curl.exe --fail --location --retry 3 --continue-at - --speed-limit 65536 --speed-time 30 --output "$target.part" "$source/$name"
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $name" }
    Move-Item -LiteralPath "$target.part" -Destination $target
}
Get-FileHash -Algorithm SHA256 -Path 'data/raw/*.json.gz'
```

Run preparation, training, and evaluation with the defaults used in the report.
Preparation streams the raw data, including two passes over the interactions
archive. Training compares editions with distinct works using 80/20 splits and
seed `42`, and saves the fitted work-level model for later GUI sessions.

```powershell
& $python -B scripts/prepare_data.py
& $python -B -m src.train_evaluate
& $python -B -m src.gui
```

For data stored elsewhere, pass `--raw-dir 'path/to/raw-files'` to
`scripts/prepare_data.py`. Each input can be an archive, an extracted `.json`
file, or an extracted `.json` file inside a folder with the same name. The
script prefers the archive when both forms are present.

## How it works

1. **Downsampling** (`scripts/prepare_data.py`): keeps the 5,000 most-rated books
   with usable descriptions, then the 600 users with the most positive
   interactions (>= 4 stars), up to 80 interactions per user and up to 60,000
   reviews. Only streaming passes are used, so memory stays low.
2. **Preprocessing** (`src/data_utils.py`): missing values -> empty strings,
   duplicate book IDs removed, HTML/punctuation stripped, lowercased,
   tokenised, English stopwords removed. The preparation script also filters
   reading-status, ownership, and format variants from Goodreads shelves.
3. **Work grouping**: choose the most-rated sampled edition for each work and
   keep one interaction per reader and work, using the reader's highest rating.
4. **Vectorization** (`src/recommender.py`): TF-IDF (1-2 grams, sublinear TF,
   L2 normalised) over title, shelves/genres, authors, publisher, year and
   description.
5. **Similarity**: cosine similarity between a user profile (mean TF-IDF vector
   of their highly rated books) and every book vector.
6. **Recommendation**: rank candidates, exclude already-interacted works,
   return the top 5. An item-to-item method is also provided.
7. **Evaluation** (`src/evaluation.py`): per-user 80/20 split of positive
   interactions, Precision@5, MAP@5, recall at four cut-offs, and comparisons
   with edition-level evaluation and a popularity baseline.

## Outputs

- `data/processed/*.jsonl` - small cleaned dataset + `dataset_stats.json`
- `artifacts/model.joblib` - fitted model, books and user histories (used by GUI)
- `artifacts/metrics.json`, `metrics.csv` - evaluation results
- `artifacts/sample_recommendations.csv` - sample output for the report
- `artifacts/dataset_summary.csv` - dataset description table
- `artifacts/figures/pipeline.png` - recommendation pipeline figure
- `artifacts/figures/performance.png` - performance comparison chart

## Report experiments

After training, run the following to evaluate the feature variants and refresh
the report tables and figures. Capture the screenshot from a desktop session.

```powershell
& $python -B -m src.ablation
& $python -B -m src.report_assets
& $python -B capture_gui.py
```

See [reproduction results](report/reproduction.md) for the dataset fingerprints,
aggregate metrics, and validation status. See [report build instructions](report/README.md)
to regenerate the IEEE PDF.

Git ignores the raw data, processed records, and generated artifacts. Keep
those files local. The model includes Goodreads metadata and user histories,
and the dataset authors provide the files for academic use and ask users to
avoid redistributing them. [Dataset terms](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)
