# Content-Based Book Recommendation System (Data Mining Project)

Implements the instructor guide: TF-IDF content features, cosine similarity,
personalised top-5 recommendations, 80/20 evaluation with **Precision@5,
Recall@5 and MAP@5**, and a Tkinter GUI.

## Source data

The original Goodreads JSONL files stay on the D: drive and are **streamed**,
never loaded whole:

| File | Size | Records |
|---|---|---|
| `goodreads_books_history_biography.json` | 1.4 GB | 302,935 |
| `goodreads_interactions_history_biography.json` | 10.6 GB | 31,479,229 |
| `goodreads_reviews_history_biography.json` | 2.2 GB | 2,066,193 |

## Workflow

```powershell
# from this folder (book-recommender)

# 1. Stream the big files -> small cleaned subset in data/processed (~50-100 MB)
python scripts/prepare_data.py

# 2. Build TF-IDF vectors, evaluate, save model/figures to artifacts/
python -m src.train_evaluate

# 3. Launch the GUI
python -m src.gui
```

Requirements: Python 3.10+, `numpy`, `scikit-learn`, `scipy`, `matplotlib`,
`joblib` (see `requirements.txt`). The GUI uses the standard-library `tkinter`.

## How it works

1. **Downsampling** (`scripts/prepare_data.py`): keeps the 5,000 most-rated books
   with usable descriptions, then the 600 users with the most positive
   interactions (>= 4 stars), up to 80 interactions per user and up to 60,000
   reviews. Only streaming passes are used, so memory stays low.
2. **Preprocessing** (`src/data_utils.py`): missing values -> empty strings,
   duplicate book IDs removed, HTML/punctuation stripped, lowercased,
   tokenised, English stopwords removed.
3. **Vectorization** (`src/recommender.py`): TF-IDF (1-2 grams, sublinear TF,
   L2 normalised) over title, shelves/genres, authors, publisher, year and
   description.
4. **Similarity**: cosine similarity between a user profile (mean TF-IDF vector
   of their highly rated books) and every book vector.
5. **Recommendation**: rank candidates, exclude already-interacted books,
   return the top 5. An item-to-item method is also provided.
6. **Evaluation** (`src/evaluation.py`): per-user 80/20 split of positive
   interactions; Precision@5, Recall@5 and MAP@5; popularity baseline for
   comparison.

## Outputs

- `data/processed/*.jsonl` - small cleaned dataset + `dataset_stats.json`
- `artifacts/model.joblib` - fitted model, books and user histories (used by GUI)
- `artifacts/metrics.json`, `metrics.csv` - evaluation results
- `artifacts/sample_recommendations.csv` - sample output for the report
- `artifacts/dataset_summary.csv` - dataset description table
- `artifacts/figures/pipeline.png` - recommendation pipeline figure
- `artifacts/figures/performance.png` - performance comparison chart

These artifacts supply the figures, tables and GUI screenshot required by the
IEEE report. A real GUI screenshot is already saved in `report/figures/`; regenerate
it with `python capture_gui.py` if you want a different sample user.

## Repository contents

`data/processed/` and `artifacts/` are **not committed** (they contain ~46 MB of
generated data). Run the workflow above to recreate them. The raw Goodreads files are
also not included; update `RAW_DIR` in `config.py` if they live elsewhere on your
machine. The content-field ablation can be reproduced with `python -m src.ablation`.
