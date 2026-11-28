"""
Build the TF-IDF content model, run the 80/20 evaluation and save artifacts.

Run from the project root:
    python -m src.train_evaluate
"""

from __future__ import annotations

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import joblib

from config import (ARTIFACT_DIR, DATA_SUMMARY_PATH, FIGURE_DIR, METRICS_CSV_PATH,
                    METRICS_PATH, MIN_RATING, MODEL_PATH, PER_USER_PATH,
                    SAMPLE_REC_PATH, STATS_PATH, TEST_RATIO, TOP_N)
from src.data_utils import (build_user_history, deduplicate_books, load_all,
                            train_test_split)
from src.evaluation import evaluate, popularity_baseline
from src.recommender import ContentBasedRecommender


def ensure_dirs() -> None:
    for path in (ARTIFACT_DIR, FIGURE_DIR):
        os.makedirs(path, exist_ok=True)


def make_pipeline_figure(path: str) -> None:
    """Draw the content-based filtering pipeline (figure for the report)."""
    fig, ax = plt.subplots(figsize=(12, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis("off")

    steps = [
        (0.3, "Goodreads\nJSONL\n(~14 GB)"),
        (2.6, "Streamed\nsubset\n(~50 MB)"),
        (4.9, "Cleaned\ntext\nfeatures"),
        (7.2, "TF-IDF\nvectors"),
        (9.5, "Cosine\nsimilarity"),
    ]
    for x, label in steps:
        box = FancyBboxPatch((x, 1.2), 1.8, 1.6,
                             boxstyle="round,pad=0.12,rounding_size=0.12",
                             linewidth=1.4, edgecolor="#264653",
                             facecolor="#e9c46a")
        ax.add_patch(box)
        ax.text(x + 0.9, 2.0, label, ha="center", va="center",
                fontsize=9.5, color="#264653")

    for i in range(len(steps) - 1):
        x_start = steps[i][0] + 1.8
        arrow = FancyArrowPatch((x_start + 0.05, 2.0), (steps[i + 1][0] - 0.05, 2.0),
                                arrowstyle="-|>", mutation_scale=14,
                                linewidth=1.4, color="#264653")
        ax.add_patch(arrow)

    ax.text(6.0, 3.4, "Content-Based Recommendation Pipeline",
            ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(6.0, 0.55,
            "User profile = mean TF-IDF vector of highly rated books  ->  "
            "rank unseen books by cosine similarity  ->  top 5",
            ha="center", va="center", fontsize=9.5, color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_performance_figure(path: str, metrics: dict) -> None:
    """Bar chart comparing the content model with the popularity baseline."""
    labels = ["Precision@5", "Recall@5", "MAP@5"]
    keys = ["precision_at_5", "recall_at_5", "map_at_5"]
    model = [metrics["content_based"][k] for k in keys]
    baseline = [metrics["popularity_baseline"][k] for k in keys]

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - width / 2 for i in x], model, width, label="Content-based (TF-IDF)",
           color="#2a9d8f")
    ax.bar([i + width / 2 for i in x], baseline, width, label="Popularity baseline",
           color="#e76f51")
    ax.set_ylabel("Score")
    ax.set_title("Recommendation performance (80% train / 20% test)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(model + baseline) * 1.25, 0.05))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bars in (ax.containers[0], ax.containers[1]):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_distribution_figure(path: str, metrics: dict) -> None:
    """Histogram of per-user Precision@5 (computed, not estimated)."""
    values = list(metrics["per_user"]["precision"].values())
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.hist(values, bins=10, range=(0, 1), color="#2a9d8f", edgecolor="white")
    mean = sum(values) / len(values)
    ax.axvline(mean, color="#c0392b", linestyle="--", linewidth=1.6,
               label=f"mean = {mean:.3f}")
    ax.set_xlabel("Precision@5 per user")
    ax.set_ylabel("Number of users")
    ax.set_title("Distribution of Precision@5 over 600 users")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    ensure_dirs()
    print("Loading processed dataset ...", flush=True)
    books, interactions, reviews = load_all()
    books = deduplicate_books(books)

    print("Building TF-IDF content vectors and cosine similarity ...", flush=True)
    recommender = ContentBasedRecommender(books)
    print(f"  books: {len(recommender.books):,}  |  features: "
          f"{len(recommender.vectorizer.vocabulary_):,}", flush=True)

    train_positive, train_seen, test_positive = train_test_split(
        interactions, test_ratio=TEST_RATIO, min_rating=MIN_RATING)

    print("Generating top-5 recommendations ...", flush=True)
    model_recs = {}
    model_scores = {}
    for user, positives in train_positive.items():
        profile = recommender.profile_from_ratings(positives, min_rating=MIN_RATING)
        ranked = recommender.recommend_for_profile(
            profile, exclude_ids=train_seen[user], top_n=TOP_N)
        model_recs[user] = [bid for bid, _ in ranked]
        model_scores[user] = ranked

    def rating_count(book: dict) -> int:
        try:
            return int(float(book.get("ratings_count") or 0))
        except (TypeError, ValueError):
            return 0

    popularity_rank = [b["book_id"] for b in sorted(
        books, key=rating_count, reverse=True)]
    baseline_recs = popularity_baseline(train_seen, popularity_rank, TOP_N)

    model_metrics = evaluate(model_recs, test_positive, TOP_N)
    baseline_metrics = evaluate(baseline_recs, test_positive, TOP_N)
    metrics = {
        "users_evaluated": model_metrics["users_evaluated"],
        "content_based": {k: model_metrics[k] for k in
                          ("precision_at_5", "recall_at_5", "map_at_5")},
        "popularity_baseline": {k: baseline_metrics[k] for k in
                                ("precision_at_5", "recall_at_5", "map_at_5")},
        "train_ratio": 1 - TEST_RATIO,
        "test_ratio": TEST_RATIO,
        "min_positive_rating": MIN_RATING,
        "top_n": TOP_N,
    }

    per_user_rows = []
    for user in sorted(model_metrics["per_user"]["precision"]):
        per_user_rows.append([
            user,
            f"{model_metrics['per_user']['precision'][user]:.4f}",
            f"{model_metrics['per_user']['recall'][user]:.4f}",
            f"{model_metrics['per_user']['average_precision'][user]:.4f}",
        ])
    write_csv(PER_USER_PATH,
              ["user_id", "precision_at_5", "recall_at_5", "average_precision_at_5"],
              per_user_rows)

    with open(METRICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    write_csv(METRICS_CSV_PATH, ["model", "precision_at_5", "recall_at_5", "map_at_5"],
              [[name, f"{vals['precision_at_5']:.4f}", f"{vals['recall_at_5']:.4f}",
                f"{vals['map_at_5']:.4f}"] for name, vals in (
                  ("content_based", metrics["content_based"]),
                  ("popularity_baseline", metrics["popularity_baseline"]))])

    sample_rows = []
    for user in sorted(model_recs)[:8]:
        for rank, (bid, score) in enumerate(model_scores[user], start=1):
            book = recommender.book_by_id(bid)
            sample_rows.append([user, rank, bid, book.get("title", ""),
                                book.get("average_rating", ""), f"{score:.4f}"])
    write_csv(SAMPLE_REC_PATH,
              ["user_id", "rank", "book_id", "title", "average_rating", "score"],
              sample_rows)

    n_positives = sum(len(v) for v in train_positive.values()) + sum(
        len(v) for v in test_positive.values())
    n_test = sum(len(v) for v in test_positive.values())
    write_csv(DATA_SUMMARY_PATH, ["metric", "value"], [
        ["books", len(books)],
        ["users", len(train_positive)],
        ["interactions", len(interactions)],
        ["positive_interactions (rating >= 4)", n_positives],
        ["train_positive_interactions", sum(len(v) for v in train_positive.values())],
        ["test_positive_interactions", n_test],
        ["reviews", len(reviews)],
        ["tfidf_features", len(recommender.vectorizer.vocabulary_)],
    ])

    make_pipeline_figure(os.path.join(FIGURE_DIR, "pipeline.png"))
    make_performance_figure(os.path.join(FIGURE_DIR, "performance.png"), metrics)
    make_distribution_figure(os.path.join(FIGURE_DIR, "score_distribution.png"),
                             model_metrics)

    payload = {
        "recommender": recommender,
        "books": books,
        "user_history": build_user_history(interactions),
        "metrics": metrics,
    }
    joblib.dump(payload, MODEL_PATH)

    print("\n=== Evaluation results (80/20 split, top-5) ===", flush=True)
    print(f"Users evaluated: {metrics['users_evaluated']:,}", flush=True)
    for name, vals in (("Content-based (TF-IDF)", metrics["content_based"]),
                       ("Popularity baseline", metrics["popularity_baseline"])):
        print(f"  {name:<24} Precision@5={vals['precision_at_5']:.4f}  "
              f"Recall@5={vals['recall_at_5']:.4f}  MAP@5={vals['map_at_5']:.4f}",
              flush=True)
    print(f"\nArtifacts written to {ARTIFACT_DIR}", flush=True)


if __name__ == "__main__":
    main()
