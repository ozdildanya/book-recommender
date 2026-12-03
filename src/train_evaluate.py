"""
Build the TF-IDF content model, run the 80/20 evaluation and save artifacts.

Run from the project root:
    python -m src.train_evaluate
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from statistics import median
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")  # headless-safe backend
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import joblib

from config import (ARTIFACT_DIR, DATA_SUMMARY_PATH, FIGURE_DIR, METRICS_CSV_PATH,
                    METRICS_PATH, MIN_RATING, MODEL_PATH, PER_USER_PATH,
                    SAMPLE_REC_PATH, STATS_PATH, TEST_RATIO, TOP_N)
from src.data_utils import (build_user_history, collapse_works, load_evaluation_data,
                            rating_count, train_test_split, work_key)
from src.evaluation import count_alternate_editions, evaluate, popularity_baseline, recall_at_cutoffs
from src.recommender import ContentBasedRecommender


def ensure_dirs() -> None:
    for path in (ARTIFACT_DIR, FIGURE_DIR):
        os.makedirs(path, exist_ok=True)


def make_pipeline_figure(path: str) -> None:
    fig, ax = plt.subplots(figsize=(3.4, 2.75))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 5)
    ax.axis("off")
    steps = [
        "Stream and sample Goodreads editions",
        "Group editions and ratings by work",
        "Build and save TF-IDF work vectors",
        "Score with cosine similarity",
        "Exclude seen works and return five",
    ]
    for row, label in enumerate(steps):
        y = 4.45 - row
        box = FancyBboxPatch((0.06, y - 0.31), 0.88, 0.62,
                             boxstyle="round,pad=0.03", linewidth=0.8,
                             edgecolor="#1f5977", facecolor="#e9f3f8")
        ax.add_patch(box)
        ax.text(0.5, y, label, ha="center", va="center", fontsize=8.5)
        if row < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((0.5, y - 0.34), (0.5, y - 0.66),
                                         arrowstyle="-|>", mutation_scale=8, color="#1f5977"))
    save_figure(fig, path)


def save_figure(fig, path: str) -> None:
    fig.tight_layout(pad=0.6)
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def make_performance_figure(path: str, metrics: dict) -> None:
    """Bar chart comparing the content model with the popularity baseline."""
    labels = ["Precision@5", "Recall@5", "MAP@5"]
    keys = ["precision_at_5", "recall_at_5", "map_at_5"]
    model = [metrics["content_based"][k] for k in keys]
    baseline = [metrics["popularity_baseline"][k] for k in keys]

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    ax.bar([i - width / 2 for i in x], model, width, label="TF-IDF",
           color="#287aa3")
    ax.bar([i + width / 2 for i in x], baseline, width, label="Popularity baseline",
           color="#82939f")
    ax.set_ylabel("Score")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(max(model + baseline) * 1.25, 0.05))
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=8)
    save_figure(fig, path)


def make_distribution_figure(path: str, metrics: dict) -> None:
    """Histogram of per-user Precision@5 (computed, not estimated)."""
    values = list(metrics["per_user"]["precision"].values())
    counts = Counter(values)
    scores = [rank / TOP_N for rank in range(TOP_N + 1)]
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    ax.bar(scores, [counts[score] for score in scores], width=0.14, color="#287aa3")
    ax.set_xticks(scores)
    ax.set_xlabel("Precision@5 per reader")
    ax.set_ylabel("Number of readers")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=8)
    save_figure(fig, path)


def write_csv(path: str, header: list[str], rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


METRIC_KEYS = ("precision_at_5", "recall_at_5", "map_at_5",
               "recall_at_10", "recall_at_20", "recall_at_50")
PAPER_SAMPLE = "004f6d189c4546a39db2162986c0d9e1"
MISSING_FIELDS = ("publisher", "publication_year", "format", "language_code", "num_pages")


def item_example(edition_recommender, work_recommender):
    query_title = "To Kill a Mockingbird"
    query = next((book for book in work_recommender.books
                  if query_title in (book.get("title_without_series"), book.get("title"))),
                 work_recommender.books[0])
    query_key = work_key(query)
    neighbors = edition_recommender.recommend_similar(query["book_id"], top_n=TOP_N)
    same_work = [score for bid, score in neighbors
                 if work_key(edition_recommender.book_by_id(bid)) == query_key]
    return {"book_id": query["book_id"], "edition_neighbors": len(neighbors),
            "same_work_neighbors": len(same_work), "same_work_scores": same_work}


def measure_request(recommender, history):
    """Time the model work for a warm GUI request, including its explanations."""
    seen = {bid for bid, _ in history}

    def recommend():
        ranked = recommender.recommend_for_user(history, exclude_ids=seen, top_n=TOP_N,
                                                min_rating=MIN_RATING)
        recommender.closest_liked_books(history, [bid for bid, _ in ranked], min_rating=MIN_RATING)

    for _ in range(5):
        recommend()
    elapsed = []
    for _ in range(30):
        start = perf_counter_ns()
        recommend()
        elapsed.append(perf_counter_ns() - start)
    return {"median_ms": round(median(elapsed) / 1e6, 3), "runs": len(elapsed)}


def rank_users(recommender, train_positive, train_seen, test_positive):
    model_recs = {}
    model_scores = {}
    for user, positives in train_positive.items():
        profile = recommender.profile_from_ratings(positives, min_rating=MIN_RATING)
        ranked = recommender.recommend_for_profile(profile, exclude_ids=train_seen[user], top_n=50)
        model_recs[user] = [bid for bid, _ in ranked]
        model_scores[user] = ranked

    popularity_rank = [b["book_id"] for b in sorted(recommender.books, key=rating_count, reverse=True)]
    baseline_recs = popularity_baseline(train_seen, popularity_rank, 50)
    model_metrics = {**evaluate(model_recs, test_positive, TOP_N),
                     **recall_at_cutoffs(model_recs, test_positive)}
    baseline_metrics = {**evaluate(baseline_recs, test_positive, TOP_N),
                        **recall_at_cutoffs(baseline_recs, test_positive)}
    return model_metrics, baseline_metrics, model_scores


def main() -> None:
    editions, edition_interactions, reviews = load_evaluation_data()
    with open(STATS_PATH, encoding="utf-8") as handle:
        raw_users = json.load(handle)["counts"]["raw_users"]
    ensure_dirs()
    books, interactions = collapse_works(editions, edition_interactions)
    edition_split = train_test_split(edition_interactions)
    work_split = train_test_split(interactions)
    users = sorted(edition_split[2].keys() & work_split[2].keys())
    if not users:
        raise ValueError("No readers are eligible for both evaluations.")
    edition_split = tuple({user: group[user] for user in users} for group in edition_split)
    train_positive, train_seen, test_positive = (
        {user: group[user] for user in users} for group in work_split)

    print(f"Evaluating {len(editions):,} editions and {len(books):,} works for {len(users):,} readers.",
          flush=True)
    edition_recommender = ContentBasedRecommender(editions)
    edition_model, edition_baseline, edition_scores = rank_users(edition_recommender, *edition_split)
    recommender = ContentBasedRecommender(books)
    model_metrics, baseline_metrics, model_scores = rank_users(
        recommender, train_positive, train_seen, test_positive)
    sample_user = PAPER_SAMPLE if PAPER_SAMPLE in test_positive else users[0]
    second_sample = next((user for user in users if user != sample_user
                          and model_metrics["per_user"]["precision"][user] == 2 / TOP_N), None)
    histories = build_user_history(interactions)
    sizes = [len(held_out) for held_out in test_positive.values()]
    metrics = {
        "users_evaluated": len(users),
        "unit": "work",
        "content_based": {k: model_metrics[k] for k in METRIC_KEYS},
        "popularity_baseline": {k: baseline_metrics[k] for k in METRIC_KEYS},
        "edition_comparison": {
            "content_based": {k: edition_model[k] for k in METRIC_KEYS},
            "popularity_baseline": {k: edition_baseline[k] for k in METRIC_KEYS},
            "seen_work_recommendations": count_alternate_editions(
                edition_scores, edition_split[1], edition_split[2],
                {b["book_id"]: work_key(b) for b in editions}, TOP_N),
        },
        "item_example": item_example(edition_recommender, recommender),
        "readers_without_hits": sum(not value for value in model_metrics["per_user"]["precision"].values()),
        "request_timing": measure_request(recommender, histories[sample_user]),
        "holdout": {"min": min(sizes), "max": max(sizes),
                    "recall_at_5_ceiling": sum(min(TOP_N / size, 1.0) for size in sizes) / len(sizes)},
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
    write_csv(METRICS_CSV_PATH, ["model", *METRIC_KEYS],
              [[name, *(f"{metrics[name][key]:.4f}" for key in METRIC_KEYS)]
               for name in ("content_based", "popularity_baseline")])

    sample_rows = []
    sample_users = list(dict.fromkeys(user for user in (sample_user, second_sample, *users) if user))[:8]
    for user in sample_users:
        for rank, (bid, score) in enumerate(model_scores[user][:TOP_N], start=1):
            book = recommender.book_by_id(bid)
            sample_rows.append([user, rank, bid, book.get("title", ""),
                                book.get("average_rating", ""), f"{score:.4f}",
                                int(bid in test_positive[user])])
    write_csv(SAMPLE_REC_PATH,
              ["user_id", "rank", "book_id", "title", "average_rating", "score", "held_out_hit"],
              sample_rows)

    n_test = sum(len(v) for v in test_positive.values())
    write_csv(DATA_SUMMARY_PATH, ["metric", "value"], [
        ["raw_users", raw_users],
        ["sampled_editions", len(editions)],
        ["sampled_edition_interactions", len(edition_interactions)],
        ["books", len(books)],
        ["users", len(train_positive)],
        ["interactions", len(interactions)],
        ["positive_interactions (rating >= 4)", sum(r["rating"] >= MIN_RATING for r in interactions)],
        ["train_positive_interactions", sum(len(v) for v in train_positive.values())],
        ["test_positive_interactions", n_test],
        ["reviews", len(reviews)],
        ["tfidf_features", len(recommender.vectorizer.vocabulary_)],
        *[[f"missing_{field}", sum(not book.get(field) for book in editions)]
          for field in MISSING_FIELDS],
    ])

    make_pipeline_figure(os.path.join(FIGURE_DIR, "pipeline.png"))
    make_performance_figure(os.path.join(FIGURE_DIR, "performance.png"), metrics)
    make_distribution_figure(os.path.join(FIGURE_DIR, "score_distribution.png"),
                             model_metrics)

    payload = {
        "recommender": recommender,
        "books": books,
        "user_history": histories,
        "metrics": metrics,
        "sample_user_id": sample_user,
        "second_sample_user_id": second_sample,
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
