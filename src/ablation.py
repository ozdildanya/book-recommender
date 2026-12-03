"""
Ablation study: how much does each content field contribute?

Run from the project root:
    python -m src.ablation
"""

from __future__ import annotations

import csv

from config import ABLATION_PATH, MIN_RATING, TEST_RATIO, TOP_N
from src.data_utils import DEFAULT_FIELDS, collapse_works, load_evaluation_data, train_test_split
from src.evaluation import evaluate
from src.recommender import ContentBasedRecommender

CONFIGS = [
    ("Shelves (genres) only", ("shelves",)),
    ("Description only", ("description",)),
    ("Title + shelves", ("title", "shelves")),
    ("All content (proposed)", DEFAULT_FIELDS),
]


def main() -> None:
    editions, interactions, _ = load_evaluation_data()
    books, interactions = collapse_works(editions, interactions)
    train_positive, train_seen, test_positive = train_test_split(
        interactions, test_ratio=TEST_RATIO, min_rating=MIN_RATING)

    rows = []
    for name, fields in CONFIGS:
        recommender = ContentBasedRecommender(books, fields=fields)
        recommendations = {}
        for user, positives in train_positive.items():
            profile = recommender.profile_from_ratings(positives, min_rating=MIN_RATING)
            recommendations[user] = [bid for bid, _ in recommender.recommend_for_profile(
                profile, exclude_ids=train_seen[user], top_n=TOP_N)]
        metrics = evaluate(recommendations, test_positive, TOP_N)
        row = [name, len(recommender.vectorizer.vocabulary_),
               f"{metrics['precision_at_5']:.4f}",
               f"{metrics['recall_at_5']:.4f}",
               f"{metrics['map_at_5']:.4f}"]
        rows.append(row)
        print(" | ".join(map(str, row)), flush=True)

    with open(ABLATION_PATH, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["configuration", "tfidf_features", "precision_at_5",
                         "recall_at_5", "map_at_5"])
        writer.writerows(rows)
    print(f"Wrote {ABLATION_PATH}")


if __name__ == "__main__":
    main()
