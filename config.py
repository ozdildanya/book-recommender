"""Paths shared by the training and GUI scripts."""

import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_DIR, "data", "processed")
ARTIFACT_DIR = os.path.join(PROJECT_DIR, "artifacts")
FIGURE_DIR = os.path.join(ARTIFACT_DIR, "figures")

BOOKS_PATH = os.path.join(DATA_DIR, "books.jsonl")
INTERACTIONS_PATH = os.path.join(DATA_DIR, "interactions.jsonl")
REVIEWS_PATH = os.path.join(DATA_DIR, "reviews.jsonl")
STATS_PATH = os.path.join(DATA_DIR, "dataset_stats.json")

MODEL_PATH = os.path.join(ARTIFACT_DIR, "model.joblib")
METRICS_PATH = os.path.join(ARTIFACT_DIR, "metrics.json")
METRICS_CSV_PATH = os.path.join(ARTIFACT_DIR, "metrics.csv")
SAMPLE_REC_PATH = os.path.join(ARTIFACT_DIR, "sample_recommendations.csv")
PER_USER_PATH = os.path.join(ARTIFACT_DIR, "per_user_metrics.csv")
ABLATION_PATH = os.path.join(ARTIFACT_DIR, "ablation.csv")
DATA_SUMMARY_PATH = os.path.join(ARTIFACT_DIR, "dataset_summary.csv")

MIN_RATING = 4          # a rating of 4 or 5 counts as positive feedback
TEST_RATIO = 0.2        # 80% train / 20% test
RANDOM_SEED = 42
TOP_N = 5
