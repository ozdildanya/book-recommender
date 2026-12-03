"""Refresh the report's figures and LaTeX tables from a completed work-level run."""

import csv
import json
from pathlib import Path
import shutil

import joblib

from config import (ABLATION_PATH, DATA_SUMMARY_PATH, FIGURE_DIR, METRICS_PATH,
                    MODEL_PATH, SAMPLE_REC_PATH, TOP_N)
from .train_evaluate import METRIC_KEYS, plt, save_figure

REPORT = Path(__file__).resolve().parents[1] / "report"
TEX_ESCAPES = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
})


def tex(text):
    return str(text).translate(TEX_ESCAPES)


def rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def table(items):
    return "\n".join(" & ".join(item) + r" \\" for item in items)


def main():
    with open(METRICS_PATH, encoding="utf-8") as handle:
        metrics = json.load(handle)
    payload = joblib.load(MODEL_PATH)
    if metrics.get("unit") != "work" or payload.get("metrics") != metrics:
        raise ValueError("Run work-level training before refreshing the report.")
    summary = {row["metric"]: int(row["value"]) for row in rows(DATA_SUMMARY_PATH)}
    ablation = rows(ABLATION_PATH)
    if any(float(ablation[-1][key]) != round(metrics["content_based"][key], 4)
           for key in METRIC_KEYS[:3]):
        raise ValueError("Run the work-level ablation before refreshing the report.")
    sample_rows = rows(SAMPLE_REC_PATH)
    sample = [row for row in sample_rows if row["user_id"] == payload["sample_user_id"]]
    if len(sample) != TOP_N:
        raise ValueError("Report sample lacks five results.")

    figures = REPORT / "figures"
    figures.mkdir(exist_ok=True)
    for name in ("performance.png", "score_distribution.png"):
        shutil.copyfile(Path(FIGURE_DIR) / name, figures / name)

    labels = ["Shelves", "Description", "Title + shelves", "All fields"]
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    ax.bar(range(len(ablation)), [float(row["precision_at_5"]) for row in ablation], color="#287aa3")
    ax.set_xticks(range(len(labels)), labels, rotation=22, ha="right")
    ax.set_ylabel("Precision@5")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=8)
    save_figure(fig, figures / "ablation.png")

    recommender = payload["recommender"]
    item_example = metrics["item_example"]
    query = recommender.book_by_id(item_example["book_id"])
    neighbors = recommender.recommend_similar(query["book_id"], top_n=TOP_N)
    weak_score = ""
    weak_title = ""
    if neighbors:
        weak_id, score = next(((bid, score) for bid, score in reversed(neighbors)
                               if "Cheaper by the Dozen" in recommender.book_by_id(bid)["title"]),
                              neighbors[-1])
        weak_title = recommender.book_by_id(weak_id)["title"]
        weak_score = f"{score:.3f}"
    same_work_scores = item_example["same_work_scores"]
    edition_match = (f"In the edition-level catalogue, {item_example['same_work_neighbors']} of the "
                     f"{item_example['edition_neighbors']} neighbours shared the query's work identifier.")
    if same_work_scores:
        edition_match += (f" Their cosine scores ranged from {min(same_work_scores):.3f} "
                          f"to {max(same_work_scores):.3f}.")

    second_hits = [row["rank"] for row in sample_rows
                   if row["user_id"] == payload.get("second_sample_user_id")
                   and row["held_out_hit"] == "1"]
    second_example = ""
    if len(second_hits) == 2:
        second_example = (f"For a second illustrative reader selected to show a successful case, "
                          f"two held-out works appear at ranks {second_hits[0]} and {second_hits[1]}. "
                          "That reader has a Precision@5 of 0.40.")

    method_rows = [("TF-IDF", metrics["content_based"]), ("Popularity", metrics["popularity_baseline"])]
    compare_rows = [
        ("Edition TF-IDF", metrics["edition_comparison"]["content_based"]),
        ("Edition popularity", metrics["edition_comparison"]["popularity_baseline"]),
        ("Work TF-IDF", metrics["content_based"]),
        ("Work popularity", metrics["popularity_baseline"]),
    ]

    def metric_rows(entries, keys):
        return table([label, *(f"{scores[key]:.4f}" for key in keys)] for label, scores in entries)

    labels_by_metric = {
        "RawUsers": "raw_users", "EditionCount": "sampled_editions",
        "EditionInteractions": "sampled_edition_interactions", "WorkCount": "books",
        "ReaderCount": "users", "WorkInteractions": "interactions",
        "TrainCount": "train_positive_interactions",
        "TestCount": "test_positive_interactions", "ReviewCount": "reviews", "FeatureCount": "tfidf_features",
    }
    commands = {name: f"{summary[key]:,}" for name, key in labels_by_metric.items()}
    content = metrics["content_based"]
    popularity = metrics["popularity_baseline"]
    repeats = metrics["edition_comparison"]["seen_work_recommendations"]
    missing_fields = (("Publisher", "publisher"), ("Publication year", "publication_year"),
                      ("Format", "format"), ("Language", "language_code"), ("Page count", "num_pages"))
    commands.update({
        "MeanHits": f"{TOP_N * content['precision_at_5']:.2f}",
        "BaselineMeanHits": f"{TOP_N * popularity['precision_at_5']:.2f}",
        "BaselinePrecision": f"{popularity['precision_at_5']:.4f}",
        "ZeroHitReaders": f"{metrics['readers_without_hits']:,}",
        "ZeroHitRate": f"{100 * metrics['readers_without_hits'] / metrics['users_evaluated']:.1f}",
        "WorkRecallFifty": f"{100 * content['recall_at_50']:.1f}",
        "BaselineRecallFifty": f"{100 * popularity['recall_at_50']:.1f}",
        "AlternateSlots": f"{repeats['alternate_slots']:,}",
        "EditionSlots": f"{repeats['slots']:,}",
        "AlternateReaders": f"{repeats['readers']:,}",
        "AlternateHits": f"{repeats['alternate_hits']:,}",
        "RequestMillis": f"{metrics['request_timing']['median_ms']:.2f}",
        "RequestTrials": str(metrics["request_timing"]["runs"]),
        "EditionNeighborComparison": tex(edition_match),
        "WeakerNeighborTitle": tex(weak_title),
        "WeakerNeighborScore": weak_score,
        "SecondSampleSummary": tex(second_example),
        "MissingRows": table([label, f"{summary[f'missing_{key}']:,}",
                              f"{100 * summary[f'missing_{key}'] / summary['sampled_editions']:.1f}" + r"\%"]
                             for label, key in missing_fields),
        "WorkPrecision": f"{metrics['content_based']['precision_at_5']:.4f}",
        "WorkRecall": f"{metrics['content_based']['recall_at_5']:.4f}",
        "WorkMap": f"{metrics['content_based']['map_at_5']:.4f}",
        "HoldoutMin": str(metrics["holdout"]["min"]),
        "RecallCeiling": f"{metrics['holdout']['recall_at_5_ceiling']:.4f}",
        "EditionPrecision": f"{metrics['edition_comparison']['content_based']['precision_at_5']:.4f}",
        "EditionMap": f"{metrics['edition_comparison']['content_based']['map_at_5']:.4f}",
        "SampleHits": str(sum(int(row["held_out_hit"]) for row in sample)),
        "QueryBook": tex(query["title"]),
        "PerformanceRows": metric_rows(method_rows, METRIC_KEYS[:3]),
        "RecallRows": metric_rows(method_rows, METRIC_KEYS[3:]),
        "ComparisonRows": metric_rows(compare_rows, METRIC_KEYS[:3]),
        "SampleRows": table([row["rank"], tex(row["title"]), row["average_rating"] or "---",
                             row["score"], "Yes" if row["held_out_hit"] == "1" else "No"]
                            for row in sample),
        "AblationRows": table([tex(label), f"{int(row['tfidf_features']):,}",
                               *(row[key] for key in METRIC_KEYS[:3])]
                              for label, row in zip(labels, ablation)),
        "NeighborRows": table([str(rank), tex(recommender.book_by_id(bid)["title"]), f"{score:.4f}"]
                              for rank, (bid, score) in enumerate(neighbors, start=1)),
    })
    rendered = "% Generated by python -m src.report_assets from the completed work-level run.\n"
    for name, value in commands.items():
        rendered += "\\newcommand{\\" + name + "}{%\n" + value + "%\n}\n"
    (REPORT / "results.tex").write_text(rendered, encoding="utf-8")
    print("Refreshed report/results.tex and three charts.")


if __name__ == "__main__":
    main()
