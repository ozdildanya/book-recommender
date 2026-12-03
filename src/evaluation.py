"""Precision@5, Recall@5 and Mean Average Precision for top-n recommenders."""

from __future__ import annotations


def precision_at_k(recommended, relevant: set, k: int = 5) -> float:
    """Fraction of the top-k recommendations that are relevant."""
    return len(set(recommended[:k]) & relevant) / k


def recall_at_k(recommended, relevant: set, k: int = 5) -> float:
    """Fraction of the user's relevant items found in the top-k."""
    if not relevant:
        return 0.0
    return len(set(recommended[:k]) & relevant) / len(relevant)


def average_precision_at_k(recommended, relevant: set, k: int = 5) -> float:
    """Average precision of the ranked list, truncated at k."""
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)


def evaluate(recommendations: dict, ground_truth: dict, k: int = 5) -> dict:
    """Evaluate {user: [book_id, ...]} against {user: {relevant book_id, ...}}."""
    users = sorted(set(ground_truth) & set(recommendations))
    if not users:
        raise ValueError("No overlapping users between recommendations and ground truth")

    precisions = [precision_at_k(recommendations[u], ground_truth[u], k) for u in users]
    recalls = [recall_at_k(recommendations[u], ground_truth[u], k) for u in users]
    aps = [average_precision_at_k(recommendations[u], ground_truth[u], k) for u in users]

    return {
        "users_evaluated": len(users),
        "precision_at_5": sum(precisions) / len(users),
        "recall_at_5": sum(recalls) / len(users),
        "map_at_5": sum(aps) / len(users),
        "per_user": {
            "precision": dict(zip(users, precisions)),
            "recall": dict(zip(users, recalls)),
            "average_precision": dict(zip(users, aps)),
        },
    }


def recall_at_cutoffs(recommendations: dict, ground_truth: dict,
                      cutoffs=(10, 20, 50)) -> dict:
    users = sorted(ground_truth)
    return {
        f"recall_at_{k}": sum(recall_at_k(recommendations[user], ground_truth[user], k)
                             for user in users) / len(users)
        for k in cutoffs
    }


def count_alternate_editions(ranked: dict, seen: dict, held_out: dict,
                             work_by_edition: dict, k: int) -> dict:
    """Count top-k slots occupied by a different edition of an observed work."""
    readers = slots = alternate_slots = alternate_hits = 0
    for user, recommendations in ranked.items():
        observed = seen[user]
        seen_works = {work_by_edition[bid] for bid in observed if bid in work_by_edition}
        top = recommendations[:k]
        duplicates = {bid for bid, _ in top
                      if bid not in observed and work_by_edition[bid] in seen_works}
        slots += len(top)
        alternate_slots += len(duplicates)
        alternate_hits += len(duplicates & held_out[user])
        readers += bool(duplicates)
    return {"alternate_slots": alternate_slots, "slots": slots,
            "readers": readers, "alternate_hits": alternate_hits}


def popularity_baseline(train_seen: dict, popularity_rank: list[str],
                        k: int = 5) -> dict:
    """Recommend the globally most-rated books the user has not seen."""
    recommendations = {}
    for user, seen in train_seen.items():
        picks = []
        for bid in popularity_rank:
            if bid not in seen:
                picks.append(bid)
            if len(picks) == k:
                break
        recommendations[user] = picks
    return recommendations
