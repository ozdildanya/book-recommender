"""Loading, cleaning, content construction and train/test splitting."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import BOOKS_PATH, INTERACTIONS_PATH, MIN_RATING, RANDOM_SEED, REVIEWS_PATH, TEST_RATIO

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

DEFAULT_FIELDS = ("title", "title_without_series", "publisher", "publication_year",
                  "description", "shelves", "authors")


def load_jsonl(path: str) -> list[dict]:
    """Read a (small, processed) JSONL file into a list of dictionaries."""
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_all() -> tuple[list[dict], list[dict], list[dict]]:
    """Return (books, interactions, reviews) from the processed dataset."""
    return (load_jsonl(BOOKS_PATH), load_jsonl(INTERACTIONS_PATH),
            load_jsonl(REVIEWS_PATH))


def tokenize(text: str) -> list[str]:
    """Lowercase, strip HTML/punctuation, tokenise and remove stopwords."""
    if not text:
        return []
    text = _TAG_RE.sub(" ", str(text)).lower()
    tokens = _TOKEN_RE.findall(text)
    return [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 1]


def build_content(book: dict, fields=None) -> str:
    """Combine selected content fields into one cleaned text document."""
    fields = tuple(fields) if fields is not None else DEFAULT_FIELDS
    parts = []
    for field in fields:
        value = book.get(field) or ""
        if isinstance(value, list):
            if field == "shelves":
                value = " ".join(str(s).replace("-", " ") for s in value)
            else:
                value = " ".join(str(v) for v in value)
        parts.append(str(value))
    return " ".join(tokenize(" ".join(parts)))


def deduplicate_books(books: list[dict]) -> list[dict]:
    """Remove duplicate book records, keeping one entry per book_id."""
    seen: set[str] = set()
    unique = []
    for book in books:
        bid = book.get("book_id")
        if not bid or bid in seen:
            continue
        seen.add(bid)
        unique.append(book)
    return unique


def rating_count(book: dict) -> int:
    try:
        return int(float(book.get("ratings_count") or 0))
    except (TypeError, ValueError, OverflowError):
        return 0


def work_key(book: dict) -> tuple[str, str]:
    work_id = str(book.get("work_id") or "").strip()
    return ("work", work_id) if work_id and work_id != "0" else ("edition", book["book_id"])


def collapse_works(books: list[dict], interactions: list[dict]) -> tuple[list[dict], list[dict]]:
    """Represent each work once and keep the highest rating per reader and work."""
    edition_to_book = {}
    representatives = {}
    for book in sorted(deduplicate_books(books),
                       key=lambda book: (-rating_count(book), book["book_id"])):
        book_id = book["book_id"]
        representative = representatives.setdefault(work_key(book), book)
        edition_to_book[book_id] = representative["book_id"]

    grouped = {}
    for record in interactions:
        book_id = edition_to_book.get(record["book_id"])
        if book_id is None:
            continue
        key = (record["user_id"], book_id)
        previous = grouped.get(key)
        if previous is None or record["rating"] > previous["rating"]:
            grouped[key] = {**record, "book_id": book_id}

    return list(representatives.values()), list(grouped.values())


def load_evaluation_data():
    """Load the sampled editions from a preparation run that retained work IDs."""
    books, interactions, reviews = load_all()
    if books and not any("work_id" in book for book in books):
        raise ValueError("Processed books lack work IDs. Run scripts/prepare_data.py again.")
    return deduplicate_books(books), interactions, reviews


def train_test_split(interactions: list[dict], test_ratio: float = TEST_RATIO,
                     seed: int = RANDOM_SEED, min_rating: int = MIN_RATING):
    """
    Split each user's positive interactions into train/test sets.

    Returns:
        train_positive: {user_id: [book_id, ...]}
        train_seen:     {user_id: {book_id, ...}}  (everything except held-out items)
        test_positive:  {user_id: {book_id, ...}}  (ground truth for evaluation)
    """
    by_user = defaultdict(list)
    for rec in interactions:
        by_user[rec["user_id"]].append(rec)

    rng = random.Random(seed)
    train_positive: dict[str, list[str]] = {}
    train_seen: dict[str, set[str]] = {}
    test_positive: dict[str, set[str]] = {}

    for user, recs in by_user.items():
        positives = [r["book_id"] for r in recs if r["rating"] >= min_rating]
        if len(positives) < 3:
            continue
        rng.shuffle(positives)
        n_test = max(1, int(round(len(positives) * test_ratio)))
        test = positives[:n_test]
        train = positives[n_test:]
        held_out = set(test)
        test_positive[user] = held_out
        train_positive[user] = train
        # All books the user has interacted with, minus the held-out positives.
        train_seen[user] = {r["book_id"] for r in recs} - held_out

    return train_positive, train_seen, test_positive


def build_user_history(interactions: list[dict]) -> dict[str, list[tuple[str, int]]]:
    """Full interaction history per user, used by the GUI to build a profile."""
    history = defaultdict(list)
    for rec in interactions:
        history[rec["user_id"]].append((rec["book_id"], rec["rating"]))
    return dict(history)
