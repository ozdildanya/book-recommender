"""
Stream the large Goodreads JSONL files and build a small, clean subset.

The raw files are JSON Lines (one JSON object per line):
  books        ~1.4 GB /  302,935 records
  interactions ~10.6 GB / 31,479,229 records
  reviews      ~2.2 GB /  2,066,193 records

The script streams the raw files and writes a compact dataset for the
content-based recommender, train/test split and evaluation.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --raw-dir path/to/goodreads
    python scripts/prepare_data.py --top-books 5000 --target-users 600 --max-per-user 80
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
OUT_DIR = os.path.join(PROJECT_DIR, "data", "processed")

# Shelves that describe reading status rather than book content.
GENERIC_SHELVES = {
    "to-read", "currently-reading", "default", "books", "favorites", "favourites",
    "owned", "read", "reading", "wish-list", "wishlist", "abandoned", "dnf",
    "did-not-finish", "maybe-buy", "to-buy", "ebook", "audiobook", "kindle",
    "library", "school", "home-library", "sales", "free", "gifts", "starred",
    "5-stars", "4-stars", "3-stars", "2-stars", "1-star", "highest",
}
STATUS_SHELF = re.compile(
    r"(?:books?-(?:i-|we-)?own(?:ed)?|(?:i-|we-)?own(?:ed|-it)?|(?:my-)?owned-books?|"
    r"(?:my-|home-|personal-|classroom-)?library(?:-books?|-loans?|-shelf)?|"
    r"(?:on-|my-)?(?:kindle|e-?books?|audio-?books?)(?:-.*)?|"
    r"(?:to-read|want-to-read|currently-reading|wish-?list)(?:-.*)?|default(?:-shelf)?|"
    r"(?:.*-)?favou?rites?|read(?:-in)?-\d{4}|\d{4}-reads|read-for-school|re-?reads?)"
)
SHELF_SEPARATOR = re.compile(r"[\W_]+")

_WS = re.compile(r"\s+")
_MISSING_DATE = datetime.min.replace(tzinfo=timezone.utc)


def clean_text(value) -> str:
    """Collapse whitespace and return a normalised string."""
    if not value:
        return ""
    if isinstance(value, (list, tuple)):
        value = " ".join(str(v) for v in value)
    return _WS.sub(" ", str(value)).strip()


def is_status_shelf(name: str) -> bool:
    """Match reading status, ownership and format shelves by normalized name."""
    slug = SHELF_SEPARATOR.sub("-", name.casefold()).strip("-")
    return slug in GENERIC_SHELVES or STATUS_SHELF.fullmatch(slug) is not None


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_source_files(raw_dir: str) -> dict[str, str]:
    """Find the three Goodreads files in the raw input directory."""
    paths = {}
    missing = []
    for kind in ("books", "interactions", "reviews"):
        name = f"goodreads_{kind}_history_biography.json"
        candidates = (os.path.join(raw_dir, name + ".gz"),
                      os.path.join(raw_dir, name),
                      os.path.join(raw_dir, name, name))
        path = next((candidate for candidate in candidates if os.path.isfile(candidate)), None)
        if path is None:
            missing.append(name + ".gz (or extracted .json)")
        else:
            paths[kind] = path
    if missing:
        raise FileNotFoundError(f"Missing source files in {raw_dir}: {', '.join(missing)}")
    return paths


def iter_jsonl(path: str):
    """Yield parsed JSON objects one line at a time (never loads the whole file)."""
    open_text = gzip.open if path.endswith(".gz") else open
    with open_text(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def parse_date(value: str):
    """Return a sortable datetime for Goodreads date strings."""
    if not value:
        return _MISSING_DATE
    try:
        return datetime.strptime(value, "%a %b %d %H:%M:%S %z %Y")
    except (ValueError, TypeError):
        return _MISSING_DATE


# ---------------------------------------------------------------------------
# Step 1 - select popular books with usable content
# ---------------------------------------------------------------------------
def prepare_books(path: str, top_n: int, min_desc_len: int) -> list[dict]:
    log("Books pass 1/2: ranking books by ratings_count ...")
    ranked = []
    for rec in iter_jsonl(path):
        bid = rec.get("book_id")
        if not bid:
            continue
        desc = clean_text(rec.get("description"))
        if len(desc) < min_desc_len or not clean_text(rec.get("title")):
            continue
        try:
            ratings = int(rec.get("ratings_count") or 0)
        except (TypeError, ValueError):
            ratings = 0
        ranked.append((bid, ratings))
    log(f"Books pass 1/2: {len(ranked):,} usable books found")

    ranked.sort(key=lambda item: (-item[1], item[0]))
    chosen_ids = {bid for bid, _ in ranked[:top_n]}
    log(f"Books pass 1/2: selected top {len(chosen_ids):,} by ratings_count")

    log("Books pass 2/2: extracting metadata for selected books ...")
    books = {}
    for rec in iter_jsonl(path):
        bid = rec.get("book_id")
        if bid not in chosen_ids:
            continue
        shelves = []
        for shelf in sorted(rec.get("popular_shelves") or [],
                            key=lambda s: -int(s.get("count") or 0)):
            name = clean_text(shelf.get("name")).lower()
            try:
                count = int(shelf.get("count") or 0)
            except (TypeError, ValueError):
                count = 0
            if name and count >= 2 and not is_status_shelf(name) and name not in shelves:
                shelves.append(name)
            if len(shelves) >= 12:
                break

        authors = [clean_text(a.get("author_id")) for a in (rec.get("authors") or [])]
        authors = [a for a in authors if a][:3]

        books[bid] = {
            "book_id": bid,
            "work_id": clean_text(rec.get("work_id")),
            "title": clean_text(rec.get("title")),
            "title_without_series": clean_text(rec.get("title_without_series")),
            "authors": authors,
            "description": clean_text(rec.get("description")),
            "shelves": shelves,
            "publisher": clean_text(rec.get("publisher")),
            "publication_year": clean_text(rec.get("publication_year")),
            "language_code": clean_text(rec.get("language_code")),
            "format": clean_text(rec.get("format")),
            "num_pages": clean_text(rec.get("num_pages")),
            "average_rating": clean_text(rec.get("average_rating")),
            "ratings_count": clean_text(rec.get("ratings_count")),
            "image_url": clean_text(rec.get("image_url")),
            "url": clean_text(rec.get("url")),
        }

    # Preserve popularity order in the output file.
    ordered = [books[bid] for bid, _ in ranked[:top_n] if bid in books]
    log(f"Books pass 2/2: extracted {len(ordered):,} book records")
    return ordered


# ---------------------------------------------------------------------------
# Step 2 - find active users from positive interactions
# ---------------------------------------------------------------------------
def select_users(path: str, book_ids: set, min_rating: int, min_positives: int,
                 target_users: int) -> tuple[list, dict]:
    log("Interactions pass 1/2: counting positive interactions per user ...")
    counts = Counter()
    raw_users = set()
    processed = 0
    for rec in iter_jsonl(path):
        processed += 1
        if processed % 5_000_000 == 0:
            log(f"Interactions pass 1/2: {processed:,} lines scanned")
        user_id = rec.get("user_id")
        if user_id:
            raw_users.add(user_id)
        if rec.get("book_id") not in book_ids:
            continue
        try:
            rating = int(rec.get("rating") or 0)
        except (TypeError, ValueError):
            rating = 0
        if rating >= min_rating:
            counts[user_id] += 1

    eligible = [(u, c) for u, c in counts.items() if u and c >= min_positives]
    log(f"Interactions pass 1/2: {len(eligible):,} users have >= {min_positives} positive interactions "
        f"(max={max((c for _, c in eligible), default=0)})")
    eligible.sort(key=lambda item: (-item[1], item[0]))
    users = [u for u, _ in eligible[:target_users]]
    log(f"Interactions pass 1/2: selected {len(users):,} users")
    return users, {"raw_users": len(raw_users), "eligible_users": len(eligible)}


# ---------------------------------------------------------------------------
# Step 3 - collect interactions for the selected users/books
# ---------------------------------------------------------------------------
def prepare_interactions(path: str, book_ids: set, user_ids: set, max_per_user: int) -> list:
    log("Interactions pass 2/2: collecting interactions for selected users ...")
    collected = defaultdict(list)
    processed = 0
    for rec in iter_jsonl(path):
        processed += 1
        if processed % 5_000_000 == 0:
            log(f"Interactions pass 2/2: {processed:,} lines scanned")
        if rec.get("user_id") not in user_ids or rec.get("book_id") not in book_ids:
            continue
        try:
            rating = int(rec.get("rating") or 0)
        except (TypeError, ValueError):
            rating = 0
        collected[rec["user_id"]].append({
            "user_id": rec["user_id"],
            "book_id": rec["book_id"],
            "rating": rating,
            "is_read": bool(rec.get("is_read")),
            "date_added": rec.get("date_added", ""),
        })

    result = []
    for user, items in collected.items():
        # Prefer highly rated and recently added interactions.
        items.sort(key=lambda r: (r["rating"] >= 4, parse_date(r["date_added"])), reverse=True)
        result.extend(items[:max_per_user])
    result.sort(key=lambda r: (r["user_id"], r["book_id"]))
    log(f"Interactions pass 2/2: kept {len(result):,} interactions for {len(collected):,} users")
    return result


# ---------------------------------------------------------------------------
# Step 4 - collect a small sample of reviews (optional extra material)
# ---------------------------------------------------------------------------
def prepare_reviews(path: str, book_ids: set, user_ids: set, max_per_user: int,
                    total_limit: int, text_limit: int) -> list:
    log("Reviews pass: collecting reviews for selected users/books ...")
    per_user = Counter()
    result = []
    processed = 0
    for rec in iter_jsonl(path):
        processed += 1
        if processed % 500_000 == 0:
            log(f"Reviews pass: {processed:,} lines scanned")
        uid = rec.get("user_id")
        if uid not in user_ids or rec.get("book_id") not in book_ids:
            continue
        if per_user[uid] >= max_per_user or len(result) >= total_limit:
            continue
        try:
            rating = int(rec.get("rating") or 0)
        except (TypeError, ValueError):
            rating = 0
        text = clean_text(rec.get("review_text"))[:text_limit]
        result.append({
            "user_id": uid,
            "book_id": rec["book_id"],
            "review_id": rec.get("review_id", ""),
            "rating": rating,
            "review_text": text,
            "date_added": rec.get("date_added", ""),
            "n_votes": rec.get("n_votes", 0),
        })
        per_user[uid] += 1
    log(f"Reviews pass: kept {len(result):,} reviews")
    return result


def write_jsonl(path: str, records) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"Wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default=RAW_DIR,
                        help="directory with the Goodreads archives or extracted JSON files "
                             "(default: data/raw)")
    parser.add_argument("--top-books", type=int, default=5000)
    parser.add_argument("--min-desc-len", type=int, default=30)
    parser.add_argument("--min-rating", type=int, default=4,
                        help="minimum rating counted as a positive interaction")
    parser.add_argument("--min-positives", type=int, default=15,
                        help="minimum positive interactions required per user")
    parser.add_argument("--target-users", type=int, default=600)
    parser.add_argument("--max-per-user", type=int, default=80,
                        help="maximum interactions kept per user")
    parser.add_argument("--reviews-per-user", type=int, default=80)
    parser.add_argument("--review-limit", type=int, default=60000)
    args = parser.parse_args()

    try:
        source_files = find_source_files(os.path.abspath(args.raw_dir))
    except FileNotFoundError as exc:
        parser.error(str(exc))

    os.makedirs(OUT_DIR, exist_ok=True)
    started = time.time()

    books = prepare_books(source_files["books"], args.top_books, args.min_desc_len)
    book_ids = {b["book_id"] for b in books}

    users, user_counts = select_users(source_files["interactions"], book_ids, args.min_rating,
                                      args.min_positives, args.target_users)
    user_ids = set(users)

    interactions = prepare_interactions(source_files["interactions"], book_ids, user_ids,
                                        args.max_per_user)
    reviews = prepare_reviews(source_files["reviews"], book_ids, user_ids, args.reviews_per_user,
                              args.review_limit, 1200)

    write_jsonl(os.path.join(OUT_DIR, "books.jsonl"), books)
    write_jsonl(os.path.join(OUT_DIR, "interactions.jsonl"), interactions)
    write_jsonl(os.path.join(OUT_DIR, "reviews.jsonl"), reviews)

    stats = {
        "source_files": source_files,
        "parameters": vars(args),
        "counts": {
            **user_counts,
            "books": len(books),
            "users": len(users),
            "interactions": len(interactions),
            "positive_interactions": sum(i["rating"] >= args.min_rating for i in interactions),
            "reviews": len(reviews),
        },
        "elapsed_seconds": round(time.time() - started, 1),
    }
    stats_path = os.path.join(OUT_DIR, "dataset_stats.json")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
    log(f"Wrote {stats_path}")
    log(json.dumps(stats["counts"], indent=2))
    log(f"Done in {stats['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
