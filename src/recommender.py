"""TF-IDF content vectors, cosine similarity and top-5 recommendation logic."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data_utils import build_content, deduplicate_books


class ContentBasedRecommender:
    """
    Content-based filtering over book metadata.

    Each book is represented by a TF-IDF vector built from its cleaned title,
    shelves/genres, authors, publisher, year and description. A user profile is
    the mean vector of the books they rated highly. Candidates are ranked by
    cosine similarity to that profile.
    """

    def __init__(self, books: list[dict], max_features: int = 20000,
                 min_df: int = 2, max_df: float = 0.85,
                 ngram_range: tuple[int, int] = (1, 2), fields=None):
        self.books = deduplicate_books(books)
        self.book_ids = [b["book_id"] for b in self.books]
        self.index_of = {bid: i for i, bid in enumerate(self.book_ids)}
        self.corpus = [build_content(b, fields=fields) for b in self.books]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=None,          # stopwords already removed in build_content
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            sublinear_tf=True,
            strip_accents="unicode",
            norm="l2",
        )
        self.item_vectors = self.vectorizer.fit_transform(self.corpus)

    # -- profiles ----------------------------------------------------------
    def profile_from_ratings(self, rated: list[tuple[str, int]] | list[str],
                             min_rating: int = 4) -> np.ndarray | None:
        """
        Build a normalised user profile vector from (book_id, rating) pairs or
        from a list of positively rated book_ids.
        """
        rows = []
        for item in rated or []:
            if isinstance(item, (tuple, list)):
                bid, rating = item[0], item[1]
                if rating < min_rating:
                    continue
            else:
                bid = item
            idx = self.index_of.get(str(bid))
            if idx is not None:
                rows.append(idx)
        if not rows:
            return None
        vector = np.asarray(self.item_vectors[rows].mean(axis=0)).ravel()
        norm = np.linalg.norm(vector)
        return vector / norm if norm else None

    # -- ranking -----------------------------------------------------------
    def _rank(self, scores: np.ndarray, exclude_ids, top_n: int):
        """Mask excluded books and return the top-n (book_id, score) pairs."""
        for bid in exclude_ids or []:
            idx = self.index_of.get(str(bid))
            if idx is not None:
                scores[idx] = -np.inf
        order = np.argsort(-scores)
        return [(self.book_ids[i], float(scores[i])) for i in order[:top_n]
                if np.isfinite(scores[i])]

    def recommend_for_profile(self, profile: np.ndarray | None,
                              exclude_ids=None, top_n: int = 5):
        """Recommend books most similar to a user profile vector."""
        if profile is None:
            return []
        scores = np.asarray(self.item_vectors @ profile.reshape(-1, 1)).ravel()
        return self._rank(scores, exclude_ids, top_n)

    def recommend_for_user(self, ratings: list[tuple[str, int]],
                           exclude_ids=None, top_n: int = 5,
                           min_rating: int = 4):
        """Convenience wrapper: build the profile and recommend."""
        profile = self.profile_from_ratings(ratings, min_rating=min_rating)
        return self.recommend_for_profile(profile, exclude_ids, top_n)

    def recommend_similar(self, book_id: str, top_n: int = 5):
        """Item-to-item recommendations using cosine similarity between books."""
        idx = self.index_of.get(str(book_id))
        if idx is None:
            return []
        sim = np.asarray(cosine_similarity(
            self.item_vectors[idx], self.item_vectors)).ravel()
        return self._rank(sim, {str(book_id)}, top_n)

    def closest_liked_books(self, history, candidates, min_rating: int = 4):
        """Identify the most similar positively rated book for each candidate."""
        liked = [self.index_of[bid] for bid, rating in history
                 if rating >= min_rating and bid in self.index_of]
        if not liked or not candidates:
            return {}
        rows = [self.index_of[bid] for bid in candidates]
        scores = (self.item_vectors[liked] @ self.item_vectors[rows].T).toarray()
        matches = scores.argmax(axis=0)
        return {bid: self.books[liked[row]]["title"]
                for col, (bid, row) in enumerate(zip(candidates, matches))
                if scores[row, col] > 0}

    # -- helpers -----------------------------------------------------------
    def book_by_id(self, book_id: str) -> dict:
        idx = self.index_of.get(str(book_id))
        return self.books[idx] if idx is not None else {}

    def describe(self, book_id: str) -> str:
        """Short human-readable description for the GUI."""
        book = self.book_by_id(book_id)
        authors = ", ".join(book.get("authors") or []) or "unknown"
        shelves = ", ".join((book.get("shelves") or [])[:5]) or "none"
        return (f"{book.get('title', book_id)}  |  author(s): {authors}  |  "
                f"genres: {shelves}  |  avg rating: "
                f"{book.get('average_rating') or 'n/a'}")
