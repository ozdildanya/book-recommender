import unittest

from src.data_utils import collapse_works, train_test_split
from src.evaluation import count_alternate_editions, recall_at_cutoffs


class WorkGroupingTests(unittest.TestCase):
    def test_representative_highest_rating_and_missing_ids(self):
        books = [
            {"book_id": "b", "work_id": "shared", "ratings_count": 16},
            {"book_id": "a", "work_id": "shared", "ratings_count": 16},
            {"book_id": "c", "work_id": "shared", "ratings_count": 12},
            {"book_id": "d", "work_id": "", "ratings_count": 2},
            {"book_id": "e", "work_id": "0", "ratings_count": 2},
            {"book_id": "f", "ratings_count": 1},
        ]
        ratings = [
            {"user_id": "reader", "book_id": bid, "rating": rating}
            for bid, rating in [("b", 5), ("a", 2), ("c", 1), ("d", 4), ("e", 4), ("f", 4)]
        ]
        catalogue, interactions = collapse_works(books, ratings)
        self.assertEqual([book["book_id"] for book in catalogue], ["a", "d", "e", "f"])
        self.assertEqual({row["book_id"]: row["rating"] for row in interactions},
                         {"a": 5, "d": 4, "e": 4, "f": 4})
        train, seen, test = train_test_split(interactions)
        self.assertFalse(set(train["reader"]) & test["reader"])
        self.assertFalse(seen["reader"] & test["reader"])
        self.assertEqual(seen["reader"] | test["reader"], {"a", "d", "e", "f"})

    def test_larger_cutoffs_use_the_same_order(self):
        ranking = {"reader": [str(index) for index in range(50)]}
        positives = {"reader": {"1", "19", "40", "unranked"}}
        self.assertEqual(recall_at_cutoffs(ranking, positives), {
            "recall_at_10": 0.25,
            "recall_at_20": 0.5,
            "recall_at_50": 0.75,
        })

    def test_counts_recommended_alternate_editions_of_observed_works(self):
        catalogue = {"read": ("work", "w"), "alt": ("work", "w"), "alt2": ("work", "w"),
                     "new": ("work", "x"), "missing": ("edition", "missing")}
        ranked = {"a": [("alt", .9), ("new", .8), ("alt2", .7)],
                  "b": [("missing", .5)]}
        seen = {"a": {"read"}, "b": {"read"}}
        held_out = {"a": {"alt"}, "b": {"missing"}}
        self.assertEqual(count_alternate_editions(ranked, seen, held_out, catalogue, 2), {
            "alternate_slots": 1, "slots": 3, "readers": 1, "alternate_hits": 1,
        })


if __name__ == "__main__":
    unittest.main()
