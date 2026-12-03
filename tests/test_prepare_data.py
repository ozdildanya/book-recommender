import unittest

from scripts.prepare_data import is_status_shelf


class ShelfFilterTests(unittest.TestCase):
    def test_common_status_variants(self):
        for shelf in (
            "Books I Own", "owned_books", "own-it", "to-read-fiction", "read-in-2016",
            "my-ebooks", "Kindle Unlimited", "home-library", "wishlist",
            "default-shelf", "all-time-favourites",
        ):
            with self.subTest(shelf=shelf):
                self.assertTrue(is_status_shelf(shelf))

    def test_keeps_topical_shelves(self):
        for shelf in ("own-voices", "library-science", "historical-romance", "default-risk"):
            with self.subTest(shelf=shelf):
                self.assertFalse(is_status_shelf(shelf))
