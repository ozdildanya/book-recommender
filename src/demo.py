"""A fictional catalog for trying the GUI without downloading Goodreads."""

from .recommender import ContentBasedRecommender


def make_demo():
    shelves = (
        ("maritime-history", "exploration", "Harper Stone",
         "A maritime history of navigation, coastal expeditions and ocean trade.",
         ("The Cold Harbor", "The Map Room", "Lanterns at Sea", "The Northern Passage",
          "Across the Sound", "Signals in the Fog", "A Survey of Tides", "Harbor Almanac")),
        ("biography", "art-history", "Mira Field",
         "A biography drawn from studio notebooks and the letters of working artists.",
         ("A Studio in Winter", "The Map Room", "Portraits at Noon", "The Color Notebook",
          "A Life in Charcoal", "The Workshop Window", "Letters from the Gallery", "Blue Years")),
    )
    books = []
    for genre, subject, author, description, titles in shelves:
        for title in titles:
            books.append({"book_id": f"demo-{len(books) + 1:02d}", "title": title,
                          "authors": [author], "author_names": [author],
                          "description": description, "shelves": [genre, subject]})
    return {
        "recommender": ContentBasedRecommender(books),
        "user_history": {"reader-a": [("demo-01", 5), ("demo-02", 4), ("demo-03", 4)],
                         "reader-b": [("demo-09", 5), ("demo-10", 4)]},
        "sample_user_id": "reader-a",
    }
