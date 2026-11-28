"""
A modern Tkinter GUI for the content-based book recommender.

Run from the project root:
    python -m src.gui
"""

from __future__ import annotations

import os
import random
import tkinter as tk
from tkinter import ttk

import joblib

from config import MIN_RATING, MODEL_PATH, TOP_N

# Palette
BG = "#eef2f6"
CARD = "#ffffff"
PRIMARY = "#1f6f78"
PRIMARY_DARK = "#15505a"
ACCENT = "#e9c46a"
TEXT = "#1d2b3a"
MUTED = "#6b7f92"
ERROR = "#c0392b"
SUCCESS = "#2d6a4f"
LINE = "#dce4ec"
Pill_BG = "#e5f3f0"

FONT_TITLE = ("Segoe UI", 19, "bold")
FONT_SUB = ("Segoe UI", 10)
FONT_HEAD = ("Segoe UI", 10, "bold")
FONT_BODY = ("Segoe UI", 9)
FONT_CARD_TITLE = ("Segoe UI", 11, "bold")


def round_rect(canvas: tk.Canvas, x1, y1, x2, y2, radius=12, **kwargs):
    """Draw a rounded rectangle on a Canvas."""
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    points = [
        x1 + r, y1, x2 - r, y1, x2, y1,
        x2, y1 + r, x2, y2 - r, x2, y2,
        x2 - r, y2, x1 + r, y2, x1, y2,
        x1, y2 - r, x1, y1 + r, x1, y1,
    ]
    return canvas.create_polygon(points, smooth=True, **kwargs)


def shorten(text: str, limit: int) -> str:
    """Truncate text for display without breaking the layout."""
    text = text or ""
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


class ResultCard(tk.Canvas):
    """One recommendation, drawn as a rounded card with a rank badge and score pill."""

    def __init__(self, master, rank: int, book: dict, score: float):
        super().__init__(master, height=96, bg=BG, highlightthickness=0)
        self.rank = rank
        self.book = book
        self.score = score
        self.hover = False
        self.bind("<Configure>", lambda event: self.draw())
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, _event):
        self.hover = True
        self.draw()

    def _on_leave(self, _event):
        self.hover = False
        self.draw()

    def draw(self):
        self.delete("all")
        w = self.winfo_width()
        if w < 120:
            return

        fill = "#f8fbfc" if self.hover else CARD
        round_rect(self, 2, 2, w - 2, 94, radius=14, fill=fill,
                   outline=ACCENT if self.hover else LINE, width=2)

        # Rank badge
        badge_fill = PRIMARY if self.rank <= 3 else "#6b8e95"
        round_rect(self, 14, 16, 56, 54, radius=9, fill=badge_fill)
        self.create_text(35, 35, text=str(self.rank), fill="white",
                         font=("Segoe UI", 15, "bold"))

        # Text block
        title = shorten(self.book.get("title", "Unknown"), int((w - 200) / 8))
        authors = ", ".join(self.book.get("authors") or []) or "unknown"
        genres = ", ".join((self.book.get("shelves") or [])[:4]) or "none"
        self.create_text(72, 22, anchor="w", text=title,
                         font=FONT_CARD_TITLE, fill=TEXT)
        self.create_text(72, 44, anchor="w", text="Author(s): " + shorten(authors, 34),
                         font=FONT_BODY, fill=MUTED)
        self.create_text(72, 61, anchor="w", text="Genres: " + shorten(genres, 34),
                         font=FONT_BODY, fill=MUTED)
        self.create_text(72, 78, anchor="w",
                         text="Avg. rating: " + str(self.book.get("average_rating") or "n/a"),
                         font=("Segoe UI", 8), fill=MUTED)

        # Similarity score pill
        round_rect(self, w - 116, 18, w - 16, 52, radius=10, fill=Pill_BG)
        self.create_text(w - 66, 29, text=f"{self.score:.3f}",
                         font=("Segoe UI", 11, "bold"), fill=PRIMARY_DARK)
        self.create_text(w - 66, 44, text="similarity",
                         font=("Segoe UI", 8), fill=MUTED)


class RecommenderApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Book Recommender - Content-Based Filtering")
        self.root.geometry("1120x820")
        self.root.minsize(940, 660)
        self.root.configure(bg=BG)

        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run 'python -m src.train_evaluate' first.")

        payload = joblib.load(MODEL_PATH)
        self.recommender = payload["recommender"]
        self.user_history = payload["user_history"]
        self.metrics = payload.get("metrics", {})
        self.samples = sorted(self.user_history)[:15]

        self._configure_styles()
        self._build_widgets()

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Side.TFrame", background=CARD)
        style.configure("Header.TFrame", background=PRIMARY_DARK)
        style.configure("Custom.TEntry", fieldbackground="white", padding=8,
                        borderwidth=1, relief="flat", foreground=TEXT)
        style.configure("Accent.TButton", background=PRIMARY, foreground="white",
                        borderwidth=0, padding=(18, 9),
                        font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", PRIMARY_DARK)])
        style.configure("Soft.TButton", background="#dde7ef", foreground=PRIMARY_DARK,
                        borderwidth=0, padding=(12, 9),
                        font=("Segoe UI", 9, "bold"))
        style.map("Soft.TButton", background=[("active", "#cfdde8")])

    def _build_widgets(self) -> None:
        # ---- Header -------------------------------------------------------
        header = ttk.Frame(self.root, style="Header.TFrame", height=104)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        tk.Frame(header, bg=ACCENT, width=5).pack(side=tk.LEFT, fill=tk.Y)
        title_box = tk.Frame(header, bg=PRIMARY_DARK)
        title_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=22, pady=16)
        tk.Label(title_box, text="Book Recommender", bg=PRIMARY_DARK, fg="white",
                 font=FONT_TITLE).pack(anchor="w")
        tk.Label(title_box,
                 text="Content-based filtering  \u2022  TF-IDF + cosine similarity  \u2022  top 5 picks",
                 bg=PRIMARY_DARK, fg="#b9d6d9", font=FONT_SUB).pack(anchor="w", pady=(4, 0))
        if self.metrics:
            vals = self.metrics["content_based"]
            tk.Label(header,
                     text=f"P@5 {vals['precision_at_5']:.3f}   |   "
                          f"Recall@5 {vals['recall_at_5']:.3f}   |   "
                          f"MAP@5 {vals['map_at_5']:.3f}",
                     bg=PRIMARY_DARK, fg="#b9d6d9", font=FONT_SUB).pack(
                         side=tk.RIGHT, padx=24)

        # ---- Body ---------------------------------------------------------
        body = ttk.Frame(self.root, padding=16)
        body.pack(fill=tk.BOTH, expand=True)

        # Left sidebar: user profile
        sidebar = ttk.Frame(body, style="Side.TFrame", width=282)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 16))
        sidebar.pack_propagate(False)
        self._build_sidebar(sidebar)

        # Right: input + results
        right = ttk.Frame(body)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        input_bar = ttk.Frame(right)
        input_bar.pack(fill=tk.X, pady=(0, 14))
        tk.Label(input_bar, text="User ID", bg=BG, fg=TEXT,
                 font=FONT_HEAD).pack(anchor="w", pady=(0, 6))

        entry_row = ttk.Frame(input_bar)
        entry_row.pack(fill=tk.X)
        self.user_var = tk.StringVar()
        self.user_entry = ttk.Entry(entry_row, textvariable=self.user_var,
                                    style="Custom.TEntry", font=("Segoe UI", 10))
        self.user_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
        self.user_entry.bind("<Return>", lambda event: self.recommend())
        ttk.Button(entry_row, text="Recommend", style="Accent.TButton",
                   command=self.recommend).pack(side=tk.LEFT, padx=(10, 6))
        ttk.Button(entry_row, text="Sample", style="Soft.TButton",
                   command=self.use_sample).pack(side=tk.LEFT)

        tk.Label(input_bar,
                 text="Enter a user ID or click Sample to try one from the dataset.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8)).pack(anchor="w", pady=(6, 0))

        # Scrollable result area
        canvas = tk.Canvas(right, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(right, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.cards_frame = tk.Frame(canvas, bg=BG)
        canvas.create_window((0, 0), window=self.cards_frame, anchor="nw")
        self.cards_frame.bind(
            "<Configure>", lambda event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda event: canvas.itemconfigure(1, width=event.width))
        self.results_canvas = canvas

        self.empty_label = tk.Label(
            self.cards_frame,
            text="No recommendations yet.\n\nEnter a user ID and click Recommend.",
            bg=BG, fg=MUTED, font=("Segoe UI", 11), justify=tk.CENTER)
        self.empty_label.pack(pady=80)

        # ---- Status bar ---------------------------------------------------
        self.status = tk.Label(self.root, text="Ready", bg="#dde7ef", fg=PRIMARY_DARK,
                               font=("Segoe UI", 9), anchor="w", padx=16, pady=7)
        self.status.pack(fill=tk.X, side=tk.BOTTOM)

    def _build_sidebar(self, parent) -> None:
        tk.Frame(parent, bg=PRIMARY, height=4).pack(fill=tk.X)
        tk.Label(parent, text="USER PROFILE", bg=CARD, fg=PRIMARY,
                 font=FONT_HEAD).pack(anchor="w", padx=18, pady=(18, 8))

        self.profile_id = tk.Label(parent, text="No user selected", bg=CARD, fg=TEXT,
                                   font=("Segoe UI", 10, "bold"), wraplength=232,
                                   justify=tk.LEFT)
        self.profile_id.pack(anchor="w", padx=18)

        self.profile_stats = tk.Label(parent, text="", bg=CARD, fg=MUTED,
                                      font=FONT_BODY, justify=tk.LEFT)
        self.profile_stats.pack(anchor="w", padx=18, pady=(8, 12))

        tk.Frame(parent, bg=LINE, height=1).pack(fill=tk.X, padx=18)
        tk.Label(parent, text="TOP-RATED BOOKS", bg=CARD, fg=PRIMARY,
                 font=FONT_HEAD).pack(anchor="w", padx=18, pady=(14, 6))
        self.profile_books = tk.Label(parent, text="\u2014", bg=CARD, fg=TEXT,
                                      font=FONT_BODY, justify=tk.LEFT, wraplength=232)
        self.profile_books.pack(anchor="w", padx=18)

        tk.Frame(parent, bg=LINE, height=1).pack(fill=tk.X, padx=18, pady=(14, 0))
        tk.Label(parent, text="TOP GENRES", bg=CARD, fg=PRIMARY,
                 font=FONT_HEAD).pack(anchor="w", padx=18, pady=(14, 6))
        self.profile_genres = tk.Label(parent, text="\u2014", bg=CARD, fg=TEXT,
                                       font=FONT_BODY, justify=tk.LEFT, wraplength=232)
        self.profile_genres.pack(anchor="w", padx=18)

    def use_sample(self) -> None:
        """Fill the entry with a random sample user ID."""
        self.user_var.set(random.choice(self.samples))
        self.status.config(text="Sample user ID inserted. Click Recommend.", fg=PRIMARY_DARK)

    def clear(self) -> None:
        for widget in self.cards_frame.winfo_children():
            widget.destroy()
        self.empty_label = None
        self.status.config(text="", fg=PRIMARY_DARK)

    def _update_profile(self, user_id: str, history) -> None:
        """Fill the sidebar with genuine statistics from the user's history."""
        self.profile_id.config(text=user_id)
        rated = [(bid, r) for bid, r in history if r > 0]
        avg = sum(r for _, r in rated) / len(rated) if rated else 0.0
        self.profile_stats.config(
            text=f"Interactions: {len(history)}\n"
                 f"Rated books: {len(rated)}\n"
                 f"Average rating: {avg:.2f} / 5")

        top = sorted(history, key=lambda pair: -pair[1])[:3]
        books = []
        for rank, (bid, _) in enumerate(top, start=1):
            title = self.recommender.book_by_id(bid).get("title", bid)
            books.append(f"{rank}. {shorten(title, 38)}")
        self.profile_books.config(text="\n".join(books) or "\u2014")

        genres: dict[str, int] = {}
        for bid, rating in top:
            for shelf in self.recommender.book_by_id(bid).get("shelves") or []:
                genres[shelf] = genres.get(shelf, 0) + 1
        top_genres = sorted(genres, key=lambda g: (-genres[g], g))[:6]
        self.profile_genres.config(text=", ".join(top_genres) or "\u2014")

    def recommend(self) -> None:
        for widget in self.cards_frame.winfo_children():
            widget.destroy()

        user_id = self.user_var.get().strip()
        if not user_id:
            tk.Label(self.cards_frame, text="Please enter a user ID.", bg=BG,
                     fg=ERROR, font=("Segoe UI", 11)).pack(pady=80)
            self.status.config(text="Please enter a user ID.", fg=ERROR)
            return

        history = self.user_history.get(user_id)
        if not history:
            tk.Label(self.cards_frame,
                     text=f"Unknown user ID: {user_id}\nNo interactions found.",
                     bg=BG, fg=ERROR, font=("Segoe UI", 11), justify=tk.CENTER).pack(pady=80)
            self.status.config(text=f"Unknown user ID '{user_id}'.", fg=ERROR)
            return

        self._update_profile(user_id, history)
        profile = self.recommender.profile_from_ratings(history, min_rating=MIN_RATING)
        if profile is None:
            tk.Label(self.cards_frame,
                     text=f"This user has no books rated {MIN_RATING} or higher.",
                     bg=BG, fg=ERROR, font=("Segoe UI", 11)).pack(pady=80)
            self.status.config(text="Not enough positive ratings for this user.", fg=ERROR)
            return

        seen = {bid for bid, _ in history}
        recommendations = self.recommender.recommend_for_profile(
            profile, exclude_ids=seen, top_n=TOP_N)
        if not recommendations:
            tk.Label(self.cards_frame, text="No new recommendations available.",
                     bg=BG, fg=ERROR, font=("Segoe UI", 11)).pack(pady=80)
            self.status.config(text="No new recommendations available.", fg=ERROR)
            return

        for rank, (bid, score) in enumerate(recommendations, start=1):
            card = ResultCard(self.cards_frame, rank,
                              self.recommender.book_by_id(bid), score)
            card.pack(fill=tk.X, padx=6, pady=4)

        self.status.config(
            text=f"Showing top {len(recommendations)} new books for user {user_id} "
                 "(already-read books excluded).",
            fg=SUCCESS)


def main() -> None:
    root = tk.Tk()
    RecommenderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
