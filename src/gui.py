"""Tkinter interface for the local Goodreads model or the fictional demo."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from urllib.parse import urlsplit
import webbrowser

import joblib

from config import MIN_RATING, MODEL_PATH, TOP_N

BG = "#f4f7fa"
PANEL = "#ffffff"
CARD = "#ffffff"
LINE = "#ccd8e0"
TEXT = "#203344"
MUTED = "#4f6473"
ACCENT = "#1f5977"
TINT = "#e9f3f8"
CHART_BLUE = "#287aa3"
ERROR = "#9c3032"
BODY = ("Segoe UI", 10)
STRONG = ("Segoe UI", 10, "bold")
TITLE = ("Segoe UI", 13, "bold")


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "\u2026"


def goodreads_url(value: str) -> str:
    try:
        url = urlsplit(value or "")
    except ValueError:
        return ""
    if (url.scheme in {"https", "http"} and url.netloc.lower() in {"goodreads.com", "www.goodreads.com"}
            and url.path.startswith("/book/show/")):
        return url._replace(scheme="https").geturl()
    return ""


def label(parent, text="", **kwargs):
    options = {"bg": parent.cget("bg"), "fg": TEXT, "font": BODY, **kwargs}
    return tk.Label(parent, text=text, **options)


def button(parent, text, command, *, primary=False):
    return tk.Button(parent, text=text, command=command, font=STRONG,
                     fg=PANEL if primary else TEXT, bg=ACCENT if primary else CARD,
                     activeforeground=PANEL if primary else ACCENT,
                     activebackground=CHART_BLUE if primary else TINT, relief=tk.FLAT,
                     padx=12, pady=6, highlightthickness=1, highlightbackground=LINE,
                     highlightcolor=ACCENT, cursor="hand2")


def tags(parent, shelves, limit=3):
    for shelf in shelves[:limit]:
        label(parent, shorten(shelf, 22), font=("Segoe UI", 9),
              bg=TINT, fg=ACCENT, padx=6, pady=1).pack(side=tk.LEFT, padx=(0, 5))


class ResultCard(tk.Frame):
    """One ranked result, with an optional explanation and source link."""

    def __init__(self, master, rank: int, book: dict, score: float, why: str = ""):
        super().__init__(master, bg=CARD, highlightthickness=1, highlightbackground=LINE,
                         padx=12, pady=6)
        label(self, str(rank), bg=TINT, fg=ACCENT, font=TITLE, width=3, pady=3).pack(
            side=tk.LEFT, anchor="n", padx=(0, 10))
        match = tk.Frame(self, bg=CARD, width=98)
        match.pack(side=tk.RIGHT, anchor="n", padx=(8, 0))
        label(match, f"Match  {score:.3f}", font=("Segoe UI", 9), fg=MUTED).pack(anchor="e")
        bar = tk.Canvas(match, width=84, height=5, bg=CARD, highlightthickness=0)
        bar.pack(anchor="e", pady=(4, 2))
        bar.create_rectangle(0, 0, 84, 5, fill=LINE, outline="")
        bar.create_rectangle(0, 0, 84 * max(0, min(score, 1.0)), 5, fill=CHART_BLUE, outline="")
        url = goodreads_url(book.get("url"))
        if url:
            button(match, "Goodreads", lambda: webbrowser.open(url)).pack(anchor="e", pady=(3, 0))

        info = tk.Frame(self, bg=CARD)
        info.pack(side=tk.LEFT, fill=tk.X, expand=True)
        title = label(info, book.get("title") or "Untitled", font=TITLE,
                      anchor="w", justify=tk.LEFT)
        title.pack(fill=tk.X)
        info.bind("<Configure>", lambda event: title.config(wraplength=event.width))
        authors = book.get("author_names") or [f"Author #{name}" for name in book.get("authors", [])]
        details = " · ".join(filter(None, (", ".join(authors), book.get("average_rating"))))
        if details:
            label(info, shorten(details, 73), fg=MUTED, anchor="w").pack(fill=tk.X)
        if book.get("shelves"):
            genre_row = tk.Frame(info, bg=CARD)
            genre_row.pack(anchor="w", pady=(3, 0))
            tags(genre_row, book["shelves"])
        if why:
            label(info, shorten(f"Because you liked {why}", 83), fg=ACCENT, anchor="w").pack(
                fill=tk.X, pady=(2, 0))


class RecommenderApp:
    def __init__(self, root: tk.Tk, *, demo: bool = False):
        self.root = root
        self.demo = demo
        if demo:
            from .demo import make_demo
            payload = make_demo()
        else:
            if not Path(MODEL_PATH).is_file():
                raise FileNotFoundError(
                    "Local model missing. Run python -m src.train_evaluate or python -m src.gui --demo."
                )
            payload = joblib.load(MODEL_PATH)

        self.recommender = payload["recommender"]
        self.user_history = payload["user_history"]
        self.sample_user = payload.get("sample_user_id") or next(iter(sorted(self.user_history)), None)
        self.sample_alias = "Sample reader A"
        self.catalog = {book["book_id"]: book for book in self.recommender.books}
        self.mode = "user"
        self.choice_query = None
        self.book_choices = {}
        root.title("Book Recommender")
        root.geometry("1080x810")
        root.minsize(820, 600)
        root.configure(bg=BG)
        self._build_widgets("Fictional demo" if demo else
                            ("Edition-level model" if payload.get("metrics", {}).get("unit") != "work" else ""))

    def _build_widgets(self, model_label):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Vertical.TScrollbar", background=LINE, troughcolor=BG,
                        bordercolor=BG, arrowcolor=MUTED)
        top = tk.Frame(self.root, bg=PANEL, padx=18, pady=10)
        top.pack(fill=tk.X)
        label(top, "Book recommender", fg=ACCENT, font=("Segoe UI", 16, "bold")).pack(side=tk.LEFT)
        if model_label:
            label(top, model_label, fg=ACCENT, padx=12).pack(side=tk.LEFT)
        self.mode_buttons = {}
        for mode, text in (("book", "Similar to a book"), ("user", "For a user")):
            control = button(top, text, lambda value=mode: self.set_mode(value))
            control.pack(side=tk.RIGHT, padx=(7, 0))
            self.mode_buttons[mode] = control

        form = tk.Frame(self.root, bg=PANEL, padx=18, pady=8)
        form.pack(fill=tk.X, pady=(1, 0))
        self.prompt = label(form, anchor="w", font=STRONG)
        self.prompt.pack(fill=tk.X, pady=(0, 3))
        controls = tk.Frame(form, bg=PANEL)
        controls.pack(fill=tk.X)
        self.user_var = tk.StringVar()
        self.entry = tk.Entry(controls, textvariable=self.user_var, bg=CARD, fg=TEXT, font=BODY,
                              insertbackground=TEXT, relief=tk.FLAT, highlightthickness=1,
                              highlightbackground=LINE, highlightcolor=ACCENT)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=7)
        self.entry.bind("<Return>", lambda _event: self.recommend())
        self.sample_button = button(controls, "Sample user", self.use_sample)
        self.sample_button.pack(side=tk.LEFT, padx=(8, 0))
        self.recommend_button = button(controls, "Recommend", self.recommend, primary=True)
        self.recommend_button.pack(side=tk.LEFT, padx=(8, 0))
        self.book_choice = ttk.Combobox(form, state="readonly", font=BODY)
        self.book_choice.bind("<<ComboboxSelected>>", lambda _event: self.recommend())
        self.inline_error = label(form, fg=ERROR, anchor="w")

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill=tk.BOTH, expand=True)
        sidebar = tk.Frame(body, bg=TINT, width=208, padx=14, pady=15)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 1))
        sidebar.pack_propagate(False)
        self.sidebar_title = label(sidebar, font=STRONG, justify=tk.LEFT, wraplength=175)
        self.sidebar_title.pack(anchor="w")
        self.profile_stats = label(sidebar, fg=MUTED, justify=tk.LEFT, wraplength=175)
        self.profile_stats.pack(anchor="w", pady=(6, 12))
        self.profile_books = label(sidebar, justify=tk.LEFT, wraplength=175)
        self.profile_books.pack(anchor="w")
        self.profile_genres = label(sidebar, fg=MUTED, justify=tk.LEFT, wraplength=175)
        self.profile_genres.pack(anchor="w", pady=12)

        results = tk.Frame(body, bg=BG)
        results.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0), pady=7)
        self.results_canvas = tk.Canvas(results, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(results, command=self.results_canvas.yview)
        self.results_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.cards_frame = tk.Frame(self.results_canvas, bg=BG)
        cards = self.results_canvas.create_window((0, 0), window=self.cards_frame, anchor="nw")
        self.cards_frame.bind("<Configure>", lambda _event: self.results_canvas.configure(
            scrollregion=self.results_canvas.bbox("all")))
        self.results_canvas.bind("<Configure>", lambda event: self.results_canvas.itemconfigure(
            cards, width=event.width))
        self.root.bind("<MouseWheel>", lambda event: self.results_canvas.yview_scroll(
            -int(event.delta / 120), "units"))
        self.status = label(self.root, bg=PANEL, fg=MUTED, anchor="w", padx=18, pady=5)
        self.status.pack(fill=tk.X)
        self.set_mode("user")
        self.entry.focus_set()

    def clear(self):
        for widget in self.cards_frame.winfo_children():
            widget.destroy()
        for widget in (self.sidebar_title, self.profile_stats, self.profile_books, self.profile_genres,
                       self.inline_error, self.status):
            widget.config(text="")
        self.inline_error.pack_forget()
        self.results_canvas.yview_moveto(0)

    def show_error(self, message):
        self.inline_error.config(text=message)
        self.inline_error.pack(fill=tk.X, pady=(4, 0))

    def set_mode(self, mode):
        self.mode = mode
        self.clear()
        self.user_var.set("")
        self.book_choice.pack_forget()
        self.choice_query = None
        for value, control in self.mode_buttons.items():
            control.config(bg=TINT if value == mode else CARD, fg=ACCENT if value == mode else TEXT)
        if mode == "user":
            self.prompt.config(text="User ID")
            if self.sample_user:
                self.sample_button.pack(side=tk.LEFT, before=self.recommend_button,
                                        padx=(8, 0))
        else:
            self.prompt.config(text="Book title or catalog ID")
            self.sample_button.pack_forget()

    def use_sample(self):
        if self.sample_user:
            self.user_var.set(self.sample_alias)

    def _profile(self, display_name, history):
        liked = [(bid, rating) for bid, rating in history if rating >= MIN_RATING]
        rated = [rating for _, rating in history if rating > 0]
        self.sidebar_title.config(text=display_name)
        if rated:
            self.profile_stats.config(text=f"{len(liked)} liked books\n{sum(rated) / len(rated):.2f} average rating")
        top = sorted(liked, key=lambda pair: -pair[1])[:3]
        titles = [shorten(self.catalog[bid]["title"], 45) for bid, _ in top]
        if titles:
            self.profile_books.config(text="Highly rated\n" + "\n".join(titles))
        genres = Counter(shelf for bid, _ in liked for shelf in self.catalog[bid].get("shelves", []))
        if genres:
            self.profile_genres.config(text="Top genres\n" + "\n".join(genre for genre, _ in genres.most_common(5)))

    def _lookup_book(self, text):
        if text in self.catalog:
            return text
        if self.choice_query == text and self.book_choice.get() in self.book_choices:
            return self.book_choices[self.book_choice.get()]
        query = text.casefold()
        exact = []
        partial = []
        for bid, book in self.catalog.items():
            titles = [book.get(key, "").casefold() for key in ("title", "title_without_series")]
            if query in titles:
                exact.append(bid)
            elif any(query in title for title in titles):
                partial.append(bid)
        matches = exact or partial
        if len(matches) == 1:
            return matches[0]
        if not matches:
            self.show_error("No book matches that title or ID.")
            return None
        self.choice_query = text
        self.book_choices = {f"{self.catalog[bid]['title']} [#{bid}]": bid for bid in matches}
        self.book_choice.configure(values=sorted(self.book_choices))
        self.book_choice.set("")
        self.book_choice.pack(fill=tk.X, pady=(4, 0))
        self.show_error("Choose a matching book.")
        return None

    def recommend(self):
        self.clear()
        self.book_choice.pack_forget()
        value = self.user_var.get().strip()
        explanations = {}
        if not value:
            self.show_error("Enter a user ID." if self.mode == "user" else "Enter a book title or ID.")
            return
        if self.mode == "user":
            user = self.sample_user if value == self.sample_alias else value
            history = self.user_history.get(user)
            if not history:
                self.show_error("Unknown user ID.")
                return
            self._profile(self.sample_alias if user == self.sample_user else value, history)
            profile = self.recommender.profile_from_ratings(history, min_rating=MIN_RATING)
            if profile is None:
                self.show_error(f"This reader has no usable ratings of {MIN_RATING} stars or higher.")
                return
            seen = {bid for bid, _ in history}
            ranked = self.recommender.recommend_for_profile(profile, exclude_ids=seen, top_n=TOP_N)
            explanations = self.recommender.closest_liked_books(
                history, [bid for bid, _ in ranked], min_rating=MIN_RATING)
        else:
            book_id = self._lookup_book(value)
            if book_id is None:
                return
            book = self.catalog[book_id]
            self.sidebar_title.config(text=book["title"])
            self.profile_genres.config(text="\n".join(book.get("shelves", [])[:5]))
            ranked = self.recommender.recommend_similar(book_id, top_n=TOP_N)
        if not ranked:
            self.show_error("No recommendations available for this selection.")
            return
        for rank, (bid, score) in enumerate(ranked, start=1):
            ResultCard(self.cards_frame, rank, self.catalog[bid], score, explanations.get(bid, "")).pack(
                fill=tk.X, padx=(0, 8), pady=(0, 5))
        self.status.config(text=f"{len(ranked)} recommendations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="use a small fictional book catalog")
    args = parser.parse_args()
    if not args.demo and not Path(MODEL_PATH).is_file():
        parser.error("Local model missing. Run python -m src.train_evaluate or rerun with --demo.")
    root = tk.Tk()
    RecommenderApp(root, demo=args.demo)
    root.mainloop()


if __name__ == "__main__":
    main()
