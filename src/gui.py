"""Tkinter interface for the local Goodreads model or the fictional demo."""

from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk
from urllib.parse import urlsplit
import webbrowser

import joblib

from config import MIN_RATING, MODEL_PATH, TOP_N


def _dpi_scale() -> float:
    """Make the process DPI-aware before Tk is created so text renders crisply."""
    if sys.platform != "win32":
        return 1.0
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # system DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    try:
        return max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96.0)
    except Exception:
        return 1.0


DPI_SCALE = _dpi_scale()

# Calm, low-saturation slate-blue palette (easy on the eyes)
BG = "#f1f4f8"
PANEL = "#ffffff"
CARD = "#ffffff"
LINE = "#dbe3ec"
TEXT = "#223344"
MUTED = "#687b8e"
ACCENT = "#3d6287"
DEEP = "#2b4360"
DEEP_HOVER = "#4a7299"
TINT = "#eaf1f8"
CHART_BLUE = "#5f8fb8"
GOLD = "#d9b87c"
SUCCESS = "#3a7763"
ERROR = "#a84646"
def px(value: int) -> int:
    """Scale fixed pixel sizes to the display DPI."""
    return max(1, round(value * DPI_SCALE))


BODY = ("Segoe UI", 11)
SMALL = ("Segoe UI", 10)
STRONG = ("Segoe UI", 11, "bold")
TITLE = ("Segoe UI", 14, "bold")


def shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "\u2026"


def goodreads_url(value: str) -> str:
    try:
        url = urlsplit(value or "")
    except ValueError:
        return ""
    if (url.scheme in {"https", "http"}
            and url.netloc.lower() in {"goodreads.com", "www.goodreads.com"}
            and url.path.startswith("/book/show/")):
        return url._replace(scheme="https").geturl()
    return ""


def round_rect(canvas: tk.Canvas, x1, y1, x2, y2, radius=10, **kwargs):
    """Draw a rounded rectangle on a Canvas."""
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    points = [x1 + r, y1, x2 - r, y1, x2, y1,
              x2, y1 + r, x2, y2 - r, x2, y2,
              x2 - r, y2, x1 + r, y2, x1, y2,
              x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(points, smooth=True, **kwargs)


def label(parent, text="", **kwargs):
    options = {"bg": parent.cget("bg"), "fg": TEXT, "font": BODY, **kwargs}
    return tk.Label(parent, text=text, **options)


def button(parent, text, command, *, primary=False):
    bg = ACCENT if primary else CARD
    fg = PANEL if primary else TEXT
    hover = DEEP_HOVER if primary else TINT
    widget = tk.Button(parent, text=text, command=command, font=STRONG,
                       fg=fg, bg=bg, activeforeground=fg, activebackground=hover,
                       relief=tk.FLAT, padx=14, pady=7, cursor="hand2",
                       highlightthickness=1, highlightbackground=ACCENT if primary else LINE,
                       highlightcolor=ACCENT)
    widget.bind("<Enter>", lambda _e: widget.config(bg=hover))
    widget.bind("<Leave>", lambda _e: widget.config(bg=bg))
    return widget


def pill(parent, text, *, bg=TINT, fg=ACCENT):
    """Small rounded tag built on a Canvas."""
    width = px(max(48, int(len(text) * 6.2) + 16))
    height = px(22)
    canvas = tk.Canvas(parent, width=width, height=height, bg=parent.cget("bg"),
                       highlightthickness=0)
    round_rect(canvas, 1, 1, width - 1, height - 1, radius=px(9), fill=bg, outline="")
    canvas.create_text(width / 2, height / 2, text=text, font=SMALL, fill=fg)
    canvas.pack(side=tk.LEFT, padx=(0, px(5)), pady=(0, px(3)))
    return canvas


def tags(parent, shelves, limit=3):
    for shelf in shelves[:limit]:
        pill(parent, shorten(shelf, 22))


class ResultCard(tk.Frame):
    """One ranked result, with an optional explanation and source link."""

    def __init__(self, master, rank: int, book: dict, score: float, why: str = ""):
        super().__init__(master, bg=CARD, highlightthickness=1, highlightbackground=LINE,
                         padx=13, pady=6)
        self.bind("<Enter>", lambda _e: self.config(highlightbackground=GOLD,
                                                    highlightthickness=2))
        self.bind("<Leave>", lambda _e: self.config(highlightbackground=LINE,
                                                    highlightthickness=1))

        # Rounded rank badge
        bsize = px(42)
        badge = tk.Canvas(self, width=bsize, height=bsize, bg=CARD, highlightthickness=0)
        badge.pack(side=tk.LEFT, anchor="n", padx=(0, px(12)))
        round_rect(badge, 1, 1, bsize - 1, bsize - 1, radius=px(10),
                   fill=ACCENT if rank <= 3 else "#7b93a8")
        badge.create_text(bsize / 2, bsize / 2, text=str(rank),
                          font=("Segoe UI", 16, "bold"), fill=PANEL)

        # Right-hand score panel
        sw, sh = px(104), px(30)
        match = tk.Frame(self, bg=CARD, width=sw)
        match.pack(side=tk.RIGHT, anchor="n", padx=(px(10), 0))
        score_canvas = tk.Canvas(match, width=sw, height=sh, bg=CARD,
                                 highlightthickness=0)
        round_rect(score_canvas, 1, 1, sw - 1, sh - 1, radius=px(9), fill=TINT)
        score_canvas.create_text(sw / 2, sh * 0.33, text=f"{score:.3f}",
                                 font=("Segoe UI", 11, "bold"), fill=DEEP)
        score_canvas.create_text(sw / 2, sh * 0.73, text="similarity",
                                 font=("Segoe UI", 8), fill=MUTED)
        score_canvas.pack(anchor="e")
        bw, bh = px(92), px(5)
        bar = tk.Canvas(match, width=bw, height=bh, bg=CARD, highlightthickness=0)
        bar.pack(anchor="e", pady=(px(4), px(2)))
        bar.create_rectangle(0, 0, bw, bh, fill=LINE, outline="")
        bar.create_rectangle(0, 0, bw * max(0, min(score, 1.0)), bh,
                             fill=CHART_BLUE, outline="")
        url = goodreads_url(book.get("url"))
        if url:
            button(match, "Goodreads", lambda: webbrowser.open(url)).pack(
                anchor="e", pady=(3, 0))

        # Content
        info = tk.Frame(self, bg=CARD)
        info.pack(side=tk.LEFT, fill=tk.X, expand=True)
        title = label(info, book.get("title") or "Untitled", font=TITLE,
                      anchor="w", justify=tk.LEFT)
        title.pack(fill=tk.X)
        info.bind("<Configure>", lambda event: title.config(wraplength=event.width))
        authors = book.get("author_names") or [f"Author #{name}" for name in book.get("authors", [])]
        details = " · ".join(filter(None, (", ".join(authors), book.get("average_rating"))))
        if details:
            label(info, shorten(details, 70), fg=MUTED, anchor="w").pack(fill=tk.X)
        if book.get("shelves"):
            genre_row = tk.Frame(info, bg=CARD)
            genre_row.pack(anchor="w", pady=(2, 0))
            tags(genre_row, book["shelves"])
        if why:
            label(info, shorten(f"Because you liked {why}", 80), fg=ACCENT,
                  font=SMALL, anchor="w").pack(fill=tk.X, pady=(1, 0))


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
        self.user_ids = sorted(self.user_history)
        self.alias_to_user = {str(i): uid for i, uid in enumerate(self.user_ids, 1)}
        self.user_to_alias = {uid: alias for alias, uid in self.alias_to_user.items()}
        self.sample_user = payload.get("sample_user_id") or next(iter(self.user_ids), None)
        self.sample_alias = "Sample reader A"
        self.catalog = {book["book_id"]: book for book in self.recommender.books}
        self.mode = "user"
        self.choice_query = None
        self.book_choices = {}
        root.tk.call("tk", "scaling", DPI_SCALE)
        root.title("Book Recommender")
        root.geometry(f"{round(1080 * DPI_SCALE)}x{round(740 * DPI_SCALE)}")
        root.minsize(round(860 * DPI_SCALE), round(620 * DPI_SCALE))
        root.configure(bg=BG)
        self._build_widgets("Fictional demo" if demo else
                            ("Edition-level model" if payload.get("metrics", {}).get("unit") != "work" else ""))

    def _build_widgets(self, model_label):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("Vertical.TScrollbar", background=LINE, troughcolor=BG,
                        bordercolor=BG, arrowcolor=MUTED)

        # ---- Header banner ------------------------------------------------
        top = tk.Frame(self.root, bg=DEEP, padx=0, pady=0)
        top.pack(fill=tk.X)
        tk.Frame(top, bg=GOLD, width=6).pack(side=tk.LEFT, fill=tk.Y)
        headings = tk.Frame(top, bg=DEEP, padx=18, pady=12)
        headings.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        label(headings, "Book Recommender", fg=PANEL,
              font=("Segoe UI", 19, "bold")).pack(anchor="w")
        subtitle = "Content-based filtering  •  TF-IDF + cosine similarity  •  top 5 picks"
        if model_label:
            subtitle += f"  •  {model_label}"
        label(headings, subtitle, fg="#c4d3e3", font=SMALL).pack(anchor="w", pady=(2, 0))

        self.mode_buttons = {}
        toggle = tk.Frame(top, bg=DEEP, padx=18)
        toggle.pack(side=tk.RIGHT)
        for mode, text in (("book", "Similar to a book"), ("user", "For a user")):
            control = tk.Button(toggle, text=text, font=STRONG, relief=tk.FLAT,
                                cursor="hand2", padx=12, pady=7,
                                command=lambda value=mode: self.set_mode(value))
            control.pack(side=tk.LEFT, padx=(6, 0))
            self.mode_buttons[mode] = control

        # ---- Search form --------------------------------------------------
        form = tk.Frame(self.root, bg=PANEL, padx=20, pady=12)
        form.pack(fill=tk.X)
        self.prompt = label(form, anchor="w", font=STRONG, fg=DEEP)
        self.prompt.pack(fill=tk.X, pady=(0, 6))
        controls = tk.Frame(form, bg=PANEL)
        controls.pack(fill=tk.X)
        self.user_var = tk.StringVar()
        self.entry = tk.Entry(controls, textvariable=self.user_var, bg=BG, fg=TEXT,
                              font=BODY, insertbackground=ACCENT, relief=tk.FLAT,
                              highlightthickness=1, highlightbackground=LINE,
                              highlightcolor=ACCENT)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8)
        self.entry.bind("<FocusIn>", lambda _e: self.entry.config(bg=PANEL))
        self.entry.bind("<FocusOut>", lambda _e: self.entry.config(bg=BG))
        self.entry.bind("<Return>", lambda _event: self.recommend())
        self.sample_button = button(controls, "Sample user", self.use_sample)
        self.sample_button.pack(side=tk.LEFT, padx=(10, 0))
        self.recommend_button = button(controls, "Recommend", self.recommend, primary=True)
        self.recommend_button.pack(side=tk.LEFT, padx=(8, 0))
        self.book_choice = ttk.Combobox(form, state="readonly", font=BODY)
        self.book_choice.bind("<<ComboboxSelected>>", lambda _event: self.recommend())
        self.inline_error = label(form, fg=ERROR, anchor="w")

        # ---- Body ---------------------------------------------------------
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill=tk.BOTH, expand=True)
        sidebar = tk.Frame(body, bg=PANEL, width=236, padx=16, pady=0)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 1))
        sidebar.pack_propagate(False)
        tk.Frame(sidebar, bg=CHART_BLUE, height=4).pack(fill=tk.X, pady=(0, 14))
        self.sidebar_title = label(sidebar, font=TITLE, fg=DEEP, justify=tk.LEFT,
                                   wraplength=200)
        self.sidebar_title.pack(anchor="w")
        self.profile_stats = label(sidebar, fg=MUTED, justify=tk.LEFT, wraplength=200)
        self.profile_stats.pack(anchor="w", pady=(8, 14))
        tk.Frame(sidebar, bg=LINE, height=1).pack(fill=tk.X)
        self.profile_books = label(sidebar, justify=tk.LEFT, wraplength=200)
        self.profile_books.pack(anchor="w", pady=(12, 0))
        tk.Frame(sidebar, bg=LINE, height=1).pack(fill=tk.X, pady=(12, 0))
        self.profile_genres = label(sidebar, fg=MUTED, font=SMALL, justify=tk.LEFT,
                                    wraplength=200)
        self.profile_genres.pack(anchor="w", pady=(10, 0))

        results = tk.Frame(body, bg=BG)
        results.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0), pady=10)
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

        self.status = label(self.root, bg=PANEL, fg=MUTED, anchor="w", padx=20, pady=7)
        self.status.pack(fill=tk.X)
        self.set_mode("user")
        self.entry.focus_set()

    def clear(self):
        for widget in self.cards_frame.winfo_children():
            widget.destroy()
        for widget in (self.sidebar_title, self.profile_stats, self.profile_books,
                       self.profile_genres, self.inline_error, self.status):
            widget.config(text="")
        self.inline_error.pack_forget()
        self.results_canvas.yview_moveto(0)

    def show_error(self, message):
        self.inline_error.config(text=message)
        self.inline_error.pack(fill=tk.X, pady=(4, 0))
        self.status.config(text=message, fg=ERROR)

    def set_mode(self, mode):
        self.mode = mode
        self.clear()
        self.user_var.set("")
        self.book_choice.pack_forget()
        self.choice_query = None
        for value, control in self.mode_buttons.items():
            active = value == mode
            control.config(bg=ACCENT if active else DEEP,
                           fg=PANEL if active else "#c4d3e3",
                           highlightthickness=1,
                           highlightbackground=ACCENT if active else DEEP)
        if mode == "user":
            self.prompt.config(text=f"User number (1-{len(self.user_ids)}) or full user ID")
            if self.sample_user:
                self.sample_button.pack(side=tk.LEFT, before=self.recommend_button,
                                        padx=(10, 0))
        else:
            self.prompt.config(text="Book title or catalog ID")
            self.sample_button.pack_forget()

    def use_sample(self):
        if self.sample_user:
            self.user_var.set(self.user_to_alias.get(self.sample_user, self.sample_alias))

    def resolve_user(self, value: str):
        """Accept a short number (1..N), the full user ID, or the sample alias."""
        value = value.strip()
        if value == self.sample_alias:
            return self.sample_user
        if value in self.user_history:
            return value
        return self.alias_to_user.get(value)

    def _profile(self, display_name, history):
        liked = [(bid, rating) for bid, rating in history if rating >= MIN_RATING]
        rated = [rating for _, rating in history if rating > 0]
        self.sidebar_title.config(text=display_name)
        if rated:
            self.profile_stats.config(text=f"{len(liked)} liked books\n"
                                           f"{sum(rated) / len(rated):.2f} average rating")
        top = sorted(liked, key=lambda pair: -pair[1])[:3]
        titles = [shorten(self.catalog[bid]["title"], 42) for bid, _ in top]
        if titles:
            self.profile_books.config(text="HIGHLY RATED\n" + "\n".join(titles))
        genres = Counter(shelf for bid, _ in liked for shelf in self.catalog[bid].get("shelves", []))
        if genres:
            top_genres = [genre for genre, _ in genres.most_common(5)]
            self.profile_genres.config(text="TOP GENRES\n" + ", ".join(top_genres))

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
            user = self.resolve_user(value)
            history = self.user_history.get(user) if user else None
            if not history:
                self.show_error("Unknown user number or ID.")
                return
            display = (f"Reader {self.user_to_alias[user]}" if user in self.user_to_alias
                       else self.sample_alias if user == self.sample_user else value)
            self._profile(display, history)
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
            ResultCard(self.cards_frame, rank, self.catalog[bid], score,
                       explanations.get(bid, "")).pack(fill=tk.X, padx=(0, 8), pady=(0, 4))
        self.status.config(text=f"{len(ranked)} recommendations", fg=SUCCESS)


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
