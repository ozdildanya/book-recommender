"""Capture the real work-level model's sample reader for the IEEE report."""

import argparse
from pathlib import Path
import time
import tkinter as tk

from PIL import ImageGrab

from src.gui import RecommenderApp, ResultCard


def main():
    default = Path(__file__).parent / "report" / "figures" / "gui_screenshot.png"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default)
    args = parser.parse_args()

    root = tk.Tk()
    try:
        app = RecommenderApp(root)
        app.user_var.set(app.sample_user)
        app.recommend()
        root.geometry(f"+{max(0, (root.winfo_screenwidth() - 1080) // 2)}+12")
        root.lift()
        root.attributes("-topmost", True)
        app.recommend_button.focus_set()
        root.update()
        if len([card for card in app.cards_frame.winfo_children() if isinstance(card, ResultCard)]) != 5:
            raise RuntimeError("The report sample did not produce five recommendation cards.")
        time.sleep(0.3)
        root.update()

        full = ImageGrab.grab()
        scale_x = full.width / root.winfo_screenwidth()
        scale_y = full.height / root.winfo_screenheight()
        x, y = root.winfo_rootx(), root.winfo_rooty()
        w, h = root.winfo_width(), root.winfo_height()
        bounds = (round(x * scale_x), round(y * scale_y),
                  round((x + w) * scale_x), round((y + h) * scale_y))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ImageGrab.grab(bbox=bounds).save(args.output)
        print(f"Saved {args.output}", flush=True)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
