"""Capture the running GUI window for the IEEE report figure."""

import time
import tkinter as tk

from PIL import ImageGrab

from src.gui import RecommenderApp

OUT = r"report\figures\gui_screenshot.png"
USER = "004f6d189c4546a39db2162986c0d9e1"

root = tk.Tk()
app = RecommenderApp(root)
app.user_var.set(USER)
app.recommend()
root.update_idletasks()
root.deiconify()
root.lift()
root.attributes("-topmost", True)
root.update()
time.sleep(0.8)

# Tk reports logical pixels; ImageGrab works in physical pixels on scaled displays.
physical = ImageGrab.grab()
scale = physical.width / root.winfo_screenwidth()
x, y = root.winfo_rootx(), root.winfo_rooty()
w, h = root.winfo_width(), root.winfo_height()
bbox = (int(x * scale), int(y * scale),
        int((x + w) * scale), int((y + h) * scale))
image = ImageGrab.grab(bbox=bbox)
image.save(OUT)
print(f"Saved {OUT} ({image.width}x{image.height}), scale={scale:.3f}")
root.destroy()
