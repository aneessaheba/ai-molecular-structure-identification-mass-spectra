"""Soft diagonal gradient backgrounds for the deck (PowerPoint has no gradient fill in pptxgenjs).

Run: python docs/presentation/make_backgrounds.py   (needs Pillow)
"""
from pathlib import Path

from PIL import Image

OUT = Path(__file__).parent / "assets"
OUT.mkdir(exist_ok=True)


def gradient(name, top_left, bottom_right, size=(1600, 900)):
    w, h = size
    a = tuple(int(top_left[i:i + 2], 16) for i in (0, 2, 4))
    b = tuple(int(bottom_right[i:i + 2], 16) for i in (0, 2, 4))
    img = Image.new("RGB", size)
    px = img.load()
    for y in range(h):
        for x in range(w):
            t = (x / (w - 1)) * 0.62 + (y / (h - 1)) * 0.38
            px[x, y] = tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))
    img.save(OUT / name, optimize=True)


gradient("bg_title.png", "E6F6EF", "A9DEC9")       # sea-green wash, stronger
gradient("bg_content.png", "F6FCF9", "D9F1E7")     # nearly white to pale sea green
print("wrote", sorted(p.name for p in OUT.glob("bg_*.png")))
