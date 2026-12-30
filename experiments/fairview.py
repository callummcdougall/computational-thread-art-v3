"""
A fairer way to look at a result beside photos of Abakumova's pieces: thread drawn at her width with the realistic
renderer, shrunk to the size of her web photos (so single threads blend as they do in a photograph), plus a close-up
of the top of the ring like her close-up photos.

    python experiments/fairview.py NAME [thread width as a fraction of the ring, default 0.00025]
"""
import sys
from pathlib import Path

from PIL import ImageFilter

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import realistic

if __name__ == "__main__":
    name = sys.argv[1]
    width = float(sys.argv[2]) if len(sys.argv) > 2 else 0.00025
    groups, aspect, bg, _ = realistic.load(name)
    big = realistic.render(groups, aspect, bg, width, x_out=4800, supersample=2)
    folder = realistic.OUTPUTS / name
    # Her web photos show the ring about 700 pixels across, slightly soft.
    big.resize((720, int(720 / aspect))).filter(ImageFilter.GaussianBlur(0.6)).save(folder / f"{name}_photo.png")
    w, h = big.size
    big.crop((int(0.18 * w), int(0.02 * h), int(0.82 * w), int(0.02 * h + 0.64 * w * 545 / 818))).resize((1636, 1090)).save(folder / f"{name}_zoom.png")
    print("Saved", folder / f"{name}_photo.png", "and _zoom.png")
