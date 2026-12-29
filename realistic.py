"""
A preview that tries to look like the finished piece in a photo, not like a diagram of it.

The standard preview draws every thread as a flat, hard-edged stripe of pure colour. Real thread is round and slightly
shiny, so it photographs as a soft line that is paler along its lit side, and it throws a faint shadow on whatever is
under it. Thread colours are also never as pure as their names: "black" thread is a dark grey, "yellow" is paler than
(255, 255, 0). The settings in `LOOK` were set by eye against photos of finished pieces in `reference_photos/`. An automatic fit
(`experiments/calibrate_look.py`) was tried and rejected: it greys everything, because the saved thread colours and
the photos' lighting don't match and grey is the best compromise for its colour-error measure.

    python realistic.py NAME            # outputs/NAME/NAME_real.png, plus NAME_real_far.png (seen from a distance)

Works for any piece made by make.py: old ones (reads the lines back out of NAME.svg) and paint ones (lines.json).
"""

import json
import re
import sys
from pathlib import Path

import cairo
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).parent
OUTPUTS = ROOT / "outputs"

LOOK = dict(
    width=1.0,  # thread width, as a multiple of the width the piece was designed with
    opacity=0.95,  # how much one thread hides what is under it (fuzzy edges let a little through)
    sheen=0.14,  # how far the lit side of a thread is pushed towards white
    white_mix=0.0,  # how far every thread colour is pushed towards white (dye is never fully saturated)
    black=12,  # how dark "black" thread really is (0 = pure black)
    shadow=0.3,  # darkness of the shadow each thread throws on what is beneath it
    board_lift=3,  # how far the bare board sits above its nominal colour (it catches some light)
)


def lines_from_svg(path: Path):
    """[(rgb 0..1, [(x1, y1, x2, y2), ...]), ...] in drawing order, in units of the picture's width, plus w/h, bg, width."""
    text = path.read_text()
    w, h = [float(v) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', text).groups()]
    bg = [float(v) / 100 for v in re.search(r"<rect[^>]*fill=\"rgb\(([\d.]+)%, ([\d.]+)%, ([\d.]+)%\)", text).groups()]
    groups, width = [], None
    for m in re.finditer(r'<path[^>]*stroke-width="([\d.]+)"[^>]*stroke="rgb\(([\d.]+)%, ([\d.]+)%, ([\d.]+)%\)"[^>]* d="([^"]+)"', text):
        width = float(m.group(1))
        nums = np.array([float(v) for v in re.findall(r"-?[\d.]+(?:e-?\d+)?", m.group(5))]).reshape(-1, 4)
        nums[:, [1, 3]] *= h / w  # the file stores x as a fraction of the width and y as a fraction of the height
        groups.append(([float(m.group(i)) / 100 for i in (2, 3, 4)], nums))
    return groups, w / h, bg, width


def lines_from_paint(path: Path, thread: float):
    d = json.loads(path.read_text())
    x, y = d["size"]
    nodes = np.array(d["nodes"])  # (y, x) in pixels of the working grid
    groups = []
    for g in d["groups"]:
        ij = np.array(g["lines"])
        seg = np.concatenate([nodes[ij[:, 0]][:, ::-1], nodes[ij[:, 1]][:, ::-1]], 1) / x
        groups.append(([c / 255 for c in d["palette"][g["color"]]], seg))
    return groups, x / y, [c / 255 for c in d["background"]], thread


def thread_colour(rgb, look):
    """The colour a thread of this nominal colour really is."""
    c = np.array(rgb, dtype=float)
    floor = look["black"] / 255
    c = floor + c * (1 - floor)  # nothing is darker than real black thread
    return c + (1 - c) * look["white_mix"]


def render(groups, aspect, bg, width, look=LOOK, x_out=1600, supersample=3, light=(-0.6, -0.8)) -> Image.Image:
    """Draws the piece. `light` is the direction the light comes from (x, y), which sets where shadows and shine fall."""
    X = x_out * supersample
    Y = int(round(X / aspect))
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, X, Y)
    ctx = cairo.Context(surface)
    lift = look["board_lift"] / 255
    ctx.set_source_rgb(*[min(1, b + lift) for b in bg])
    ctx.paint()
    w = width * look["width"] * X
    ctx.set_line_cap(cairo.LINE_CAP_BUTT)
    lx, ly = np.array(light) / np.hypot(*light)
    for rgb, segs in groups:
        c = thread_colour(rgb, look)
        hi = c + (1 - c) * look["sheen"]
        lo = c * (1 - 0.35 * look["sheen"] / max(look["sheen"], 1e-6) * min(1, look["sheen"] * 2))
        P = segs * X
        for x1, y1, x2, y2 in P:
            # Which way is "across" this thread, towards the light?
            dx, dy = x2 - x1, y2 - y1
            n = np.hypot(dx, dy) or 1
            ax, ay = -dy / n, dx / n
            if ax * lx + ay * ly < 0:
                ax, ay = -ax, -ay
            if look["shadow"] > 0:
                ctx.set_source_rgba(0, 0, 0, look["shadow"])
                ctx.set_line_width(w)
                ctx.move_to(x1 - lx * w * 0.9, y1 - ly * w * 0.9)
                ctx.line_to(x2 - lx * w * 0.9, y2 - ly * w * 0.9)
                ctx.stroke()
            for colour, offset, frac in ((lo, 0, 1.0), (c, 0.12, 0.72), (hi, 0.22, 0.34)):
                ctx.set_source_rgba(*colour, look["opacity"])
                ctx.set_line_width(w * frac)
                ctx.move_to(x1 + ax * w * offset, y1 + ay * w * offset)
                ctx.line_to(x2 + ax * w * offset, y2 + ay * w * offset)
                ctx.stroke()
    buf = np.ndarray((Y, X, 4), dtype=np.uint8, buffer=surface.get_data())[:, :, [2, 1, 0]]
    return Image.fromarray(buf).resize((x_out, int(round(x_out / aspect))), Image.LANCZOS)


def far(img: Image.Image, blur_frac: float = 0.0025) -> Image.Image:
    """Roughly how it looks from across a room: the eye can't separate single threads, so they blend."""
    return img.filter(ImageFilter.GaussianBlur(img.width * blur_frac))


def load(name: str):
    folder = OUTPUTS / name
    recipe = json.loads((folder / "recipe.json").read_text()) if (folder / "recipe.json").exists() else {}
    if recipe.get("kind") == "paint":
        return lines_from_paint(folder / "lines.json", recipe["args"]["thread"])
    return lines_from_svg(folder / f"{name}.svg")


if __name__ == "__main__":
    name = sys.argv[1]
    img = render(*load(name))
    img.save(OUTPUTS / name / f"{name}_real.png")
    far(img).save(OUTPUTS / name / f"{name}_real_far.png")
    print("Saved", OUTPUTS / name / f"{name}_real.png")
