"""
Experiment: the older method (image_color.py), tuned as fairly as possible, against painter.py on the same portrait.

    python experiments/compare_methods.py NAME      # one run; see JOBS below. Results print as one line.

Each run at 400 hooks holds several GB in memory: run one or two at a time, not all at once.
"""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch as t
from PIL import Image

import make
import painter

P7 = [(250, 244, 230), (215, 165, 135), (205, 150, 45), (60, 105, 185), (95, 65, 40), (170, 60, 50), (16, 14, 12)]
IMAGE, WEIGHT, SOURCE = "pearl_tight_prep.jpg", "pearl_tight_w.png", "pearl_tight.jpg"


def histogram(image: str, palette) -> list[float]:
    """Share of each palette colour after dithering."""
    from image_color import Img, ThreadArtColorParams

    a = dict(name="_hist", x=400, n_nodes=40, filename=image, w_filename=None, palette=[tuple(c) for c in palette],
             n_lines_per_color=[1] * len(palette), n_random_lines=10, darkness=0.1, blur_rad=2, group_orders="1", shape="Rectangle")  # fmt: skip
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        img = Img(ThreadArtColorParams.from_dict(a))
    return [float(img.color_histogram[tuple(c)]) for c in palette]


def other_colors_weighting(palette, pos: float, neg: float) -> list[list[float]]:
    """
    Row i = how much colour i's target counts each colour's dithered layer. Similar colours get up to +pos (fine to
    cross), very different ones down to -neg (bad to cross), by distance in Oklab.
    """
    lab = painter.oklab(painter.srgb_to_linear(t.tensor(palette, dtype=t.float32) / 255))
    d = t.cdist(lab, lab)
    M = pos * t.exp(-((d / 0.15) ** 2)) - neg * ((d - 0.3) / 0.3).clamp(0, 1)
    M.fill_diagonal_(1.0)
    return [[round(float(v), 3) for v in row] for row in M]


def old_recipe(total: int, darkness: float, extra: dict, w: str | None, n_nodes=800, x=1200) -> dict:
    share = np.array(histogram(IMAGE, P7)) * np.array([1] * 6 + [0.4])  # board is already black
    n = [max(1, int(round(v))) for v in share / share.sum() * total]
    order = [5, 4, 6, 3, 2, 1, 7]
    args = dict(n_nodes=n_nodes, blur_rad=4, critical_fracs=[0.14, 0.07], width_to_gap_ratio=2 / 3, x=x, filename=IMAGE, w_filename=w,
                palette=[list(c) for c in P7], n_lines_per_color=n, shape="Rectangle", n_random_lines=150, darkness=[darkness] * 7,
                group_orders=",".join(str(i) for _ in range(4) for i in order), **extra)  # fmt: skip
    paint = dict(x_output=1400, make_html=False, background_color=[16, 14, 12], line_width_multiplier=1.4, show_individual_colors=False)
    return dict(kind="thread", args=args, paint=paint)


def score(name: str) -> dict:
    """Mean colour difference (CIE Lab delta-E) from the unsharpened source, both blurred as if seen from a distance."""
    from scipy import ndimage as nd
    from skimage import color as skc

    out = Image.open(make.OUTPUTS / name / f"{name}.png").convert("RGB")
    target = Image.open(ROOT / "images" / SOURCE).convert("RGB").resize(out.size, Image.LANCZOS)
    s = 0.006 * out.size[0]
    a, b = [skc.rgb2lab(nd.gaussian_filter(np.asarray(im).astype(float) / 255, (s, s, 0))) for im in (out, target)]
    return dict(dE=round(float(np.sqrt(((a - b) ** 2).sum(-1)).mean()), 1), corrL=round(float(np.corrcoef(a[..., 0].ravel(), b[..., 0].ravel())[0, 1]), 3))


SN = other_colors_weighting(P7, 0.5, 0.3)
JOBS = {  # name: (total lines, darkness, extra args, importance map)
    "o2_base": (16000, 0.09, {}, None),
    "o2_w": (16000, 0.09, {}, WEIGHT),
    "o2_soft": (16000, 0.09, dict(other_colors_weighting=other_colors_weighting(P7, 0.5, 0)), WEIGHT),
    "o2_softneg": (16000, 0.09, dict(other_colors_weighting=SN), WEIGHT),
    "o2_strong": (16000, 0.09, dict(other_colors_weighting=other_colors_weighting(P7, 0.8, 0.6)), WEIGHT),
    "o2_softneg_np": (16000, 0.09, dict(other_colors_weighting=SN, neg_penalty_multiplier=1.0), WEIGHT),
    "o2_softneg_24k": (24000, 0.06, dict(other_colors_weighting=SN), WEIGHT),
    "o2_mix": (16000, 0.09, dict(color_method="mix"), WEIGHT),
    "o2_layers": (16000, 0.09, dict(color_method="layers"), WEIGHT),
}

if __name__ == "__main__":
    name = sys.argv[1]
    t.set_num_threads(4)
    recipe = old_recipe(*JOBS[name])
    path = ROOT / "recipes" / f"_exp_{name}.json"
    path.write_text(json.dumps(recipe))
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            make.make(f"_exp_{name}", name)
    finally:
        path.unlink()
    print(name, f"{time.time() - t0:.0f}s", recipe["args"]["n_lines_per_color"], score(name), flush=True)
