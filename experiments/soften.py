"""
Experiment: why are our portraits harsher than Abakumova's, and which settings soften them?

    python experiments/soften.py NAME      # one run; see NEW and OLD below

New-method runs take about 2.3 GB each, old-method runs about 7 GB: run two or three at a time at most.
"""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import torch as t

import compare_methods as cm
import make
import painter

# Few, pure colours (as her pieces seem to use), so skin and shadow have to be mixed from several threads.
PRIMARY = [(245, 242, 235), (140, 175, 215), (50, 90, 165), (185, 45, 40), (205, 160, 80), (16, 14, 12)]
PRIMARY_ORDER = [6, 3, 4, 5, 2, 1]

BASE = json.loads((ROOT / "recipes" / "pearl_paint_tight.json").read_text())
SOFT = dict(sharpen=0, boost=[1.0, 1.2], too_dark=1.0)  # no edge sharpening, and dark threads free to cross light areas
SPREAD = [[0, 0.3], [0.005, 1], [0.015, 1]]
# Her palette as far as it can be read from the photo: no skin tone or brown, so skin has to be mixed from white, red and yellow.
FIVE = [(245, 242, 235), (120, 160, 215), (190, 40, 40), (220, 180, 95), (16, 14, 12)]
FIVE_ORDER = [5, 2, 3, 4, 1]
RING = dict(SOFT, spread=SPREAD, sweeps=2, filename="pearl_ring.jpg", shape="Ellipse", focus=None)
# Her threads, read from close-up photos: white, lemon yellow, red, blue, black, on bare wood.
HER5 = [(245, 243, 238), (235, 215, 90), (200, 35, 35), (45, 75, 160), (16, 14, 12)]
WOOD = [205, 170, 130]
HER = dict(SOFT, spread=SPREAD, sweeps=1, filename="pearl_ring.jpg", shape="Ellipse", focus=None, n_nodes=400, x=280, thread=0.0006,
           palette=HER5, order=[5, 4, 3, 2, 1], background=WOOD, max_lines_per_color=[2500] * 5)
IMP = dict(w_filename="pearl_ring_w.png", w_floor=1.0, w_gain=8.0)
FULL = dict(HER, **IMP, chroma=3.0, sweeps=2, n_nodes=560, x=400, thread=0.00035, max_lines_per_color=[6000] * 5)
NEW = {  # name: changes to recipes/pearl_paint_tight.json
    "s_soft": SOFT,
    "s_soft_td": dict(SOFT, too_dark=1.5, sharpen=60),
    "s_prim": dict(SOFT, palette=PRIMARY, order=PRIMARY_ORDER, max_lines_per_color=[4000] * 6),
    "s_thin": dict(SOFT, thread=0.00025, max_lines_per_color=[6000] * 7),
    "s_prim_thin": dict(SOFT, palette=PRIMARY, order=PRIMARY_ORDER, thread=0.00025, max_lines_per_color=[7000] * 6),
    "s_prim_cyc": dict(SOFT, palette=PRIMARY, order=PRIMARY_ORDER, max_lines_per_color=[4000] * 6, cycles=16),
    # "Area of effect": compare blurred versions too, so nearby lines of one colour compete and colours mix in proportion.
    "a_spread": dict(SOFT, spread=SPREAD),
    "a_spread_prim": dict(SOFT, spread=SPREAD, palette=PRIMARY, order=PRIMARY_ORDER, max_lines_per_color=[4000] * 6),
    "a_spread_thin": dict(SOFT, spread=SPREAD, thread=0.00025, max_lines_per_color=[6000] * 7),
    "a_spread_wide": dict(SOFT, spread=[[0, 0.1], [0.01, 1], [0.03, 1]]),
    "a_spread_sw": dict(SOFT, spread=SPREAD, sweeps=2),
    "a_sw_prim": dict(SOFT, spread=SPREAD, sweeps=2, palette=PRIMARY, order=PRIMARY_ORDER, max_lines_per_color=[4000] * 6),
    "a_sw_thin": dict(SOFT, spread=SPREAD, sweeps=2, thread=0.00025, max_lines_per_color=[6000] * 7),
    "a_sw_nofocus": dict(SOFT, spread=SPREAD, sweeps=2, focus=None, sharpen=60),
    # Round 4: her framing (images/pearl_ring.jpg = the painting 5% wider, cropped to her circle), on a ring.
    "r_base": dict(RING, focus=[0.3, 0.53, 0.26, 5.0]),
    "r_imp": dict(RING, w_filename="pearl_ring_w.png", w_floor=1.0, w_gain=8.0),
    "r_five_imp": dict(RING, w_filename="pearl_ring_w.png", w_floor=1.0, w_gain=8.0, palette=FIVE, order=FIVE_ORDER, max_lines_per_color=[5000] * 5),
    "r_five_mix": dict(RING, w_filename="pearl_ring_w.png", w_floor=1.0, w_gain=8.0, palette=FIVE, order=FIVE_ORDER, max_lines_per_color=[5000] * 5,
                       chroma=3.0, spread=[[0, 0.1], [0.005, 1], [0.015, 1]]),
    # Round 5 (small and quick): her recipe. Wood-coloured board, her five threads, her framing.
    "h_wood": HER,
    "h_wood_imp": dict(HER, **IMP),
    "h_wood_imp_mix": dict(HER, **IMP, chroma=3.0),
    "h_wood_p7": dict(HER, **IMP, palette=[list(c) for c in cm.P7], order=[7, 5, 4, 6, 3, 2, 1], max_lines_per_color=[2500] * 7),
    "h_black_imp": dict(HER, **IMP, background=[16, 14, 12]),
    "h_wood_imp_sharp": dict(HER, **IMP, sharpen=80, too_dark=1.5),
    # Round 6: the round 5 winner at full size.
    "f_her": FULL,
    "f_her_blue": dict(FULL, palette=HER5[:3] + [(70, 115, 195)] + HER5[4:]),
    "f_her_six": dict(FULL, palette=HER5[:3] + [(120, 165, 220)] + HER5[3:], order=[6, 5, 3, 2, 4, 1], max_lines_per_color=[6000] * 6),
}


def score_her(name):
    """Colour difference from Abakumova's own piece (photo aligned to images/pearl_ring.jpg), blurred, inside the ring."""
    from PIL import Image
    from scipy import ndimage as nd
    from skimage import color as skc

    out = Image.open(make.OUTPUTS / name / f"{name}.png").convert("RGB").resize((400, 400), Image.LANCZOS)
    her = Image.open(make.OUTPUTS / "_logs" / "abakumova_pearl.webp").convert("RGB").resize((400, 400), Image.LANCZOS)
    a, b = [skc.rgb2lab(nd.gaussian_filter(np.asarray(im).astype(float) / 255, (4, 4, 0))) for im in (out, her)]
    yy, xx = np.mgrid[:400, :400]
    m = ((xx - 200) ** 2 + (yy - 200) ** 2) < 180**2
    b[..., 0] += a[..., 0][m].mean() - b[..., 0][m].mean()  # her photo's exposure is unknown
    return dict(dE_her=round(float(np.sqrt(((a - b) ** 2).sum(-1))[m].mean()), 1), corrL_her=round(float(np.corrcoef(a[..., 0][m], b[..., 0][m])[0, 1]), 3))


def old(palette, order, image, total, darkness, cycles, extra):
    black = [i for i, c in enumerate(palette) if max(c) < 40]
    share = np.array(cm.histogram(image, palette))
    share[black] *= 0.4  # the board is already black
    n = [max(1, int(round(v))) for v in share / share.sum() * total]
    args = dict(n_nodes=800, blur_rad=4, critical_fracs=[0.14, 0.07], width_to_gap_ratio=2 / 3, x=1200, filename=image, w_filename=None,
                palette=[list(c) for c in palette], n_lines_per_color=n, shape="Rectangle", n_random_lines=150, darkness=[darkness] * len(palette),
                group_orders=",".join(str(i) for _ in range(cycles) for i in order), **extra)  # fmt: skip
    paint = dict(x_output=1400, make_html=False, background_color=[16, 14, 12], line_width_multiplier=1.4, show_individual_colors=False)
    return dict(kind="thread", args=args, paint=paint)


OLD = {  # name: (palette, order, image, total lines, darkness, cycles, extra)
    "os_plain": (cm.P7, [5, 4, 6, 3, 2, 1, 7], "pearl_tight.jpg", 16000, 0.09, 4, {}),
    "os_prim": (PRIMARY, [3, 4, 5, 2, 1, 6], "pearl_tight.jpg", 16000, 0.09, 4, {}),
    "os_prim_light": (PRIMARY, [3, 4, 5, 2, 1, 6], "pearl_tight.jpg", 24000, 0.05, 8, {}),
    "os_prim_neg": (PRIMARY, [3, 4, 5, 2, 1, 6], "pearl_tight.jpg", 16000, 0.09, 8,
                    dict(other_colors_weighting=cm.other_colors_weighting(PRIMARY, 0.5, 0.3), neg_penalty_multiplier=1.0)),
}

if __name__ == "__main__":
    name = sys.argv[1]
    t.set_num_threads(4)
    t0 = time.time()
    if name in NEW:
        recipe = json.loads(json.dumps(BASE))
        recipe["args"].update(NEW[name])
    else:
        recipe = old(*OLD[name])
    path = ROOT / "recipes" / f"_exp_{name}.json"
    path.write_text(json.dumps(recipe))
    try:
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            make.make(f"_exp_{name}", name)
    finally:
        path.unlink()
    print(name, f"{time.time() - t0:.0f}s", out.getvalue().strip().splitlines()[-1][:120], cm.score(name) if "ring" not in recipe["args"]["filename"] else score_her(name), flush=True)
