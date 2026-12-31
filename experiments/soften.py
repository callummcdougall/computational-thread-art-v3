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
J = dict(HER, **IMP, jiggle=0.3)
FINE = [[0, 1.0], [0.005, 1], [0.015, 1]]
B31 = dict(J, spread=FINE, n_nodes=560, thread=0.00045, max_lines_per_color=[4000] * 5)
F2 = dict(FULL, jiggle=0.3, spread=FINE, chroma=6.0, brighten=1.2, palette=HER5[:3] + [(70, 115, 195)] + HER5[4:])
MONA = dict(B31, filename="mona_ring.jpg", w_filename="mona_ring_w.png")
M24 = dict(MONA, cycles=24)
G24 = dict(M24, filename="mona_ring_graded.jpg")
TD = dict(G24, top_down=True, sweeps=0)
BLK = dict(max_lines_per_color=[4000, 4000, 4000, 4000, 12000])
TDB = dict(TD, **BLK)
R67 = dict(TDB, cycles=6)
PEARL = dict(filename="pearl_ring.jpg", w_filename="pearl_ring_w.png")
CAP6 = dict(max_lines_per_color=[6000, 6000, 6000, 6000, 12000])
WA = dict(R67, length_power=1.0, length_weighted=True)
CAP20 = dict(max_lines_per_color=[3000, 3500, 3000, 3000, 7500])
VIG = dict(w_filename="mona_ring_w_vig.png", w_gain=30.0)
BIG = dict(x=400, thread=0.00035)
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
    # Round 7 (small): hook jiggle, and more weight on fine detail so small light things (teeth, eye whites) survive.
    "j_base": J,
    "j_fine": dict(J, spread=FINE),
    "j_fine_sharp": dict(J, spread=FINE, sharpen=80),
    "j_fine_black": dict(J, spread=FINE, background=[16, 14, 12]),
    "j_fine_hooks": dict(J, spread=FINE, n_nodes=560, thread=0.00045, max_lines_per_color=[4000] * 5),
    "j_fine_imp": dict(J, spread=FINE, w_gain=20.0),
    # Round 8 (small, on 31): weaving the colours together more finely; lighter source; darker board; lighter blue.
    "w_c24": dict(B31, cycles=24),
    "w_c100": dict(B31, cycles=100),
    "w_light": dict(B31, brighten=1.25),
    "w_darkwood": dict(B31, background=[150, 110, 75]),
    "w_c24_light": dict(B31, cycles=24, brighten=1.25),
    "w_blue": dict(B31, palette=HER5[:3] + [(70, 115, 195)] + HER5[4:]),
    # Round 9, full size: lighter source and lighter blue (the round 8 winners), then woven finer, then thicker thread.
    "f2_light": F2,
    "f2_light_c24": dict(F2, cycles=24),
    "f2_light_thick": dict(F2, thread=0.0006, max_lines_per_color=[3500] * 5),
    # Round 10 (small): Mona Lisa in her framing (images/mona_ring.jpg), where her photo is of her best version.
    "m_base": MONA,
    "m_c24": dict(MONA, cycles=24),
    "m_c24_blacklast": dict(MONA, cycles=24, order=[1, 2, 3, 4, 5]),
    "m_c100": dict(MONA, cycles=100),
    "m_c24_green": dict(MONA, cycles=24, palette=HER5[:3] + [(95, 125, 100)] + HER5[4:]),
    "m_c24_thick": dict(MONA, cycles=24, thread=0.0007, max_lines_per_color=[2500] * 5),
    # Round 11 (small): the Mona Lisa is a dark painting and her piece is far lighter, so lift the source's mid-tones
    # (gamma, which does not clip highlights the way plain brightening did in 35) and mute its orange.
    "m_g6": dict(M24, gamma=0.6),
    "m_g6_s6": dict(M24, gamma=0.6, boost=[1.0, 0.6]),
    "m_g45_s6": dict(M24, gamma=0.45, boost=[1.0, 0.6]),
    "m_g6_s6_blacklast": dict(M24, gamma=0.6, boost=[1.0, 0.6], order=[1, 2, 3, 4, 5]),
    "m_g6_s6_thick": dict(M24, gamma=0.6, boost=[1.0, 0.6], thread=0.0007, max_lines_per_color=[2500] * 5),
    "m_g6_s6_c6": dict(M24, gamma=0.6, boost=[1.0, 0.6], cycles=6),
    # Round 12 (small): source colour-edited towards her piece (experiments/grade_source.py -> images/mona_ring_graded.jpg).
    "g_c24": G24,
    "g_c6": dict(G24, cycles=6),
    "g70_c24": dict(G24, filename="mona_ring_graded70.jpg"),
    "g_c24_blacklast": dict(G24, order=[1, 2, 3, 4, 5]),
    "g_c24_green": dict(G24, palette=HER5[:4] + [(95, 125, 100)] + HER5[4:], order=[6, 5, 4, 3, 2, 1], max_lines_per_color=[4000] * 6),
    "g_c24_sharp": dict(G24, sharpen=60),
    # Round 13 (small): top-down (best lines on top, weak ones buried) and a cut-off for lines that barely help.
    "td_c24": TD,
    "td_c6": dict(TD, cycles=6),
    "td_c24_min": dict(TD, min_gain=0.05),
    "td_c24_x400": dict(TD, x=400),
    "td_c24_sharp": dict(TD, spread=[[0, 3.0], [0.005, 1], [0.015, 1]]),
    "fwd_c24_min": dict(G24, min_gain=0.1),
    # Round 14 (small): as round 13 with enough black allowed (it was running out, and blue + red stood in for it).
    "td_blk": dict(TD, **BLK),
    "td_blk_c6": dict(TD, **BLK, cycles=6),
    "td_blk_min02": dict(TD, **BLK, min_gain=0.02),
    "fwd_blk_min05": dict(G24, **BLK, min_gain=0.05),
    "fwd_blk_min03": dict(G24, **BLK, min_gain=0.03),
    "td_blk_g70": dict(TD, **BLK, filename="mona_ring_graded70.jpg"),
    # Round 15 (small): score lines by average benefit per pixel (as the old method does), not total benefit.
    "td_len1": dict(TDB, length_power=1.0),
    "td_len05": dict(TDB, length_power=0.5),
    "td_len1_lemon": dict(TDB, length_power=1.0, palette=[HER5[0], (240, 200, 30)] + HER5[2:]),
    "td_len1_darkwood": dict(TDB, length_power=1.0, background=[170, 130, 90]),
    "fwd_len1_min03": dict(G24, **BLK, length_power=1.0, min_gain=0.03),
    "td_len1_c6": dict(TDB, length_power=1.0, cycles=6),
    # Round 16 (small): the (67) recipe on four further edits of the Mona Lisa source (lighter / different colour balance).
    "e1_light": dict(R67, filename="mona_e1_light.jpg"),
    "e2_liftdark": dict(R67, filename="mona_e2_liftdark.jpg"),
    "e3_pale": dict(R67, filename="mona_e3_pale.jpg"),
    "e4_cool": dict(R67, filename="mona_e4_cool.jpg"),
    "e3_pale_darkwood": dict(R67, filename="mona_e3_pale.jpg", background=[170, 130, 90]),
    # Round 17 (small): the (67) recipe on Girl with a Pearl Earring, her framing.
    "p_td": dict(R67, **PEARL),
    "p_td_len1": dict(R67, **PEARL, length_power=1.0),
    "p_td_c12": dict(R67, **PEARL, cycles=12),
    "p_td_blue": dict(R67, **PEARL, palette=HER5[:3] + [(70, 115, 195)] + HER5[4:]),
    # Round 18 (small): much bolder edits (hair mid-grey / red-brown), white allowed more lines, and black limited.
    "e5_bold": dict(R67, **CAP6, filename="mona_e5_bold.jpg"),
    "e6_warmhair": dict(R67, **CAP6, filename="mona_e6_warmhair.jpg"),
    "e6_warmhair_blk5": dict(R67, filename="mona_e6_warmhair.jpg", max_lines_per_color=[6000, 6000, 6000, 6000, 5000]),
    # Round 19 (small): line score = importance-weighted average along the line (the older method's rule).
    "wavg": dict(R67, length_power=1.0, length_weighted=True),
    "wavg_strong": dict(R67, length_power=1.0, length_weighted=True, w_gain=20.0),
    "p_wavg": dict(R67, **PEARL, length_power=1.0, length_weighted=True),
    # Round 20 (small): the eye band, and lightening everything except the eyes and mouth.
    "wa_dark2": dict(WA, too_dark=2.0),
    "wa_dark4": dict(WA, too_dark=4.0),
    "wa_tight": dict(WA, spread=[[0, 2.0], [0.005, 1]]),
    "wa_e7": dict(WA, **CAP6, filename="mona_e7_keepfeatures.jpg"),
    "wa_e8": dict(WA, **CAP6, filename="mona_e8_half.jpg"),
    "p_wa_dark2": dict(WA, **PEARL, too_dark=2.0),
    # Round 21 (small): darker boards (75 direction) in 6 rounds, a strong face vignette, and under 20,000 lines.
    "dw": dict(WA, **CAP20, background=[170, 130, 90]),
    "dw_vig": dict(WA, **CAP20, **VIG, background=[170, 130, 90]),
    "mw_vig": dict(WA, **CAP20, **VIG, background=[188, 150, 110]),
    "dw_vig_light": dict(WA, **CAP20, **VIG, background=[170, 130, 90], filename="mona_e1_light.jpg"),
    "w_vig": dict(WA, **CAP20, **VIG),
    "p_vig": dict(dict(WA, **PEARL, **CAP20), w_filename="pearl_ring_w_vig.png", w_gain=30.0),
    # Round 22 (full size: x=400, thread 0.00035): the (103) recipe, and the Pearl Earring under 20,000 lines.
    "F_mona": dict(WA, **CAP20, **VIG, **BIG, background=[170, 130, 90], filename="mona_e1_light.jpg"),
    "F_pearl": dict(WA, **PEARL, **CAP20, **BIG),
    "e1_light_blk5": dict(R67, filename="mona_e1_light.jpg", max_lines_per_color=[6000, 6000, 6000, 6000, 5000]),
}
HER_PHOTO = {"pearl_ring.jpg": "abakumova_pearl.webp", "mona_ring.jpg": "her/mona_ring_photo.png", "mona_ring_graded.jpg": "her/mona_ring_photo.png", "mona_ring_graded70.jpg": "her/mona_ring_photo.png", "mona_e1_light.jpg": "her/mona_ring_photo.png", "mona_e2_liftdark.jpg": "her/mona_ring_photo.png", "mona_e3_pale.jpg": "her/mona_ring_photo.png", "mona_e4_cool.jpg": "her/mona_ring_photo.png", "mona_e5_bold.jpg": "her/mona_ring_photo.png", "mona_e6_warmhair.jpg": "her/mona_ring_photo.png", "mona_e7_keepfeatures.jpg": "her/mona_ring_photo.png", "mona_e8_half.jpg": "her/mona_ring_photo.png"}
# Every attempt has a number, in the order tried, so it can be referred to by number.
ORDER = ["sw280_3", "s_soft", "s_soft_td", "s_thin", "s_prim", "s_prim_cyc", "s_prim_thin", "_quick_spread", "a_spread", "a_spread_prim",
         "a_spread_thin", "a_spread_wide", "a_spread_sw", "os_plain", "os_prim", "a_sw_prim", "a_sw_nofocus", "h_wood", "h_wood_imp",
         "h_wood_imp_mix", "h_wood_imp_sharp", "h_black_imp", "h_wood_p7", "f_her", "f_her_blue", "f_her_six", "j_base", "j_fine",
         "j_fine_sharp", "j_fine_black", "j_fine_hooks", "j_fine_imp", "w_c24", "w_c100", "w_light", "w_darkwood", "w_c24_light", "w_blue", "f2_light", "f2_light_c24", "f2_light_thick", "m_base", "m_c24", "m_c24_blacklast", "m_c100", "m_c24_green", "m_c24_thick", "m_g6", "m_g6_s6", "m_g45_s6", "m_g6_s6_blacklast", "m_g6_s6_thick", "m_g6_s6_c6", "g_c24", "g_c6", "g70_c24", "g_c24_blacklast", "g_c24_green", "g_c24_sharp", "td_c24", "td_c6", "td_c24_min", "td_c24_x400", "td_c24_sharp", "fwd_c24_min", "td_blk", "td_blk_c6", "td_blk_min02", "fwd_blk_min05", "fwd_blk_min03", "td_blk_g70", "td_len1", "td_len05", "td_len1_lemon", "td_len1_darkwood", "fwd_len1_min03", "td_len1_c6", "e1_light", "e2_liftdark", "e3_pale", "e4_cool", "e3_pale_darkwood", "p_td", "p_td_len1", "p_td_c12", "p_td_blue", "e5_bold", "e6_warmhair", "e6_warmhair_blk5", "e1_light_blk5", "wavg", "wavg_strong", "p_wavg", "wa_dark2", "wa_dark4", "wa_tight", "wa_e7", "wa_e8", "p_wa_dark2", "dw", "dw_vig", "mw_vig", "dw_vig_light", "w_vig", "p_vig", "F_mona", "F_pearl"]  # fmt: skip
NUM = {name: i + 1 for i, name in enumerate(ORDER)}


def sheet(names, path, extra=(), cols=4, h=640):
    """One picture of several attempts side by side, each labelled with its number and name."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=22)
    ims = [(f"({NUM[n]}) {n}", make.OUTPUTS / n / f"{n}.png") for n in names] + list(extra)
    ims = [(label, Image.open(f).convert("RGB")) for label, f in ims]
    ims = [(label, im.resize((int(im.width * h / im.height), h), Image.LANCZOS)) for label, im in ims]
    w = max(im.width for _, im in ims) + 8
    out = Image.new("RGB", (w * cols, (h + 34) * -(-len(ims) // cols)), (30, 30, 30))
    for k, (label, im) in enumerate(ims):
        out.paste(im, ((k % cols) * w, (k // cols) * (h + 34) + 32))
        ImageDraw.Draw(out).text(((k % cols) * w + 4, (k // cols) * (h + 34) + 3), label, fill=(255, 255, 255), font=font)
    out.save(path, quality=86)


def score_her(name, photo="abakumova_pearl.webp"):
    """Colour difference from Abakumova's own piece (photo aligned to images/pearl_ring.jpg), blurred, inside the ring."""
    from PIL import Image
    from scipy import ndimage as nd
    from skimage import color as skc

    out = Image.open(make.OUTPUTS / name / f"{name}.png").convert("RGB").resize((400, 400), Image.LANCZOS)
    her = Image.open(make.OUTPUTS / "_logs" / photo).convert("RGB").resize((400, 400), Image.LANCZOS)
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
    t.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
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
    print(f"({NUM[name]})", name, f"{time.time() - t0:.0f}s", out.getvalue().strip().splitlines()[-1][:120], cm.score(name) if recipe["args"]["filename"] not in HER_PHOTO else score_her(name, HER_PHOTO[recipe["args"]["filename"]]), flush=True)
