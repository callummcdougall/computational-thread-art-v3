"""
Fits realistic.LOOK to photos of finished pieces: tries many settings, renders each piece, and keeps the settings whose
renders are closest in colour to the photos (both blurred, compared in CIE Lab).

    python experiments/calibrate_look.py 80        # number of settings to try; prints the best as it goes

Pairs = pieces whose saved lines (outputs/NAME/NAME.svg) are the design that was photographed. The crop boxes are the
board area inside the hooks, set by eye.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage import color as skc
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import realistic

PAIRS = {  # name: (photo, board box in the photo)
    "duck_01": ("rubber_duck__duck.jpg", (225, 190, 2304, 1806)),
    "stag_01": ("patronus__patronus.jpg", (98, 62, 2391, 1361)),
    "tiger_01": ("tiger__tiger.jpg", (190, 208, 2317, 2792)),
}
X = 520

def lab(im):
    a = np.asarray(im.convert("RGB")).astype(float) / 255
    return skc.rgb2lab(nd.gaussian_filter(a, (X * 0.012, X * 0.012, 0)))

def load():
    out = {}
    for name, (photo, box) in PAIRS.items():
        groups, aspect, bg, width = realistic.load(name)
        size = (X, int(round(X / aspect)))
        out[name] = (groups, aspect, bg, width, lab(Image.open(ROOT / "reference_photos" / photo).crop(box).resize(size, Image.LANCZOS)))
    return out

def score(look, data, each=False):
    errs = {}
    for name, (groups, aspect, bg, width, target) in data.items():
        r = lab(realistic.render(groups, aspect, bg, width, look, x_out=X, supersample=2))
        m = slice(int(.05 * r.shape[0]), int(.95 * r.shape[0])), slice(int(.05 * r.shape[1]), int(.95 * r.shape[1]))
        r, tg = r[m].reshape(-1, 3), target[m].reshape(-1, 3).copy()
        # Photos differ in exposure and lighting (the duck was in bright sun), so first shift and scale the photo's
        # lightness to best match the render. What is left is the difference the renderer is responsible for.
        A = np.stack([tg[:, 0], np.ones(len(tg))], 1)
        gain, offset = np.linalg.lstsq(A, r[:, 0], rcond=None)[0]
        tg[:, 0] = tg[:, 0] * np.clip(gain, 0.6, 1.6) + offset
        errs[name] = float(np.sqrt(((r - tg) ** 2).sum(-1)).mean())
    return errs if each else float(np.mean(list(errs.values())))

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = np.random.default_rng(0)
    data = load()
    flat = dict(width=1.0, opacity=1.0, sheen=0.0, white_mix=0.0, black=0, shadow=0.0, board_lift=0)
    print("flat preview", score(flat, data, True), flush=True)
    best = dict(realistic.LOOK, black=14, board_lift=4); best_s = score(best, data)
    print("start", round(best_s, 2), flush=True)
    # How dark black thread and the board are can't be told apart from exposure, so those two stay fixed.
    ranges = dict(width=(0.6, 2.6), opacity=(0.5, 1.0), sheen=(0, 0.5), white_mix=(0, 0.3), black=(14, 14), shadow=(0, 0.6), board_lift=(4, 4))
    for i in range(n):
        # First half: anywhere in the ranges. Second half: small changes to the best so far.
        if i < n // 2:
            look = {k: float(rng.uniform(*v)) for k, v in ranges.items()}
        else:
            look = {k: float(np.clip(best[k] + rng.normal(0, 0.12) * (v[1] - v[0]), *v)) for k, v in ranges.items()}
        s = score(look, data)
        if s < best_s:
            best, best_s = look, s
            print(i, round(s, 2), json.dumps({k: round(v, 3) for k, v in look.items()}), flush=True)
    print("BEST", round(best_s, 2), json.dumps({k: round(v, 3) for k, v in best.items()}), score(best, data, True), flush=True)
