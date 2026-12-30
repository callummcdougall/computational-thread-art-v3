"""
Edits a source so its colours and tones are like one of Abakumova's finished pieces, without copying her threads.

Her photo is first lined up with the source (same framing). Both are blurred heavily, and a smooth colour mapping
(a quadratic in Lab) is fitted from source colour to her colour inside the ring. That one mapping is then applied to
the sharp source. Because the mapping depends only on colour, it can also be applied to a different picture.

    python experiments/grade_source.py mona_ring.jpg her/mona_ring_photo.png mona_ring_graded.jpg [strength 0..1]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage import color as skc

ROOT = Path(__file__).parent.parent


def features(lab):
    L, a, b = lab[..., 0] / 100, lab[..., 1] / 100, lab[..., 2] / 100
    return np.stack([np.ones_like(L), L, a, b, L * L, a * a, b * b, L * a, L * b, a * b], -1)


def fit(source: Image.Image, her: Image.Image, n=300):
    s, h = [skc.rgb2lab(nd.gaussian_filter(np.asarray(im.convert("RGB").resize((n, n))).astype(float) / 255, (5, 5, 0))) for im in (source, her)]
    yy, xx = np.mgrid[:n, :n]
    m = ((xx - n / 2) ** 2 + (yy - n / 2) ** 2) < (0.44 * n) ** 2
    return np.linalg.lstsq(features(s[m]), h[m], rcond=None)[0]


def apply(source: Image.Image, coef, strength=1.0) -> Image.Image:
    lab = skc.rgb2lab(np.asarray(source.convert("RGB")).astype(float) / 255)
    out = lab + strength * (features(lab) @ coef - lab)
    return Image.fromarray(np.uint8(np.clip(skc.lab2rgb(out), 0, 1) * 255))


if __name__ == "__main__":
    src, her, dst = sys.argv[1:4]
    strength = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    source = Image.open(ROOT / "images" / src)
    coef = fit(source, Image.open(ROOT / "outputs" / "_logs" / her))
    np.save(ROOT / "images" / (Path(dst).stem + "_grade.npy"), coef)
    apply(source, coef, strength).save(ROOT / "images" / dst, quality=95)
    print("Saved", dst)
