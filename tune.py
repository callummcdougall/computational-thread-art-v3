"""
Tries lots of settings for a recipe, scoring how much each result looks like the original. Example:

    python tune.py stag_sq_01 --trials 40

The score blurs the result and the original by 5% of their width, then measures how alike they are (SSIM, 1 = identical).
It's a rough guide to whether the subject is recognizable, not to whether it looks good, so always look at the images too.
"""

import argparse
import json

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from skimage.metrics import structural_similarity

from make import OUTPUTS, ROOT, load_recipe, make


def score(result_path, original_path, circle: bool, size: int = 400, blur: float = 0.05) -> float:
    original = Image.open(original_path).convert("RGB")
    size_xy = (size, round(size * original.height / original.width))
    images = []
    for img in [original, Image.open(result_path).convert("RGB")]:
        img = img.resize(size_xy, Image.LANCZOS)
        if circle:  # ignore the corners
            mask = Image.new("L", size_xy, 0)
            yy, xx = np.ogrid[-1 : 1 : size_xy[1] * 1j, -1 : 1 : size_xy[0] * 1j]
            mask = Image.fromarray(((xx**2 + yy**2 <= 0.97**2) * 255).astype(np.uint8))
            img = Image.composite(img, Image.new("RGB", size_xy), mask)
        # A 5% wide blur window, i.e. 2.5% either side
        images.append(np.asarray(img.filter(ImageFilter.GaussianBlur(blur * size / 2))))
    return structural_similarity(*images, channel_axis=-1, data_range=255)


def score_recipe(result_path, recipe: dict) -> float:
    a = recipe["args"]
    original = ROOT / "images" / a["filename"]
    return score(result_path, original, a["shape"].lower() in ["circle", "ellipse", "round"])


def adjusted_image(recipe: dict, contrast: float, brightness: float, saturation: float, name: str) -> str:
    """Saves a tweaked copy of a recipe's image, returning its path relative to the images folder."""
    img = Image.open(ROOT / "images" / recipe["args"]["filename"]).convert("RGB")
    for enhancer, amount in [(ImageEnhance.Contrast, contrast), (ImageEnhance.Brightness, brightness), (ImageEnhance.Color, saturation)]:
        img = enhancer(img).enhance(amount)
    path = OUTPUTS / name / "adjusted.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return f"../{path.relative_to(ROOT)}"


def tune(name: str, n_trials: int) -> dict:
    import optuna

    recipe = load_recipe(name)
    assert recipe["kind"] == "thread", "Can only tune thread recipes"
    base_darkness = recipe["args"]["darkness"]

    def objective(trial) -> float:
        new_name = f"tune_{name}/{trial.number:03}"
        filename = adjusted_image(
            recipe,
            contrast=trial.suggest_float("contrast", 0.7, 1.6),
            brightness=trial.suggest_float("brightness", 0.7, 1.4),
            saturation=trial.suggest_float("saturation", 0.6, 1.8),
            name=new_name,
        )
        dark = trial.suggest_float("darkness", 0.6, 1.6)
        darkness = [round(d * dark, 4) for d in base_darkness] if isinstance(base_darkness, list) else base_darkness * dark
        method = trial.suggest_categorical("color_method", ["dither", "mix", "layers"])
        path = make(
            name,
            new_name,
            [f"args.filename={filename}", f"args.darkness={darkness}", f"args.color_method={method}", "paint.make_html=False"],
        )
        return score(path, ROOT / "images" / recipe["args"]["filename"], recipe["args"]["shape"] != "Rectangle")

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    # Always try the recipe unchanged first, so we know if tuning helped
    study.enqueue_trial(dict(contrast=1.0, brightness=1.0, saturation=1.0, darkness=1.0, color_method="dither"))
    study.optimize(objective, n_trials=n_trials)
    trials = sorted((tr for tr in study.trials if tr.value is not None), key=lambda tr: -tr.value)
    summary = [{"trial": tr.number, "score": round(tr.value, 4), **tr.params} for tr in trials]
    (OUTPUTS / f"tune_{name}" / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--trials", type=int, default=40)
    a = parser.parse_args()
    summary = tune(a.name, a.trials)
    for row in summary[:5] + [r for r in summary if r["trial"] == 0]:
        print(row)
