"""
Makes pieces from the recipes in `recipes/` (this replaces running the notebooks by hand). Examples:

    python make.py list
    python make.py make stag_01                                   # -> outputs/stag_01
    python make.py make stag_01 --as stag_try1 --set args.darkness=0.15 --set "args.n_lines_per_color=[900,700,600,2000,5000]"
    python make.py sheet tries.png stag_01 stag_try1              # puts outputs side by side, to compare them

Recipes are one of three kinds: "thread" (image_color.py), "draw" (pen drawings) and "paint" (painter.py, the newer way
of choosing threads for portraits in several colours).

Anything in a recipe can be changed using --set. Each output folder also gets `recipe.json` (exactly how it was made) and
`lines.json` (every thread, so it can be animated or redrawn without generating it again).
"""

import argparse
import ast
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from PIL import Image, ImageDraw

ROOT = Path(__file__).parent
RECIPES, OUTPUTS = ROOT / "recipes", ROOT / "outputs"


def load_recipe(name: str) -> dict:
    """Finds a recipe, or the settings of something we already made."""
    for path in [RECIPES / f"{name}.json", OUTPUTS / name / "recipe.json"]:
        if path.exists():
            return json.loads(path.read_text())
    sys.exit(f"No recipe called {name!r}. Try: python make.py list")


def apply_changes(recipe: dict, changes: list[str]) -> dict:
    for change in changes:
        key, value = change.split("=", 1)
        *parents, last = key.split(".")
        target = recipe
        for parent in parents:
            if parent not in target:
                sys.exit(f"{parent!r} isn't a section of this recipe (it has {list(recipe)})")
            target = target[parent]
        try:
            target[last] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            target[last] = value  # plain text, e.g. a filename
    return recipe


def make_thread(recipe: dict, name: str) -> Path:
    from image_color import Img, ThreadArtColorParams

    args = recipe["args"] | {"name": name}
    if "palette" in args:
        args["palette"] = [tuple(c) for c in args["palette"]]
    if isinstance(args["n_nodes"], list):
        args["n_nodes"] = tuple(args["n_nodes"])
    img = Img(ThreadArtColorParams.from_dict(args))
    line_dict = img.create_canvas()

    paint = {k: tuple(v) if k.endswith("background_color") or k == "html_bg_color" else v for k, v in recipe["paint"].items() if v is not None}
    if recipe["paint"].get("background_color", 0) is None:
        paint["background_color"] = None
    img.paint_canvas(line_dict, **paint)

    lines = {
        "palette": img.args.palette,
        "group_orders": img.args.group_orders_list,
        "size": [img.x, img.y],
        "nodes": [[round(c, 2) for c in img.args.d_coords[i].tolist()] for i in range(len(img.args.d_coords))],
        "lines": [line_dict[c] for c in img.args.palette],
    }
    (img.save_dir / "lines.json").write_text(json.dumps(lines))
    return img.save_dir / f"{img.save_dir.name}.png"


def make_drawing(recipe: dict, name: str) -> Path:
    import cairosvg
    import numpy as np

    import drawing

    target = dict(recipe["target"])
    target["palette"] = [tuple(c) for c in target["palette"]]
    for key in ["image_path", "weight_image_path"]:
        if target.get(key):
            target[key] = str(ROOT / target[key])
    shape = dict(recipe["shape"])
    for key, enum_type in [("line_type", drawing.LineType), ("shape_type", drawing.ShapeType)]:
        if shape.get(key):
            shape[key] = enum_type[shape[key]]
    draw = drawing.Drawing(target=drawing.TargetImage(**target), shape=drawing.Shape(**shape), **recipe["drawing"])
    _, svg, all_coords, *_ = draw.create_img(**recipe["create"])

    save_dir = OUTPUTS / name
    (save_dir / f"{name}.svg").write_text(svg)
    png = str(save_dir / f"{name}.png")
    cairosvg.svg2png(svg.encode(), write_to=png, background_color="white")
    shapes = {c: [{k: np.asarray(v).round(2).tolist() for k, v in vars(s).items()} for s in ss] for c, ss in all_coords.items()}
    (save_dir / "lines.json").write_text(json.dumps(shapes))
    return Path(png)


def make(name: str, new_name: str, changes: list[str] = []) -> Path:
    recipe = apply_changes(load_recipe(name), changes)
    (OUTPUTS / new_name).mkdir(parents=True, exist_ok=True)
    if recipe["kind"] == "paint":
        from painter import make_paint

        path = make_paint(recipe, new_name, OUTPUTS)
    else:
        path = (make_thread if recipe["kind"] == "thread" else make_drawing)(recipe, new_name)
    (OUTPUTS / new_name / "recipe.json").write_text(json.dumps(recipe, indent=2))
    return path


def sheet(out: str, names: list[str], width: int = 700):
    """Puts images (output names, or paths to any images) side by side with labels."""
    tiles = []
    for name in names:
        path = Path(name) if Path(name).is_file() else OUTPUTS / name / f"{name}.png"
        img = Image.open(path).convert("RGB")
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
        ImageDraw.Draw(img).text((8, 6), Path(name).stem, fill="white", stroke_width=2, stroke_fill="black", font_size=20)
        tiles.append(img)
    n_cols = min(3, math.ceil(math.sqrt(len(tiles))))
    height = max(tile.height for tile in tiles)
    canvas = Image.new("RGB", (n_cols * width, math.ceil(len(tiles) / n_cols) * height), "white")
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % n_cols) * width, (i // n_cols) * height))
    canvas.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    p = sub.add_parser("make")
    p.add_argument("name")
    p.add_argument("--as", dest="new_name", help="save under a different name")
    p.add_argument("--set", dest="changes", action="append", default=[], help="section.key=value")
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("sheet")
    p.add_argument("out")
    p.add_argument("names", nargs="+")
    a = parser.parse_args()

    if a.command == "list":
        for path in sorted(RECIPES.glob("*.json")):
            recipe = json.loads(path.read_text())
            source = recipe["args"]["filename"] if recipe["kind"] in ("thread", "paint") else recipe["target"]["image_path"]
            print(f"{path.stem:<36} {recipe['kind']:<8} {source}")
    elif a.command == "make":
        new_name = a.new_name or a.name
        if (OUTPUTS / new_name / f"{new_name}.png").exists() and not a.overwrite:
            sys.exit(f"outputs/{new_name} already exists: use --as NEW_NAME, or --overwrite to replace it")
        print("Saved", make(a.name, new_name, a.changes))
    else:
        sheet(a.out, a.names)
