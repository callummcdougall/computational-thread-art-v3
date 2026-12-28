import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import drawing
import gcode
from color_layers import split_colors, visible_weights
from coordinates import pair_to_index
from image_color import Img, ThreadArtColorParams

ARGS = dict(
    x=200, n_nodes=80, filename="stag_sq.jpg", w_filename=None, palette=[(255, 255, 255), (0, 120, 240), (0, 0, 0)],
    n_lines_per_color=[31, 17, 50], n_random_lines=20, darkness=0.15, blur_rad=2, group_orders="1,2,3,1,2,3,3", shape="Circle",
)  # fmt: skip


def make_img(**kwargs):
    return Img(ThreadArtColorParams.from_dict(ARGS | {"name": "test"} | kwargs))


@pytest.mark.parametrize("shape", ["Circle", "Rectangle"])
@pytest.mark.parametrize("color_method", ["dither", "mix", "layers"])
def test_makes_right_number_of_lines_and_is_repeatable(shape, color_method):
    img = make_img(shape=shape, color_method=color_method, critical_frac_penalty_power_decay=0.3)
    lines = img.create_canvas()
    assert [len(lines[c]) for c in img.args.palette] == [31, 17, 50]
    assert lines == img.create_canvas()


def test_thread_pixels_run_between_their_hooks():
    for ratio in [1.0, 4 / 6]:
        args = make_img(width_to_gap_ratio=ratio).args
        for i in [0, 1, 7, 50]:
            for j in args.d_joined[i]:
                pixels = args.t_pixels[pair_to_index(i, j, 80)]
                pixels = pixels[:, pixels.sum(0) > 0].float()
                for end in (pixels[:, 0], pixels[:, -1]):
                    assert min((end - args.d_coords[n]).norm() for n in (i, j)) < 3.5


def test_groups_use_every_line_once():
    args = make_img().args
    for color_idx, n in enumerate([31, 17, 50]):
        used = [i for g, c in enumerate(args.group_orders_list) if c == color_idx for i in range(n)[args.get_group_slice(g, n)]]
        assert used == list(range(n))


def test_threads_leave_from_the_other_side_of_the_hook():
    for lines in make_img().create_canvas().values():
        for (_, j), (i, _) in zip(lines, lines[1:]):
            assert i == j + 1 - 2 * (j % 2)


def test_extra_lines_go_to_darkest_color(capsys):
    img = make_img()
    img.color_histogram = {c: 0.333 for c in img.args.palette}
    img.decompose_image(100)
    assert "34" in next(line for line in capsys.readouterr().out.splitlines() if "(  0,  0,  0)" in line)


@pytest.mark.parametrize("method", ["mix", "layers"])
def test_split_colors_recovers_a_known_blend(method):
    palette = [(0, 0, 0), (255, 0, 0), (0, 0, 255)]
    weights = t.zeros(3, 40, 40)
    weights[0], weights[1], weights[2] = 0.5, 0.3, 0.2
    image = t.einsum("nyx,nc->yxc", weights, t.tensor(palette).float())
    result = split_colors(image, palette, method, smooth=0, sparse=0)
    assert (result - weights).abs().max() < 0.02


def test_visible_weights_add_up_to_one():
    assert t.allclose(visible_weights(t.rand(4, 5, 5)).sum(0), t.ones(5, 5))


def make_drawing(x=100, output_x=300, weight=None, n_shapes=10, **kwargs):
    target = drawing.TargetImage(str(ROOT / "images/butterfly_mid.png"), weight, [(0, 0, 0)], x, output_x, 2)
    shape = drawing.Shape(shape_type=drawing.ShapeType.HEX, size_range=(0.06, 0.3))
    settings = dict(n_random=20, darkness=0.25, negative_penalty=0.1, outer_bound=None, inner_bound=None) | kwargs
    return drawing.Drawing(target, shape, n_shapes, **settings)


def test_drawing_is_repeatable_and_weights_work():
    draw = make_drawing(weight=str(ROOT / "images/duck_sq_w.jpg"))
    svgs = [draw.create_img()[1] for _ in range(2)]
    assert svgs[0] == svgs[1]


def test_drawing_fills_the_canvas_and_zoom_moves_it():
    _, _, coords, *_ = make_drawing().create_img()
    svgs = [make_drawing(output_x=o).create_img()[1] for o in (100, 300)]
    first_x = [float(svg.split('d="M ')[1].split()[0]) for svg in svgs]
    assert first_x[1] == pytest.approx(3 * first_x[0], abs=0.3)
    zoomed = make_drawing(zoom_fractions=(0.2, 0.2)).create_img()[2]
    for a, b in zip(coords["black"], zoomed["black"]):
        assert np.allclose(a.coords + 20, b.coords)


def test_saved_shapes_load_back_the_same(tmp_path, monkeypatch):
    (tmp_path / "outputs_drawing").mkdir()
    monkeypatch.chdir(tmp_path)
    coords = make_drawing().create_img(name="x")[2]
    loaded = drawing.load_coords_from_npz("outputs_drawing/x.npz")
    assert all(np.allclose(a.coords, b.coords) for a, b in zip(coords["black"], loaded["black"], strict=True))


def test_gcode_still_works():
    lines = make_img().create_canvas()
    groups = gcode.generate_thread_art_gcode(lines, 80, ARGS["group_orders"], (300.0, 0.0), debug_nodes=[0, 20, 40])
    assert len(groups) == 1 + 7 and all(len(g) > 5 for g in groups)


@pytest.mark.parametrize("path", sorted((ROOT / "recipes").glob("*.json")), ids=lambda p: p.stem)
def test_recipe_files_exist(path):
    recipe = json.loads(path.read_text())
    if recipe["kind"] == "thread":
        a = recipe["args"]
        files = ["images/" + f for f in [a["filename"], a.get("w_filename")] if f]
        if isinstance(a["n_lines_per_color"], list):
            assert len(a["palette"]) == len(a["n_lines_per_color"])
    elif recipe["kind"] == "paint":
        a = recipe["args"]
        files = ["images/" + f for f in [a["filename"], a.get("w_filename")] if f]
        assert len(a["palette"]) == len(a["max_lines_per_color"]) == len(a["order"])
    else:
        files = [recipe["target"]["image_path"]]
    assert all((ROOT / f).exists() for f in files)


def test_painter_small():
    """The newer method: every line joins two nodes that may be joined, limits are kept, and it is repeatable."""
    import numpy as np

    import painter

    geo = painter.geometry(60, 60, 40, "Rectangle")
    yy, xx = np.mgrid[:60, :60]
    target = np.stack([(xx > 30) * 1.0, (yy > 30) * 0.8, np.full((60, 60), 0.2)], -1).astype(np.float32)
    palette = [(255, 0, 0), (0, 200, 0), (0, 0, 0)]
    runs = [painter.generate(target, geo, palette, [(2, 30), (0, 40), (1, 40), (0, 40)], coverage=0.3) for _ in range(2)]
    assert runs[0] == runs[1]
    assert [k for k, _ in runs[0]] == [2, 0, 1, 0] and all(len(lines) <= 40 for _, lines in runs[0])
    assert sum(len(lines) for _, lines in runs[0]) > 20
    for k, lines in runs[0]:
        for i, j in lines:
            assert j in geo["joined"][i].tolist()
