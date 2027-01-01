"""
A second way of choosing the threads ("paint" recipes), for painterly portraits in several thread colours.

The older method (image_color.py) splits the picture into one image per thread colour and fills each one separately.
This one keeps a running picture of the piece as it is being made, and picks every line by asking: of all the lines
this thread could take next, which makes that picture closest to the source?

How the running picture works. The board is a grid of pixels a millimetre or two across. One thread crossing a pixel
hides a fraction `a` of it (thread width / pixel width), so the pixel moves that fraction of the way towards the
thread's colour: pixel <- pixel + a * (thread - pixel). Later threads sit on top of earlier ones, which is what really
happens, so lines are generated in the order they go on the board. Colours are mixed in linear light (as the eye
mixes fine threads from a distance) and compared with the source in Oklab, a colour space where equal steps look
equal, with lightness and colour weighted separately.

A thread the same colour as the backing board is worth having in the palette: the method uses it to cover up bright
lines where they cross areas that should be dark.

Each colour goes on in several passes ("cycles"). A pass ends early when no line improves the picture, so the line
counts in a recipe are upper limits; lines.json records what was actually used.

    python make.py make pearl_paint
"""

import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch as t
from PIL import Image, ImageEnhance

from coordinates import build_through_pixels_dict, pair_to_index

ROOT = Path(__file__).parent

# Oklab (Björn Ottosson, 2020). FLOOR lifts black slightly before the cube root: without it, differences between two
# near-blacks count for far more than they look, and the method smears thread over dark backgrounds to fix them.
FLOOR = 0.02
_M1 = t.tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = t.tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])


def srgb_to_linear(c: t.Tensor) -> t.Tensor:
    return t.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def oklab(linear: t.Tensor) -> t.Tensor:
    return (((linear.clamp(min=0) + FLOOR) @ _M1.T) ** (1 / 3)) @ _M2.T


def geometry(x: int, y: int, n_nodes: int, shape: str, critical_fracs=(0.14, 0.07), width_to_gap_ratio=2 / 3, jiggle: float = 0.0) -> dict:
    """Node positions, which nodes each node may connect to, and the pixels every such line crosses."""
    shape = "Ellipse" if shape.lower() in ["circle", "ellipse", "round"] else "Rectangle"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        d_coords, d_joined, _, t_pixels = build_through_pixels_dict(
            x, y, n_nodes, shape=shape, critical_fracs=tuple(critical_fracs), width_to_gap_ratio=width_to_gap_ratio, jiggle=jiggle
        )
    n = len(d_coords)
    return dict(
        coords=t.stack([d_coords[i] for i in range(n)]).float(),  # (y, x) per node
        joined={i: t.tensor(v).long() for i, v in d_joined.items()},
        pixels=t_pixels,
        n=n,
        x=x,
        y=y,
        shape=shape,
    )


def load_target(path: Path, x: int, y: int, boost: tuple[float, float] | None = None, sharpen: float = 0, brighten: float = 1, gamma: float = 1) -> np.ndarray:
    """
    The source as floats in 0..1, [y, x, 3]. `boost` = (contrast, saturation) multipliers, e.g. (1.15, 1.4).
    `sharpen` = percent of unsharp mask (e.g. 150), which makes eyes and mouths stand out more.
    """
    im = Image.open(path).convert("RGB").resize((x, y), Image.LANCZOS)
    if sharpen:
        from PIL import ImageFilter

        im = im.filter(ImageFilter.UnsharpMask(radius=x / 100, percent=int(sharpen), threshold=0))
    if boost:
        im = ImageEnhance.Color(ImageEnhance.Contrast(im).enhance(boost[0])).enhance(boost[1])
    if brighten != 1:
        im = ImageEnhance.Brightness(im).enhance(brighten)
    out = np.asarray(im).astype(np.float32) / 255
    return out**gamma if gamma != 1 else out  # below 1 lifts the mid-tones without clipping the highlights


def focus_weight(x: int, y: int, cx: float, cy: float, radius: float, strength: float) -> np.ndarray:
    """Importance map: 1 everywhere, rising to 1 + strength at (cx, cy). Positions and radius are fractions of width."""
    yy, xx = np.mgrid[:y, :x]
    d = ((xx / x - cx) ** 2 + ((yy / y - cy) * y / x) ** 2) / radius**2
    return (1 + strength * np.exp(-d)).astype(np.float32)


def generate(
    target: np.ndarray,
    geo: dict,
    palette: list[tuple[int, int, int]],
    schedule: list[tuple[int, int]],
    coverage: float,
    background: tuple[int, int, int] = (0, 0, 0),
    weight: np.ndarray | None = None,
    lum: float = 2.0,
    chroma: float = 6.0,
    patience: int = 12,
    hops: int = 0,
    too_dark: float = 1.0,
    power: float = 2.0,
    sweeps: int = 0,
    spread: list | None = None,
    top_down: bool = False,
    min_gain: float = 0.0,
    length_power: float = 0.0,
    length_weighted: bool = False,
    harm: float = 1.0,
    free: int = 0,
    free_stop: float = 0.0,
    free_grow: float = 0.0,
    free_stop_own: float = 0.0,
    ends: bool = False,
    log=None,
    seed: int = 0,
) -> list[list]:
    """
    schedule: [(colour index, most lines allowed), ...] in the order the groups go on the board.
    coverage: fraction of a pixel that one thread hides.
    hops: 0 = one continuous thread per colour (each line starts at the hook where the last one ended). More than 0 =
        also look at lines from that many other hooks, picked at random, and go there if one is clearly better (by
        hand: run the thread round the outside of the frame to that hook).
    too_dark: how much worse it counts to be darker than the source than to be lighter by the same amount. Above 1 it
        keeps dark lines (for eyes, hair) from streaking across light areas such as the rest of the face.
    power: 2 = squared error. Lower (1 to 1.5) counts small errors for more, so a line is charged properly for
        slightly spoiling pixels that were already right, which squared error almost ignores.
    sweeps: after the first run-through, redo every group this many times. The first time round, a group is chosen
        without knowing what will later go over it; a sweep re-chooses its lines knowing all the other threads.
    spread: gives every line an "area of effect". A list of [blur radius as a fraction of the width, weight]; the
        picture and the source are compared after blurring by each radius (0 = not blurred) and the errors added up.
        With blurring, a thread is judged by what it does to the average colour of its neighbourhood, so a mid-grey
        area gets threads in proportion (some black, some white, side by side) instead of all or none, and a line
        close to one just drawn is worth less. Without it (None), every pixel is compared on its own.
    top_down: choose the lines from the top of the pile downwards. The first line chosen (the one that helps most) is
        the top thread; each later line goes underneath everything chosen so far, so it only shows where it is not
        yet covered. The most useful lines end up fully visible and the marginal ones get buried. (The usual way is the
        reverse: first chosen is at the bottom, and the late, marginal lines lie on top of everything.) Not combined
        with sweeps. The result is still returned in the order the lines go on the board (last chosen first).
    length_power: 0 = score a line by its total benefit, which favours long lines even if much of their length does
        nothing or mild harm. 1 = score by average benefit per pixel crossed, as the older method does, so a line has
        to be good along its whole length. Values between blend the two.
    free: with top_down, drop the fixed turns: before each run of `free` lines, every colour offers its best line and
        the colour with the best offer takes the run. So a colour only goes on top where it is the best thing to put on top.
    free_stop: with free, a colour is finished once its best offer falls below this fraction of the best offer any
        colour has made (all colours are judged on one scale, so each stops when it stops being useful).
    ends: with free and spread, each line may go either under everything chosen so far or over it, whichever helps more.
        So black can still be laid over the tail of a white line that had to cross a dark area, and skin tones over a
        dark line that had to cross the face.
    free_stop_own: the same, but measured against that colour's own best offer, so a colour that only ever does small
        jobs (white highlights on a dark picture) is not cut off by another colour's big ones.
    free_grow: with free, runs get longer further down the pile: run = free * (1 + free_grow * lines so far / 1000).
    harm: how many times over to count the pixels a line makes worse (1 = plain sum). Above 1, a line that fixes two
        dark spots but darkens the light skin between them is rejected, as the older method's negative penalty does.
    min_gain: stop a pass once the best line available helps less than this fraction of the best line that colour
        has had. 0 = keep adding lines while they help at all.
    Returns one [colour index, [(from node, to node), ...]] per group, in the order the lines go on.
    """
    np.random.seed(seed)
    T = oklab(srgb_to_linear(t.tensor(target, dtype=t.float32)))
    pal = srgb_to_linear(t.tensor(palette, dtype=t.float32) / 255)
    board = srgb_to_linear(t.tensor(background, dtype=t.float32) / 255).expand_as(T).clone()
    W = t.ones(T.shape[:2]) if weight is None else t.tensor(weight, dtype=t.float32)
    scale = t.tensor([lum, chroma, chroma])
    pixels, n, nodes = geo["pixels"], geo["n"], list(geo["joined"].keys())
    used: set[tuple[int, int, int]] = set()

    def error(lab, goal):
        e = (((lab - goal) * scale) ** 2).sum(-1)
        if power != 2:
            e = (e + 1e-5) ** (power / 2)
        return e * (1 + (too_dark - 1) * (lab[..., 0] < goal[..., 0])) if too_dark != 1 else e

    def blurred(im, sigma):
        if not sigma:
            return im
        r = int(3 * sigma) + 1
        k = t.exp(-(t.arange(-r, r + 1).float() ** 2) / (2 * sigma**2))
        k = (k / k.sum()).view(1, 1, -1)
        v = im.permute(2, 0, 1).unsqueeze(1)  # [3, 1, y, x]
        v = t.nn.functional.conv2d(t.nn.functional.pad(v, (r, r, 0, 0), mode="replicate"), k.unsqueeze(2))
        v = t.nn.functional.conv2d(t.nn.functional.pad(v, (0, 0, r, r), mode="replicate"), k.unsqueeze(3))
        return v.squeeze(1).permute(1, 2, 0)

    if spread:
        T_linear = srgb_to_linear(t.tensor(target, dtype=t.float32))
        scales = [(f * target.shape[1], w, oklab(blurred(T_linear, f * target.shape[1]))) for f, w in spread]

    def slope(picture):
        """How the total error changes per unit change of each pixel of the finished picture."""
        c = picture.clone().requires_grad_(True)
        total = sum(w * (error(oklab(blurred(c, sigma)), goal) * W).sum() for sigma, w, goal in scales)
        return t.autograd.grad(total, c)[0]

    def line_pixels(i, j):
        line = pixels[pair_to_index(i, j, n)].long()
        keep = ~(line == 0).all(0)
        return line[0][keep], line[1][keep]

    def fill(k, n_max, i, under, through=None, above=None, probe=False):
        """
        Adds up to n_max lines of colour k, starting from node i, on top of `under` (changed in place).
        If threads are already known to go over this group, the finished picture is under * through + above, where
        `through` is how much of this layer still shows per pixel and `above` is what those later threads add.
        """
        colour, lines, fails = pal[k], [], 0
        if top_down:
            finished = lambda: under + clear.unsqueeze(-1) * board
        else:
            finished = lambda: under if through is None else under * through.unsqueeze(-1) + above
        G = (memo.get("G") if memo.get("G") is not None else slope(finished())) if spread else None
        memo["G"] = None
        F = finished() if ends else None

        def tally(per_pixel):
            # Adds up a line's effect pixel by pixel; pixels it makes worse count `harm` times over.
            return per_pixel.sum(-1) if harm == 1 else per_pixel.clamp(min=0).sum(-1) + harm * per_pixel.clamp(max=0).sum(-1)

        def best_from(i):
            js = geo["joined"][i]
            coords = pixels[pair_to_index(i, js, n)].long()  # [lines, 2, pixels], zero-padded
            padding = (coords == 0).all(1)
            ys, xs = coords[:, 0], coords[:, 1]
            u = under[ys, xs]
            step = coverage * (colour - u)
            if top_down:
                # The line goes under everything so far: it replaces that share of the board which still shows.
                step = coverage * clear[ys, xs].unsqueeze(-1) * (colour - board[ys, xs])
                before = u + clear[ys, xs].unsqueeze(-1) * board[ys, xs]
                after = before + step
            if spread:
                if through is not None:
                    step = step * through[ys, xs].unsqueeze(-1)
                gain = tally(-(G[ys, xs] * step).sum(-1).masked_fill(padding, 0))
                if ends:  # the same line laid over everything so far instead of under it
                    over = coverage * (colour - F[ys, xs])
                    gain_over = tally(-(G[ys, xs] * over).sum(-1).masked_fill(padding, 0))
            elif top_down:
                pass
            elif through is None:
                before, after = u, u + step
            else:
                th = through[ys, xs].unsqueeze(-1)
                before = u * th + above[ys, xs]
                after = before + step * th
            if not spread:
                goal = T[ys, xs]
                change = error(oklab(after), goal) - error(oklab(before), goal)
                gain = tally(-(change * W[ys, xs]).masked_fill(padding, 0))
            if length_power:
                if length_weighted:  # weighted average: divide by the importance the line passes through
                    size = W[ys, xs].reshape(padding.shape[0], padding.shape[1], -1).mean(-1).masked_fill(padding, 0).sum(-1) / W.mean()
                else:
                    size = (~padding).sum(-1).float()
                gain = gain / size.clamp(min=1) ** length_power
                if ends:
                    gain_over = gain_over / size.clamp(min=1) ** length_power
            on_top = None
            if ends:
                on_top = gain_over > gain
                gain = t.maximum(gain, gain_over)
            for q, j in enumerate(js.tolist()):
                if (k, min(i, j), max(i, j)) in used:
                    gain[q] = -1e9  # the same thread twice on one line adds nothing
            best = int(gain.argmax())
            return float(gain[best]), int(js[best]), bool(on_top[best]) if ends else False

        if probe:  # only report the best line from here, change nothing
            memo["G"] = G
            return best_from(i)
        for _ in range(n_max):
            g, j, top = best_from(i)
            for i2 in np.random.choice(nodes, hops, replace=False).tolist() if hops else []:
                g2, j2, top2 = best_from(i2)
                if g2 > max(g, 0) * 1.15:
                    g, j, i, top = g2, j2, i2, top2
            best_gain[k] = max(best_gain.get(k, 0.0), g)
            if g <= min_gain * best_gain[k]:
                # Nothing from this node helps (enough). Try from somewhere else a few times, then end this pass.
                fails += 1
                if fails > patience:
                    break
                i = int(np.random.choice(nodes))
                continue
            fails = 0
            yy, xx = line_pixels(i, j)
            if top_down and top:
                under[yy, xx] = coverage * colour + (1 - coverage) * under[yy, xx]
                clear[yy, xx] *= 1 - coverage
            elif top_down:
                under[yy, xx] += coverage * clear[yy, xx].unsqueeze(-1) * colour
                clear[yy, xx] *= 1 - coverage
            else:
                under[yy, xx] += coverage * (colour - under[yy, xx])
            used.add((k, min(i, j), max(i, j)))
            lines.append((i, j, top) if ends else (i, j))
            if spread:
                G = slope(finished())
                F = finished() if ends else None
            i = j + 1 if j % 2 == 0 else j - 1  # leave from the other side of the hook
        memo["G"] = G if lines else None
        return lines, i

    memo = {"G": None}  # the slope of the error for the current picture, kept between calls when nothing has changed
    best_gain: dict[int, float] = {}
    position: dict[int, int] = {}  # where each colour's thread was left
    groups = []
    if top_down:
        # `canvas` holds what the threads chosen so far add; `clear` is how much of the board still shows through them.
        canvas, clear = t.zeros_like(board), t.ones(T.shape[:2])
        if free:
            # No fixed turns: whichever colour has the best line available takes the next `free` lines.
            left = {}
            for k, n_max in schedule:
                left[k] = left.get(k, 0) + n_max
            stalls, peak, weak, own, on_top_groups = 0, 0.0, {}, {}, []
            while any(left.values()) and stalls <= 5 * patience:
                for k in left:
                    position.setdefault(k, int(np.random.choice(nodes)))
                # Each colour offers its best line from where its thread is, or from a few other hooks if that is better.
                offers = {}
                for c in left:
                    if left[c] > 0:
                        tries = [position[c]] + np.random.choice(nodes, 8, replace=False).tolist()
                        gains = [fill(c, 0, i, canvas, probe=True)[0] for i in tries]
                        best = int(np.argmax(gains))
                        if best and gains[best] > max(gains[0], 0) * 1.15:
                            position[c] = tries[best]
                        offers[c] = max(gains[0], gains[best])
                peak = max(peak, max(offers.values()))
                for c, g in offers.items():
                    # A colour whose best line is worth too little, three looks running, is finished.
                    own[c] = max(own.get(c, 0.0), g)
                    weak[c] = weak.get(c, 0) + 1 if g < max(free_stop * peak, free_stop_own * own[c]) else 0
                    # A colour that has not found a single useful line yet gets many more looks before it is dropped.
                    if (free_stop or free_stop_own) and weak[c] >= (3 if own[c] > 0 else 40):
                        left[c] = 0
                offers = {c: g for c, g in offers.items() if left[c] > 0}
                if not offers:
                    break
                k = max(offers, key=offers.get)
                run = int(free * (1 + free_grow * sum(len(g[1]) for g in groups + on_top_groups) / 1000))  # longer runs deeper in the pile
                lines, position[k] = fill(k, min(run, left[k]), position[k], canvas)
                if not lines:
                    stalls += 1
                    position = {c: int(np.random.choice(nodes)) for c in left}
                    continue
                stalls = 0
                left[k] -= len(lines)
                for pile, part in [(groups, [l[:2] for l in lines if not (ends and l[2])]), (on_top_groups, [l[:2] for l in lines if ends and l[2]])]:
                    if part and pile and pile[-1][0] == k:
                        pile[-1][1].extend(part)
                    elif part:
                        pile.append([k, part])
            # Board order: the lines laid under, last chosen first, then the lines laid over, in the order chosen.
            return [[k, [(j, i) for i, j in reversed(lines)]] for k, lines in reversed(groups)] + on_top_groups
        for k, n_max in schedule:
            lines, position[k] = fill(k, n_max, position.get(k, int(np.random.choice(nodes))), canvas)
            groups.append([k, lines])
        return [[k, [(j, i) for i, j in reversed(lines)]] for k, lines in reversed(groups)]
    canvas = board.clone()
    for k, n_max in schedule:
        lines, position[k] = fill(k, n_max, position.get(k, int(np.random.choice(nodes))), canvas)
        groups.append([k, lines])

    for sweep in range(sweeps):
        # Redo each group in turn, now knowing every thread that goes under it and over it.
        canvas = board.clone()
        # What lies over each group, worked out once per sweep from the top group down. (Groups above the one being
        # redone have not changed yet in this sweep, so these stay right.)
        over = [None] * len(groups)
        through, above = t.ones(T.shape[:2]), t.zeros_like(T)
        for g in range(len(groups) - 1, -1, -1):
            over[g] = (through, above)
            th_g, ab_g = t.ones(T.shape[:2]), t.zeros_like(T)
            for i, j in groups[g][1]:
                yy, xx = line_pixels(i, j)
                th_g[yy, xx] *= 1 - coverage
                ab_g[yy, xx] = ab_g[yy, xx] * (1 - coverage) + coverage * pal[groups[g][0]]
            through, above = th_g * through, ab_g * through.unsqueeze(-1) + above
        for g, (k, n_max) in enumerate(schedule):
            through, above = over[g]
            old = groups[g][1]
            for i, j in old:
                used.discard((k, min(i, j), max(i, j)))
            start = old[0][0] if old else int(np.random.choice(nodes))
            groups[g][1], _ = fill(k, n_max, start, canvas, through, above)
        if log:
            log(sweep, sum(len(lines) for _, lines in groups), float((error(oklab(canvas), T) * W).mean()))
    return groups


def render(groups: list[list], geo: dict, palette, path: Path, thread: float, background=(0, 0, 0), x_output: int = 1400):
    """Draws the lines in the order they go on, at the real thread width (`thread` = width / board width)."""
    import cairo

    y_output = int(round(x_output * geo["y"] / geo["x"]))
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, x_output, y_output)
    ctx = cairo.Context(surface)
    ctx.set_source_rgb(*[c / 255 for c in background])
    ctx.paint()
    ctx.set_line_width(thread * x_output)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    P = geo["coords"].numpy() * np.array([y_output / geo["y"], x_output / geo["x"]])
    for k, lines in groups:
        ctx.set_source_rgb(*[c / 255 for c in palette[k]])
        for i, j in lines:
            ctx.move_to(P[i][1], P[i][0])
            ctx.line_to(P[j][1], P[j][0])
        ctx.stroke()
    surface.write_to_png(str(path))


def make_paint(recipe: dict, name: str, outputs: Path) -> Path:
    a = recipe["args"]
    palette = [tuple(c) for c in a["palette"]]
    background = tuple(a.get("background", (0, 0, 0)))
    source = Image.open(ROOT / "images" / a["filename"])
    x = a["x"]
    y = int(round(x * source.height / source.width))
    geo = geometry(x, y, a["n_nodes"], a.get("shape", "Rectangle"), a.get("critical_fracs", (0.14, 0.07)), jiggle=a.get("jiggle", 0.0))
    target = load_target(ROOT / "images" / a["filename"], x, y, a.get("boost"), a.get("sharpen", 0), a.get("brighten", 1), a.get("gamma", 1))

    weight = None
    if a.get("w_filename"):  # same convention as thread recipes: dark = important
        w = np.asarray(Image.open(ROOT / "images" / a["w_filename"]).convert("L").resize((x, y))).astype(np.float32)
        weight = a.get("w_floor", 0.3) + (1 - w / 255) * a.get("w_gain", 2.0)
    if a.get("focus"):
        weight = (1 if weight is None else weight) * focus_weight(x, y, *a["focus"])
    if geo["shape"] == "Ellipse":  # nothing outside the ring matters
        yy, xx = np.mgrid[:y, :x]
        inside = (((xx + 0.5) / x - 0.5) ** 2 + ((yy + 0.5) / y - 0.5) ** 2) < 0.245
        weight = inside.astype(np.float32) * (1 if weight is None else weight)

    cycles = a.get("cycles", 6)
    order = [i - 1 for i in a["order"]]  # recipes count colours from 1, like group_orders
    schedule = [(k, a["max_lines_per_color"][k] // cycles) for _ in range(cycles) for k in order]
    t0 = time.time()
    groups = generate(
        target, geo, palette, schedule, coverage=a["thread"] * x, background=background, weight=weight,
        lum=a.get("lum", 2.0), chroma=a.get("chroma", 6.0), hops=a.get("hops", 0), too_dark=a.get("too_dark", 1.0), power=a.get("power", 2.0), sweeps=a.get("sweeps", 0), spread=a.get("spread"), top_down=a.get("top_down", False), min_gain=a.get("min_gain", 0.0), length_power=a.get("length_power", 0.0), length_weighted=a.get("length_weighted", False), harm=a.get("harm", 1.0), free=a.get("free", 0), free_stop=a.get("free_stop", 0.0), free_grow=a.get("free_grow", 0.0), free_stop_own=a.get("free_stop_own", 0.0), ends=a.get("ends", False),
        log=lambda s, n, e: print(f"sweep {s + 1}: {n} lines, error {e:.5f}", flush=True), seed=a.get("seed", 0),
    )  # fmt: skip
    groups = [g for g in groups if g[1]]
    n_lines = [sum(len(lines) for k, lines in groups if k == c) for c in range(len(palette))]
    print(f"{sum(n_lines)} lines in {time.time() - t0:.0f}s, per colour {n_lines}")

    save_dir = outputs / name
    save_dir.mkdir(parents=True, exist_ok=True)
    png = save_dir / f"{name}.png"
    render(groups, geo, palette, png, a["thread"], background, recipe.get("paint", {}).get("x_output", 1400))
    lines = {
        "palette": palette,
        "background": background,
        "size": [x, y],
        "nodes": [[round(c, 2) for c in node] for node in geo["coords"].tolist()],
        "groups": [{"color": k, "lines": lines} for k, lines in groups],  # in the order they go on; lines are [from, to]
        "n_lines_per_color": n_lines,
    }
    (save_dir / "lines.json").write_text(json.dumps(lines))
    return png


def suggest_palette(filename: str, n: int = 6, stretch: float = 1.2, seed: int = 0) -> list[tuple[int, int, int]]:
    """
    Thread colours to suit one image: the image's pixels sorted into n groups of similar colour (k-means in Oklab, with
    colour counting double so small bright areas get their own thread), then each pushed a little away from the
    average (`stretch`), because threads mix towards the middle and so need to start further out. Lightest first.
    A starting point to adjust by eye, and to match against thread you can buy.

        python painter.py pearl.jpg 6
    """
    rng = np.random.default_rng(seed)
    im = Image.open(ROOT / "images" / filename).convert("RGB").resize((120, 120))
    lab = oklab(srgb_to_linear(t.tensor(np.asarray(im).reshape(-1, 3) / 255, dtype=t.float32))) * t.tensor([1.0, 2.0, 2.0])
    centres = lab[rng.choice(len(lab), n, replace=False)]
    for _ in range(40):
        nearest = t.cdist(lab, centres).argmin(1)
        centres = t.stack([lab[nearest == k].mean(0) if (nearest == k).any() else centres[k] for k in range(n)])
    centres = lab.mean(0) + (centres - lab.mean(0)) * stretch
    lms = (centres / t.tensor([1.0, 2.0, 2.0])) @ t.linalg.inv(_M2).T
    linear = ((lms**3) @ t.linalg.inv(_M1).T - FLOOR).clamp(0, 1)
    srgb = t.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    colours = sorted([tuple(int(round(float(v) * 255)) for v in c) for c in srgb], key=lambda c: -sum(c))
    return colours


if __name__ == "__main__":
    import sys

    print(json.dumps(suggest_palette(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6)))
