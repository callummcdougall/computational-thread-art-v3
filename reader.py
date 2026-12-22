"""
Makes a page-by-page hook reader (one HTML file) for threading a piece by hand.

    python reader.py NAME [--names white,pink,black]

Reads outputs/NAME/lines.json and writes outputs/NAME/reader-NAME.html. Open that file in Chrome.

Each row is the next hook to take the thread to, written tens-units-side: "12-7-0" is hook 127, side 0. Hooks are
numbered from the one pointing right, going round anticlockwise; the side is the node's parity (same as the old PDFs).

"Picture" (or the P key) swaps the hook list for a drawing of how the piece should look at the end of the page you're
on, so turning pages steps through it one picture per page. "Play" runs through every page from the start.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).parent
OVERLAP = 5  # rows repeated from the previous group of the same colour, to help find your place

KNOWN_NAMES = {(255, 255, 255): "white", (0, 0, 0): "black", (255, 0, 0): "red", (240, 40, 130): "pink"}


def group_slice(group_orders: list[int], group_idx: int, n_lines: int) -> slice:
    """Same split as ThreadArtColorParams.get_group_slice, so the reader always agrees with the picture."""
    color_idx = group_orders[group_idx]
    n_groups = group_orders.count(color_idx)
    n_before = group_orders[:group_idx].count(color_idx)
    size, remainder = divmod(n_lines, n_groups)
    start = size * n_before + min(n_before, remainder)
    return slice(start, start + size + (n_before < remainder))


def build_items(data: dict, names: list[str]) -> tuple[list, list]:
    """Returns (items, groups). An item is ["h", group_idx] for a group header or ["n", node, kind, n_in_group(, from_node)]."""
    orders = data["group_orders"]
    total = sum(len(lines) for lines in data["lines"])
    items, groups, done = [], [], 0
    seen = {c: 0 for c in set(orders)}
    for g_idx, c in enumerate(orders):
        lines = data["lines"][c][::-1]  # best lines go on last
        sl = group_slice(orders, g_idx, len(lines))
        chunk = lines[sl]
        seen[c] += 1
        groups.append(
            dict(
                color=names[c],
                rgb=data["palette"][c],
                part=f"{seen[c]}/{orders.count(c)}",
                n=len(chunk),
                done_before=done,
                total=total,
                item=len(items),
            )
        )
        items.append(["h", g_idx])
        if not chunk:
            continue
        if sl.start == 0:
            items.append(["n", chunk[0][1], "start", 0])  # tie on here
        else:
            for line in lines[max(0, sl.start - OVERLAP) : sl.start]:
                items.append(["n", line[0], "prev", 0])  # already done, shown for orientation
        for i, line in enumerate(chunk):
            items.append(["n", line[0], "go", i + 1, line[1]])  # last entry: the node this line comes from
        done += len(chunk)
    return items, groups


def make_reader(name: str, names: list[str] | None = None) -> Path:
    out_dir = ROOT / "outputs" / name
    data = json.loads((out_dir / "lines.json").read_text())
    palette = [tuple(c) for c in data["palette"]]
    names = names or [KNOWN_NAMES.get(c, f"colour {i + 1}") for i, c in enumerate(palette)]
    assert len(names) == len(palette), f"need {len(palette)} colour names, got {len(names)}"
    items, groups = build_items(data, names)
    h, w = data["size"]  # nodes are stored (y, x); the page wants (x, y) as fractions of the board
    nodes = [[round(x / w, 4), round(y / h, 4)] for y, x in data["nodes"]]
    payload = dict(name=name, n_hooks=len(nodes) // 2, items=items, groups=groups, nodes=nodes)
    html = (ROOT / "templates" / "reader.html").read_text().replace("/*DATA*/", json.dumps(payload))
    path = out_dir / f"reader-{name}.html"
    path.write_text(html)
    n_lines = sum(g["n"] for g in groups)
    print(f"Wrote {path} ({n_lines} lines, {len(groups)} groups, {payload['n_hooks']} hooks)")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("--names", help="comma-separated colour names, in palette order")
    a = p.parse_args()
    make_reader(a.name, a.names.split(",") if a.names else None)
