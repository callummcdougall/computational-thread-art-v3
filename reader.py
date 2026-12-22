"""
Makes a page-by-page hook reader (one HTML file) for threading a piece by hand.

    python reader.py NAME [--names white,pink,black] [--open]

Reads outputs/NAME/lines.json and writes outputs/NAME/reader-NAME.html.

Use --open to view it: that serves the readers at http://localhost:8770/NAME (this machine only) and opens Chrome
there. Opening the .html file directly also works, but Chrome never remembers the microphone permission for a file,
so voice control asks again every few seconds. The server keeps running in the background; `--stop` ends it.

Each row is the next hook to take the thread to, written tens-units-side: "12-7-0" is hook 127, side 0. Hooks are
numbered from the one pointing right, going round anticlockwise; the side is the node's parity (same as the old PDFs).

"Picture" (or the P key) swaps the hook list for a drawing of how the piece should look at the end of the page you're
on, so turning pages steps through it one picture per page. "Play" runs through every page from the start.
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent
PORT = 8770  # fixed, so Chrome remembers the microphone permission and your page between sessions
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


class Handler(BaseHTTPRequestHandler):
    """Serves /NAME as outputs/NAME/reader-NAME.html, and nothing else."""

    def do_GET(self):
        path = self.path.split("?")[0].strip("/")
        if path == "reader-server-ping":
            return self.reply(200, b"thread-reader", "text/plain")
        if path == "reader-server-stop":
            self.reply(200, b"stopping", "text/plain")
            return self.server.shutdown()  # safe: each request runs in its own thread
        file = ROOT / "outputs" / path / f"reader-{path}.html"
        if not re.fullmatch(r"[\w.-]+", path) or ".." in path or not file.is_file():
            return self.reply(404, b"No such reader", "text/plain")
        self.reply(200, file.read_bytes(), "text/html; charset=utf-8")

    def reply(self, code: int, body: bytes, kind: str):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def ask(path: str) -> str | None:
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/{path}", timeout=1).read().decode()
    except OSError:
        return None


def open_reader(name: str) -> None:
    """Starts the background server if it isn't running, then opens the reader in Chrome."""
    if ask("reader-server-ping") != "thread-reader":
        subprocess.Popen(
            [sys.executable, __file__, "--serve"],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            time.sleep(0.1)
            if ask("reader-server-ping") == "thread-reader":
                break
        else:
            sys.exit(f"Could not start the reader server on port {PORT} (is something else using it?)")
    url = f"http://localhost:{PORT}/{name}"
    if subprocess.run(["open", "-a", "Google Chrome", url]).returncode:
        subprocess.run(["open", url])
    print(f"Opened {url}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?")
    p.add_argument("--names", help="comma-separated colour names, in palette order")
    p.add_argument("--open", action="store_true", help="serve on localhost and open in Chrome")
    p.add_argument("--serve", action="store_true", help="run the server in this terminal")
    p.add_argument("--stop", action="store_true", help="stop the background server")
    a = p.parse_args()
    if a.stop:
        print("Stopped" if ask("reader-server-stop") else "The reader server wasn't running")
    elif a.serve:
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    elif not a.name:
        p.error("give the name of a piece, e.g. python reader.py hx_2 --open")
    else:
        make_reader(a.name, a.names.split(",") if a.names else None)
        if a.open:
            open_reader(a.name)
