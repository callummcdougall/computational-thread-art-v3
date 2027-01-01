"""Data for the layer viewer (docs/layers/index.html): python experiments/layer_viewer.py "Label=name" ...
Writes docs/layers/NAME.json (threads listed from the top of the pile down) and docs/layers/sets.json."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
out = ROOT / "docs" / "layers"
sets = []
for arg in sys.argv[1:]:
    label, name = arg.split("=")
    d = json.loads((ROOT / "outputs" / name / "lines.json").read_text())
    groups = [{"c": g["color"], "l": [p for line in reversed(g["lines"]) for p in line]} for g in reversed(d["groups"])]
    data = dict(palette=d["palette"], board=d["background"], size=d["size"], nodes=[[round(x, 1), round(y, 1)] for y, x in d["nodes"]], groups=groups)
    (out / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")))
    sets.append(dict(label=label, file=f"{name}.json"))
(out / "sets.json").write_text(json.dumps(sets))
print("wrote", [s["file"] for s in sets])
