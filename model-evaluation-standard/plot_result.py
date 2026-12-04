import json, re
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import argparse

ap = argparse.ArgumentParser(description="Plots results from the folder given")
ap.add_argument("--paths", required=True, help="Paths to the folders, comma separted")
ap.add_argument("--names", required=True, help="Name of approches to be show on the graph")
args = ap.parse_args()

figs = [plt.figure(figsize=(8, 4)) for _ in range(5)]
axes = [f.add_subplot(111) for f in figs]

for path, name in zip(args.paths.split(','), args.names.split(',')):
    folder = Path(path)
    records = []
    for p in folder.glob("*.json"):
        d = json.loads(p.read_text())
        m = re.search(r"epoch_(\d+)", d.get("ckpt", p.stem))
        x = int(m.group(1)) if m else p.stem
        records.append((x, d["metrics"]))

    records.sort(key=lambda r: (isinstance(r[0], str), r[0]))

    groups = defaultdict(lambda: defaultdict(list))
    for x, metrics in records:
        for k, v in metrics.items():
            groups[k.split("_")[0]][k].append((x, v))

    for ax, (prefix, series) in zip(axes, sorted(groups.items())):
        for full_name, pts in series.items():
            ax.plot(*zip(*pts), marker="o", label=f"{name}: " + full_name)
        ax.set_title(prefix)
        ax.legend()
        ax.grid(True, alpha=0.3)

for f in figs:
    f.tight_layout()
plt.show()