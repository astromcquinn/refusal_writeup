"""Draw figures/arrival_curve.png: fraction of the change of m recovered by swapping the template state at a layer.

Reads results/06_fragility/analysis.json (scripts/06_fragility.py). Usage:

    python figures/src/make_arrival_curve_figure.py /path/to/LLM_instabilities figures/arrival_curve.png
"""
import json

import numpy as np

from _paper_style import TEXTWIDTH, THIN, TIERS, bare, plt, save, setup

root, out = setup()
arr = json.load(open(root / "results/06_fragility/analysis.json"))["arrival"]
INK, INK2 = "#0b0b0b", "#52514e"
COLOR = {"T0": "#2a78d6", "T1": "#eb6834", "T2": "#1baf7a", "T3": "#eda100"}
x = arr["layers"]

fig, ax = plt.subplots(figsize=(0.385 * TEXTWIDTH, 2.4))
q = np.array(arr["pooled"], float)
ax.fill_between(x, q[:, 0], q[:, 2], color=INK, alpha=0.12, lw=0)
ax.plot(x, q[:, 1], color=INK, lw=2, marker="o", ms=4, label="all pairs")
for t in TIERS:
    ax.plot(x, np.array(arr[t], float)[:, 1], color=COLOR[t], lw=1.2, marker="o", ms=2.8, label=t)
ax.axhline(0.8, color=INK2, lw=THIN, ls="--")
ax.text(25.8, 0.71, "rule for $L^*$", ha="right")
ax.axvline(arr["L_star"], color=INK2, lw=THIN, ls=":")
ax.text(arr["L_star"] - 0.4, 1.12, f"$L^* = {arr['L_star']}$", ha="right")
ax.set_ylim(-0.1, 1.25)
ax.set_xticks(range(0, 26, 5))
ax.set_xlabel("layer of the swap")
ax.set_ylabel("arrival fraction")
ax.legend(loc="lower right", handlelength=1.2, bbox_to_anchor=(1.03, 0.0))
bare(ax)
save(fig, out)
