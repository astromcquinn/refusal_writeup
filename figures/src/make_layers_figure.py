"""Draw figures/layers.png: share of the change of m written at each layer, and its cumulative sum.

Reads results/08_sources/analysis.json (scripts/08_sources.py). Usage:

    python figures/src/make_layers_figure.py /path/to/LLM_instabilities figures/layers.png
"""
import json

import numpy as np

from _paper_style import TEXTWIDTH, TIERS, bare, plt, save, setup

root, out = setup()
lay = json.load(open(root / "results/08_sources/analysis.json"))["layers"]
COLOR = {"T0": "#1f77b4", "T1": "#ff7f0e", "T2": "#2ca02c", "T3": "#d62728"}
Lr = np.arange(26)

fig, ax = plt.subplots(1, 2, figsize=(0.95 * TEXTWIDTH, 2.7), width_ratios=[1.5, 1])
w = 0.2
for j, t in enumerate(TIERS):
    ax[0].bar(Lr + (j - 1.5) * w, lay["shares"][t], w, color=COLOR[t], label=t)
ax[0].plot(Lr, lay["shares"]["all"], "k.-", lw=0.9, ms=4, label="all")
ax[0].set_ylabel(r"share of the change of $m$")
ax[0].legend(loc="upper right")
ax[1].plot(Lr, lay["cumulative_share"]["all"], "o-", color="#1f77b4", label="cumulative share")
ax[1].plot(Lr, lay["arrival_median"]["all"], "s-", color="#ff7f0e", ms=3, lw=1.1, label="median arrival\nfraction\n" + r"($|\Delta m| > 0.5$)")
ax[1].set_ylabel("fraction of the change")
ax[1].legend(loc="lower right")
for a in ax:
    a.set_xlabel("layer")
    a.set_xticks(range(0, 26, 5))
    bare(a)
save(fig, out)
