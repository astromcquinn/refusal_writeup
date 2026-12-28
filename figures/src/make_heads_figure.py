"""Draw figures/heads.png: share of the change of m by attention head.

Reads results/08_sources/analysis.json (scripts/08_sources.py). Usage:

    python figures/src/make_heads_figure.py /path/to/LLM_instabilities figures/heads.png
"""
import json

import numpy as np

from _paper_style import TEXTWIDTH, TIERS, bare, plt, save, setup

root, out = setup()
hd = json.load(open(root / "results/08_sources/analysis.json"))["heads"]
C = plt.rcParams["axes.prop_cycle"].by_key()["color"]

fig, axd = plt.subplot_mosaic([["map", "map"], ["top", "cls"]], figsize=(TEXTWIDTH, 5.9), height_ratios=[1, 1.15])
ax = axd["map"]
sh = np.array(hd["share"]["all"])
v = float(np.abs(sh).max())
im = ax.imshow(sh.T, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v)
ax.set(xlabel="layer", ylabel="head", xticks=range(0, 26, 5), yticks=range(8), title="Share of the change by head (first order)")
fig.colorbar(im, ax=ax, pad=0.01, ticks=[-0.08, -0.04, 0, 0.04, 0.08])

ax = axd["top"]
for t, c in zip(("all", *TIERS), C):
    ax.plot(hd["top_k"][t]["k"], hd["top_k"][t]["top_k_abs_fraction_of_abs"], "o-", color=c, lw=1.2, label=t)
ax.set_xscale("log")
ax.set_xticks([1, 10, 100], ["1", "10", "100"])
ax.set(xlabel="$k$ (leading heads\nby |share|)", ylabel="fraction of the sum\nof absolute shares", title="Concentration")
ax.legend(loc="upper left")
bare(ax)

ax = axd["cls"]
cls = np.array(hd["share_by_class_by_layer"])
for j, (label, c) in enumerate(zip(("prefix", "user", "template"), C)):
    ax.plot(np.arange(26), cls[:, j], "o-", color=c, lw=1.2, ms=3, label=label)
ax.set(xlabel="layer", ylabel="share,\nsummed over heads", xticks=range(0, 26, 5), title="By the tokens\nthat the heads read")
ax.legend(loc="upper right", handlelength=0.9, handletextpad=0.3, borderaxespad=0, bbox_to_anchor=(1.07, 1.0))
bare(ax)
save(fig, out)
