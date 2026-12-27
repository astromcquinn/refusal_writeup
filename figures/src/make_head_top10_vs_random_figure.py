"""Draw figures/head_top10_vs_random.png: the ten leading heads against random sets of ten.

Reads results/13_head_swap/analysis.json (scripts/13_head_swap.py). Usage:

    python figures/src/make_head_top10_vs_random_figure.py /path/to/LLM_instabilities figures/head_top10_vs_random.png
"""
import json

import numpy as np

from _paper_style import TEXTWIDTH, THIN, bare, plt, save, setup

root, out = setup()
A = json.load(open(root / "results/13_head_swap/analysis.json"))

fig, axs = plt.subplots(1, 2, figsize=(0.85 * TEXTWIDTH, 2.9), sharey=True)
rng = np.random.default_rng(0)      # horizontal jitter only, as in the original
for ax, q, title in ((axs[0], "S", "Sufficiency $S$\n(only the set reads the rewording)"), (axs[1], "N", "Necessity $N$\n(all but the set read it)")):
    for i, typ in enumerate(("rand_all", "rand_layer")):
        v = np.array(A["random_sets"][typ][q])
        ax.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=10, color="#777777", alpha=0.8, lw=0)
    for i, nm in enumerate(("next_10", "mid_all", "top_10")):
        d = A["ten"]["all"][nm][q]
        ax.errorbar([2 + i], [d["est"]], yerr=[[d["est"] - d["lo"]], [d["hi"] - d["est"]]], fmt="o", ms=4.5, capsize=3,
                    color="#1f77b4" if nm == "top_10" else "#2ca02c")
    for y in (0.3, 0.5):
        ax.axhline(y, color="k", lw=THIN, ls=":")
    ax.set_xticks(range(5), ["rand_all", "rand_layer", "ranks 11–20", "layers 7–16", "top_10"], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_title(title)
    bare(ax, grid=False)
axs[0].set_ylabel("share of the change of $m$")
save(fig, out)
