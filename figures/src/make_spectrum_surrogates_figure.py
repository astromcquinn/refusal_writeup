"""Draw figures/spectrum_surrogates.png: how much of a real edit's layer-6 difference, and of copies that match it in more and more,
is left along itself at each later layer (Gemma-2-2b-it; results/52c_surrogates_at_layer6/summary.json of the analysis project). Usage:

    python figures/src/make_spectrum_surrogates_figure.py /path/to/LLM_instabilities figures/spectrum_surrogates.png
"""
import json

import numpy as np

from _paper_style import LW, SMALL, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
d = json.load(open(root / "results" / "52c_surrogates_at_layer6" / "summary.json"))
SRC = d["source_layer"]
ROWS = [("real", "the real difference", "#000000", "-"), ("cov_env", "noise, covariance of the states", "#1f77b4", "-"),
        ("minus", "real, sign reversed", "#b2182b", "--"), ("perm", "real vectors, shuffled along tokens", "#d95f02", "-"),
        ("rot", "real, rotated (same spectrum)", "#7b3294", "-"), ("iso_env", "isotropic noise", "#7f7f7f", "--")]
fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 3.3), sharey=True)
for ax, (which, title) in zip(axes, (("K", "Known answers"), ("P", "Benchmark questions"), ("R", "Refusal prompts"))):
    for ty, label, colour, ls in ROWS:
        r = d["sets"][which]["types"][ty]["left"]
        x = np.arange(SRC, len(r["median"]))
        ax.fill_between(x, np.array(r["lo"])[SRC:], np.array(r["hi"])[SRC:], color=colour, alpha=0.12, lw=0)
        ax.plot(x, np.array(r["median"])[SRC:], color=colour, ls=ls, lw=LW, label=label)
    ax.set_title(title)
    ax.set_xlabel("layer")
    ax.set_ylim(0, 1.02)
    bare(ax)
axes[0].set_ylabel("share left along\nthe layer-6 difference")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=2, fontsize=8.5, frameon=False, handlelength=2.2, columnspacing=1.5)
save(fig, out)
