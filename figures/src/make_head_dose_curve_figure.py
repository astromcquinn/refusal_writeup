"""Draw figures/head_dose_curve.png: sufficiency and necessity of the k leading heads.

Reads results/13_head_swap/analysis.json (scripts/13_head_swap.py). Usage:

    python figures/src/make_head_dose_curve_figure.py /path/to/LLM_instabilities figures/head_dose_curve.png
"""
import json

import numpy as np

from _paper_style import TEXTWIDTH, THIN, bare, plt, save, setup

root, out = setup()
dose = json.load(open(root / "results/13_head_swap/analysis.json"))["dose"]["pooled"]
ks = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]

fig, ax = plt.subplots(figsize=(0.85 * TEXTWIDTH, 3.9))
for key, lab, col, fmt in (("S", "sufficiency $S$", "#1f77b4", "o-"), ("N", "necessity $N$", "#d62728", "o-"), ("first_order", "first-order share", "#555555", "s--")):
    est, lo, hi = (np.array([dose[str(k)][key][f] for k in ks]) for f in ("est", "lo", "hi"))
    ax.plot(ks, est, fmt, color=col, label=lab)
    ax.fill_between(ks, lo, hi, color=col, alpha=0.15, lw=0)
ax.axhline(0.5, color="k", lw=THIN, ls=":")
ax.set_xscale("log")
ax.minorticks_off()
ax.set_xticks(ks, [str(k) for k in ks])
ax.set_xlabel("$k$ (leading heads, ranked on\nthe other half of the prompts)")
ax.set_ylabel("share of the change of $m$")
ax.legend(loc="upper left")
bare(ax)
save(fig, out)
