"""Draw figures/rewording_late_state.png: noise of wording left in the state, by layer, when the "same state" loss covers
all layers, the last half, the last quarter or the final layer only, next to "same answer" and the control, Gemma-2-2b-it
(results/47b_late_state/noise_by_layer.csv of the analysis project; new questions of the trained kinds, all openings). Usage:

    python figures/src/make_rewording_late_state_figure.py /path/to/LLM_instabilities figures/rewording_late_state.png
"""
import csv

import numpy as np

from _paper_style import LW, bare, plt, save, setup

root, out = setup()
rows = list(csv.DictReader(open(root / "results" / "47b_late_state" / "noise_by_layer.csv")))
ARMS = (
    ("plain", "right answer (control)", "0.45", "-", None),
    ("output", "same answer", "#1f77b4", "-", None),
    ("state_final", "same state, final layer only", "#7570b3", ":", 25),
    ("state_quarter", "same state, last quarter", "#1b9e77", "--", 19),
    ("state_half", "same state, last half", "#e6ab02", "-.", 13),
    ("state", "same state, all layers", "#d95f02", "-", 0),
)
fig, ax = plt.subplots(figsize=(5.6, 3.0))
for arm, name, c, ls, first in ARMS:
    r = sorted((x for x in rows if x["arm"] == arm), key=lambda x: int(x["layer"]))
    y = 100 * np.exp(np.array([float(x["d_ln_noise"]) for x in r]))
    ax.plot(range(len(y)), y, color=c, lw=LW, ls=ls, label=name)
    if first:  # where this copy's loss begins
        ax.plot([first], [y[first]], marker="v", color=c, ms=6, ls="none")
    print(arm, np.round(y[[0, 3, 6, 13, 19, 25]], 0))
ax.plot([0, 25], [100, 100], color="0.35", lw=1, ls="--")
ax.set(xlabel="layer", ylabel="noise left (%)", ylim=(0, 108), xlim=(0, 25))
ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
bare(ax)
save(fig, out)
