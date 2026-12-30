"""Draw figures/rewording_training.png: noise of wording left in the state after three kinds of training, by layer, Gemma-2-2b-it
(results/47_consistency_training/summary.json of the analysis project; new questions of the trained kinds, all openings). Usage:

    python figures/src/make_rewording_training_figure.py /path/to/LLM_instabilities figures/rewording_training.png
"""
import json

import numpy as np

from _paper_style import LW, bare, plt, save, setup

root, out = setup()
cell = json.load(open(root / "results" / "47_consistency_training" / "summary.json"))["cells"]["trained_kinds/openings"]
fig, ax = plt.subplots(figsize=(4.3, 2.6))
for arm, name, c in (("plain", "right answer", "0.45"), ("output", "same answer", "#1f77b4"), ("state", "same state", "#d95f02")):
    y = 100 * np.exp(np.array(cell[arm]["d_noise"]["mean"])); ax.plot(range(len(y)), y, color=c, lw=LW); ax.text(25.4, y[-1], name, va="center", fontsize=9.5)
    print(arm, np.round(y[[0, 6, 13, 18, 22, 25]], 0))
ax.plot([0, 25], [100, 100], color="0.35", lw=1, ls="--")
ax.set(xlabel="layer", ylabel="noise left (%)", ylim=(0, 108), xlim=(0, 32))
ax.set_xticks([0, 5, 10, 15, 20, 25])
bare(ax)
save(fig, out)
