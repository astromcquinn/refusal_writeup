"""Draw figures/rewording_linear.png: is the change of the answer linear in the difference between two wordings? Gemma-2-2b-it, template
positions (results/48a_directions_first_look of the analysis project). Usage:

    python figures/src/make_rewording_linear_figure.py /path/to/LLM_instabilities figures/rewording_linear.png
"""
import json

import numpy as np

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
res = root / "results" / "48a_directions_first_look"
PURPLE, BLUE, ORANGE = "#5b4a9e", "#1f77b4", "#d95f02"
ref, known = (json.load(open(res / f"{n}.json"))["layers"] for n in ("refusal", "known"))
L = [int(x) for x in ref]
fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.9), width_ratios=(1.15, 1, 1))
ax = axes[0]
for name, colour, get in (("refusal", PURPLE, lambda x: ref[x]["corr"]), ("known, opening added", BLUE, lambda x: known[x]["openings"]["corr"]), ("known, second phrasing", ORANGE, lambda x: known[x]["second phrasing"]["corr"])):
    e = [get(str(x)) for x in L]
    ax.fill_between(L, *zip(*[v["ci"] for v in e]), color=colour, alpha=0.18, lw=0)
    ax.plot(L, [v["value"] for v in e], color=colour, lw=LW, label=name)
ax.set(xlabel="layer", ylabel="predicted vs. actual", ylim=(-0.25, 1), title="(a) correlation")
ax.set_xticks([0, 10, 20])
ax.set_yticks([0, 0.5, 1])
bare(ax)
r, k = np.load(res / "points_refusal.npz"), np.load(res / "points_known.npz")
for ax, title, sets, lim in ((axes[1], "(b) refusal, layer 15", ((r["pred_15"], r["change"], PURPLE),), 8),
                             (axes[2], "(c) known, layer 21", ((k["pred_21"][:, 7:].ravel(), k["change"][:, 7:].ravel(), ORANGE), (k["pred_21"][:, :7].ravel(), k["change"][:, :7].ravel(), BLUE)), 8)):
    for x, y, c in sets:
        ax.scatter(x, y, s=4, c=c, alpha=0.35, linewidths=0)
        print(title, "outside the frame", int(((abs(x) > lim) | (abs(y) > lim)).sum()), "of", len(x))
    ax.plot([-lim, lim], [-lim, lim], color="0.25", lw=1, ls="--")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), title=title, xlabel="predicted change")
    ax.set_aspect("equal")
    ax.set_xticks([-5, 0, 5])
    ax.set_yticks([-5, 0, 5])
    bare(ax)
axes[1].set_ylabel("actual change")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9)
save(fig, out)
