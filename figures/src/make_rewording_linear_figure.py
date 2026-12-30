"""Draw figures/rewording_linear.png: is the change of the answer linear in the difference between two wordings? Gemma-2-2b-it, template
positions. Refusal: results/48a_directions_first_look; known answers and benchmarks: results/48g_linearity_by_score of the analysis project,
with the score between the two answers that compete at the original wording. Usage:

    python figures/src/make_rewording_linear_figure.py /path/to/LLM_instabilities figures/rewording_linear.png
"""
import json

import numpy as np
from matplotlib.lines import Line2D

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
res = root / "results"
PURPLE, BLUE, GOLD = "#5b4a9e", "#1f77b4", "#c9a227"
LIGHT = {BLUE: "#9ecae1", GOLD: "#ead9a0"}
ref = json.load(open(res / "48a_directions_first_look" / "refusal.json"))["layers"]
new = json.load(open(res / "48g_linearity_by_score" / "summary.json"))["sets"]
fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH * 0.86, 5.6))
ax = axes[0, 0]
curves = [(PURPLE, "-", {int(l): v["corr"]["value"] for l, v in ref.items()}, {int(l): v["corr"]["ci"] for l, v in ref.items()})]
for which, c in (("K", BLUE), ("P", GOLD)):
    for cls, style in (("small", "-"), ("large", "--")):
        v = {int(l): x["held"]["corr"] for l, x in new[which][cls]["layers"].items()}
        curves.append((c, style, {l: x[0] for l, x in v.items()}, {l: x[1:] for l, x in v.items()}))
for c, style, mid, ci in curves:
    L = sorted(mid)
    ax.fill_between(L, *zip(*[ci[l] for l in L]), color=c, alpha=0.13, lw=0)
    ax.plot(L, [mid[l] for l in L], style, color=c, lw=LW)
ax.set(xlabel="layer", ylabel="predicted vs. actual", ylim=(-0.25, 1.02), title="(a) correlation")
ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.set_yticks([0, 0.5, 1])
bare(ax)
r, p = np.load(res / "48a_directions_first_look" / "points_refusal.npz"), np.load(res / "48g_linearity_by_score" / "points.npz")
part = lambda w, c: (p[f"{w}_pred_21"][:, p[f"{w}_{c}"]].ravel(), p[f"{w}_held"][:, p[f"{w}_{c}"]].ravel())
for ax, title, sets in ((axes[0, 1], "(b) refusal, layer 15", ((r["pred_15"], r["change"], PURPLE),)),
                        (axes[1, 0], "(c) known answers, layer 21", ((*part("K", "large"), LIGHT[BLUE]), (*part("K", "small"), BLUE))),
                        (axes[1, 1], "(d) benchmarks, layer 21", ((*part("P", "large"), LIGHT[GOLD]), (*part("P", "small"), GOLD)))):
    lim = 8
    for x, y, c in sets:
        ax.scatter(x, y, s=5, c=c, alpha=0.5, linewidths=0)
        print(title, c, "outside the frame", int(((abs(x) > lim) | (abs(y) > lim)).sum()), "of", len(x))
    ax.plot([-lim, lim], [-lim, lim], color="0.25", lw=1, ls="--")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), title=title, xlabel="predicted change", ylabel="actual change")
    ax.set_xticks([-5, 0, 5])
    ax.set_yticks([-5, 0, 5])
    bare(ax)
fig.legend([Line2D([], [], color=c, lw=LW) for c in (PURPLE, BLUE, GOLD)] + [Line2D([], [], color="0.35", lw=LW, ls=s) for s in ("-", "--")],
           ["refusal", "known answers", "benchmarks", "small edit or opening", "full rephrasing"], loc="outside lower center", ncols=3, fontsize=9.5)
save(fig, out)
