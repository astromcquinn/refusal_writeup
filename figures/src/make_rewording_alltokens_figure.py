"""Draw figures/rewording_alltokens.png: the linear test with every token position, Gemma-2-2b-it.

(a-c) For small edits that keep the number of tokens: correlation between the first-order prediction and the real change of the score, by
layer, with the gradient and the difference at every position, at the template positions only, and at every position with the mean of the
gradients at the two wordings; and the share of the all-position prediction that sits at the template positions.
(d) For openings and rephrasings: how much of the real change of the score is reproduced when the template-position difference alone is put
into the original wording. Source: results/48l_all_token_linearity/summary.json of the analysis project. Usage:

    python figures/src/make_rewording_alltokens_figure.py /path/to/LLM_instabilities figures/rewording_alltokens.png
"""
import json

import numpy as np

from _paper_style import LW, SMALL, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
S = json.load(open(root / "results" / "48l_all_token_linearity" / "summary.json"))
BLUE, GREY, GREEN, RED = "#1f77b4", "0.45", "#1a8f6c", "#b2182b"
titles = {"K": "(a) known answers, small edits", "P": "(b) benchmark questions, small edits", "R": "(c) refusal, small edits"}

fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 5.4), sharey=True, sharex=True)
axes = axes.ravel()
for ax, which in zip(axes, "KPR"):
    by = S["pairs"][which]["by_entry"]
    x = np.array([-1 if e == "emb" else int(e) for e in by])
    for key, colour, ls, label in (("all_positions", BLUE, "-", "every position"), ("template_only", GREY, "--", "template only"),
                                   ("all_positions_mean_gradient", GREEN, ":", "every position, mean gradient")):
        v = np.array([[np.nan if c is None else c for c in by[e][key]["corr"]] for e in by], float)
        ok = np.isfinite(v[:, 0])
        ax.fill_between(x[ok], v[ok, 1], v[ok, 2], color=colour, alpha=0.18, lw=0)
        ax.plot(x[ok], v[ok, 0], color=colour, ls=ls, lw=LW + 0.2, label=label)
    ax.plot(x, [by[e]["share"]["template"] for e in by], color=RED, ls="-.", lw=LW - 0.3, label="share at the template tokens")
    ax.set_title(titles[which], fontsize=SMALL)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    bare(ax)
axes[2].set_xlabel("layer")
axes[0].set_ylabel("correlation; share")
axes[2].set_ylabel("correlation; share")
axes[0].set_ylim(-0.05, 1.03)
axes[2].legend(loc="lower right", fontsize=8.5, frameon=False, labelspacing=0.35, handlelength=2.0, borderaxespad=0.2)

ax = axes[3]
for which, colour in (("K", BLUE), ("P", "#d95f02")):
    rows = S["patch"][which]
    layers = sorted({int(k.split("_")[0]) for k in rows})
    for part, ls in (("small", "-"), ("large", "--")):
        v = np.array([rows[f"{L}_{part}"]["patch_on_actual"]["slope"] for L in layers])
        ax.fill_between(layers, v[:, 1], v[:, 2], color=colour, alpha=0.15, lw=0)
        name = {("K", "small"): "known, opening", ("K", "large"): "known, rephrased", ("P", "small"): "benchmark, small edit", ("P", "large"): "benchmark, rephrased"}[which, part]
        ax.plot(layers, v[:, 0], color=colour, ls=ls, lw=LW + 0.2, marker="o", ms=3, label=name)
ax.set_title("(d) carried by the template tokens", fontsize=SMALL)
ax.set_xlabel("layer")
ax.set_xlim(-2, 26)
ax.legend(loc="upper left", fontsize=8.5, frameon=False, labelspacing=0.35, handlelength=2.0, borderaxespad=0.2)
bare(ax)
save(fig, out)
