"""Draw figures/rewording_margin.png: how far prompts sit from the point where the answer changes, in units of how far
rewording moves them, against model size (results/39_prediction_test/{refusal,known}.csv). Usage:

    python figures/src/make_rewording_margin_figure.py /path/to/LLM_instabilities figures/rewording_margin.png
"""
import csv

import numpy as np

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
SIZE = {"2b": 2.61, "9b": 9.24, "qwen0.5b": 0.494, "qwen1.5b": 1.544, "qwen3b": 3.086, "qwen7b": 7.616, "qwen14b": 14.77, "qwen32b": 32.76}
BLUE, ORANGE = "#1f77b4", "#d95f02"
fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.4))
for name, marker, fill in (("refusal", "o", False), ("known", "s", True)):
    rows = list(csv.DictReader(open(root / "results" / "39_prediction_test" / f"{name}.csv")))
    for colour, models in ((BLUE, ("2b", "9b")), (ORANGE, ("qwen0.5b", "qwen1.5b", "qwen3b", "qwen7b", "qwen14b", "qwen32b"))):
        models = [m for m in models if any(r["model"] == m for r in rows)]
        z = {m: np.array([abs(float(r["q"])) / float(r["spread"]) for r in rows if r["model"] == m]) for m in models}
        f = [100 * np.mean([float(r["flip_share"]) for r in rows if r["model"] == m]) for m in models]
        x = [SIZE[m] for m in models]
        med = [np.median(z[m]) for m in models]
        style = dict(color=colour, marker=marker, ms=5.5, lw=LW, ls="-" if fill else "--", markerfacecolor=colour if fill else "white")
        axes[0].vlines(x, *zip(*(np.quantile(z[m], [0.25, 0.75]) for m in models)), color=colour, lw=LW, alpha=0.4)
        axes[0].plot(x, med, **style)
        axes[1].plot(x, f, **style)
        for m, a, b in zip(models, med, f):
            print(name, m, "margin/spread median %.1f quartiles %.1f %.1f" % (a, *np.quantile(z[m], [0.25, 0.75])), "flips %.1f%%" % b)
axes[0].axhline(1, color="0.35", lw=LW, ls=":")
axes[0].set(yscale="log", title="(a) margin / spread", yticks=[1, 3, 10, 30, 100], yticklabels=["1", "3", "10", "30", "100"])
axes[1].set(ylim=(0, 20), title="(b) wordings that flip (%)")
axes[0].minorticks_off()
for ax in axes:
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1.5, 3, 7, 15, 33], ["0.5", "1.5", "3", "7", "15", "33"])
    ax.minorticks_off()
    ax.set_xlabel("parameters (billions)")
    bare(ax)
for label, colour, marker, fill in (("Gemma, known", BLUE, "s", 1), ("Qwen, known", ORANGE, "s", 1), ("Gemma, refusal", BLUE, "o", 0), ("Qwen, refusal", ORANGE, "o", 0)):
    axes[1].plot([], [], color=colour, marker=marker, ms=5.5, ls="-" if fill else "--", markerfacecolor=colour if fill else "white", label=label)
fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=2, handlelength=1.8, columnspacing=2.0)
save(fig, out)
