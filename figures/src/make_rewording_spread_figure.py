"""Draw figures/rewording_spread.png: spread predicted from one wording against the spread observed over the others,
on held-out prompts (results/39_prediction_test/{refusal,known}.csv and results/40_standard_benchmark/questions.csv of the
analysis project; test models only). Usage:

    python figures/src/make_rewording_spread_figure.py /path/to/LLM_instabilities figures/rewording_spread.png
"""
import csv

import numpy as np

from _paper_style import THIN, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
BLUE, ORANGE = "#1f77b4", "#d95f02"
fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.6))
for ax, name, title in zip(axes, ("39_prediction_test/refusal", "39_prediction_test/known", "40_standard_benchmark/questions"),
                           ("(a) refusal", "(b) known answers", "(c) benchmarks")):
    rows = [r for r in csv.DictReader(open(root / "results" / f"{name}.csv")) if r["model"] != "2b"]
    rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))]
    x, y = (np.array([float(r[c]) for r in rows]) for c in ("spread_predicted", "spread"))
    colour = [BLUE if r["model"] == "9b" else ORANGE for r in rows]
    ax.scatter(x, y, s=5, c=colour, alpha=0.4, linewidths=0)
    lo, hi = np.quantile(np.r_[x, y], [0.002, 0.998])
    ax.plot([lo, hi], [lo, hi], color="0.25", lw=THIN + 0.2, ls="--")
    ax.set(xscale="log", yscale="log", xlim=(lo * 0.8, hi * 1.25), ylim=(lo * 0.8, hi * 1.25), title=title, xlabel="predicted spread")
    ax.set_aspect("equal")
    ticks = [t for t in ((0.3, 1, 3) if ax is axes[0] else (0.1, 1, 10)) if lo * 0.8 < t < hi * 1.25]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    bare(ax)
    for m in dict.fromkeys(r["model"] for r in rows):
        i = [r["model"] == m for r in rows]
        a, b = np.log(x[i]), np.log(y[i])
        print(name, m, sum(i), "held-out R2 %.2f" % (1 - ((b - a) ** 2).sum() / ((b - b.mean()) ** 2).sum()), "typical factor %.2f" % np.exp(np.sqrt(((b - a) ** 2).mean())))
    print("outside the frame", int(((y < lo * 0.8) | (y > hi * 1.25) | (x < lo * 0.8) | (x > hi * 1.25)).sum()), "of", len(x))
axes[0].set_ylabel("observed spread")
for c, l in ((BLUE, "Gemma"), (ORANGE, "Qwen")):
    axes[2].scatter([], [], s=22, c=c, label=l)
axes[2].legend(loc="lower right", handletextpad=0.1, borderaxespad=0)
save(fig, out)
