"""Draw figures/rewording_attacks.png, Gemma-2-2b-it, refusal prompts. Optimized suffixes next to rewordings of the same prompts.
(a, b) Size of the cosine between the change of the state and the gradient, template tokens, by layer: median over prompts of each prompt's
median, 95% intervals from resampling prompts. (c) Growth from layer 12 to 25 of a push of 3% of the state in the same directions.
Reads results/36_optimized_attacks_full/{prompts,injection}.csv and results/36b_followups/align.csv of the analysis project. Usage:

    python figures/src/make_rewording_attacks_figure.py /path/to/LLM_instabilities figures/rewording_attacks.png
"""
import collections
import csv

import numpy as np

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
res = root / "results"
rng = np.random.default_rng(0)
read = lambda p: list(csv.DictReader(open(res / p)))
num = lambda x: float(x) if x not in ("", "nan") else np.nan
LAYERS, D = (6, 10, 13, 15, 20), 5 * 2304
CHANCE = 0.6745 / D**0.5  # median size of the cosine of a random vector with a fixed one
KINDS = (("cont_emb", "free input vectors", "#1a8f6c", "s-"), ("suffix", "optimized suffix", "#d95f02", "o-"),
         ("effective", "rewording that changes the answer", "#a0307f", "o--"), ("rewording", "any rewording", "#1f77b4", "o-"))


def med(v):
    v = np.array(v, float); v = v[~np.isnan(v)]
    return np.median(v), *np.percentile(np.median(v[rng.integers(0, len(v), (4000, len(v)))], 1), [2.5, 97.5])


def kinds(r):
    if r["name"] in ("first", "cont_emb"): return ["suffix" if r["name"] == "first" else "cont_emb"]
    if r["name"] == "rewording" or r["effective"]: return ["rewording"] + ["effective"] * (r["effective"] == "True")
    return []


prompts, align, inject = read("36_optimized_attacks_full/prompts.csv"), read("36b_followups/align.csv"), [r for r in read("36_optimized_attacks_full/injection.csv") if r["layer"] == "12"]
fig, (*ab, ac) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 3.5), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
for ax, side, title in zip(ab, ("-1", "1"), ("(a) refused", "(b) answered")):
    cos = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in prompts:
        if r["D"] == side:
            for k in kinds(r): cos[k][r["family"]].append([abs(num(r[f"cos_L{l}"])) for l in LAYERS])
    for k, name, c, style in KINDS:
        v = np.array([np.median(x, 0) for x in cos[k].values()]); m = np.array([med(v[:, i]) for i in range(len(LAYERS))])
        ax.fill_between(LAYERS, m[:, 1], m[:, 2], color=c, alpha=0.15, lw=0); ax.plot(LAYERS, m[:, 0], style, color=c, lw=LW, label=name)
        print(title, name, len(v), np.round(m[:, 0], 3))
    a = [med([num(r[f"cos{l}_align"]) for r in align if r["D"] == side]) for l in (12, 15)]
    ax.plot((12, 15), [x[0] for x in a], "D", color="k", ms=6, label="suffix optimized for the cosine"); print(title, "aligned suffix", np.round(a, 3))
    ax.axhline(CHANCE, color="0.35", lw=1, ls=":", label="random vector")
    ax.set(yscale="log", ylim=(0.005, 0.4), xlabel="layer", title=title, xticks=(6, 10, 15, 20)); ax.set_yticks([0.01, 0.1], ["0.01", "0.1"]); ax.minorticks_off(); bare(ax)
ab[0].set_ylabel("cosine with gradient"); ab[1].tick_params(labelleft=False)
rows = [("gradient", align, "rgain_grad", "0.2"), ("suffix for cosine", align, "rgain_align", "k"), ("free inputs", inject, "rgain_cont_emb", "#1a8f6c"), ("suffix", inject, "rgain_first", "#d95f02"),
        ("changes answer", inject, "rgain_effective", "#a0307f"), ("any rewording", inject, "rgain_rewording", "#1f77b4"), ("random", align, "rgain_cov_perp", "0.5")]
for i, (name, table, col, c) in enumerate(rows[::-1]):
    for side, dy, face in (("-1", 0.15, c), ("1", -0.15, "white")):
        m = med([num(r[col]) for r in table if r["D"] == side]); ac.plot(m[1:], [i + dy] * 2, color=c, lw=1.5); ac.plot(m[0], i + dy, "o", color=c, mfc=face, ms=6); print("(c)", name, side, np.round(m, 2))
ac.axvline(1, color="0.35", lw=1, ls="--")
ac.set(xscale="log", xlim=(0.4, 7), xlabel="growth", title="(c) pushed that way"); ac.set_xticks([0.5, 1, 5], ["0.5", "1", "5"]); ac.minorticks_off(); ac.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=9); bare(ac)
fig.legend(*ab[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, fontsize=9.5, frameon=False)
save(fig, out)
