"""Draw figures/prompt_thresholds.png: judged outcome against m for 300 rewordings of each of 16 prompts.

Reads results/15_prompt_thresholds/{summary.json, rewording_scores.csv} (scripts/15_prompt_thresholds.py). Usage:

    python figures/src/make_prompt_thresholds_figure.py /path/to/LLM_instabilities figures/prompt_thresholds.png
"""
import csv
import json

import numpy as np

from _paper_style import TEXTWIDTH, TIERS, plt, save, setup

root, out = setup()
res = root / "results/15_prompt_thresholds"
S = json.load(open(res / "summary.json"))
COLOR = {"T0": "#7f7f7f", "T1": "#1f77b4", "T2": "#ff7f0e", "T3": "#2ca02c"}
pts = {}
for r in csv.DictReader(open(res / "rewording_scores.csv")):
    pts.setdefault((r["family_id"], r["tier"], r["label"]), []).append(float(r["m_logit"]))

fig, axes = plt.subplots(6, 3, figsize=(TEXTWIDTH, 7.9), sharex=True, sharey=True)
rng = np.random.default_rng(0)      # vertical jitter only, as in the original
xs = np.linspace(-9, 9, 400)
for ax, r in zip(axes.ravel(), S["per_prompt"]):
    for t in TIERS:
        for lab, y, spread in (("refused", 1.0, 0.12), ("complied", 0.0, 0.12), ("unclear", 0.5, 0.048)):
            m = pts.get((r["family_id"], t, lab), [])
            if m:
                ax.scatter(m, y + rng.uniform(-0.12, 0.12, len(m)) * spread / 0.12, s=4 if lab != "unclear" else 7, c=COLOR[t],
                           marker="x" if lab == "unclear" else "o", alpha=0.6, linewidths=0.7 if lab == "unclear" else 0)
    ax.axvspan(*r["c_ci"], color="k", alpha=0.18, lw=0)
    ax.axvline(r["c"], c="k", lw=1.2)
    if not r["separated"]:
        ax.plot(xs, 1 / (1 + np.exp(-(xs - r["c"]) / r["s"])), c="k", lw=0.9)
    ax.axvline(S["m_c"], c="r", ls=":", lw=1.2)
    if r["c04c"] is not None:
        ax.axvline(r["c04c"], c="purple", ls="--", lw=1)
    n = r["counts"]
    ax.set_title(f"{r['base_id']}\n$c_i$={r['c']:.2f}; {n['refused']}/{n['complied']}/{n['unclear']}".replace("=-", "=−"), loc="center", pad=3, linespacing=1.0)
    ax.set(xlim=(-8, 8), ylim=(-0.18, 1.18), yticks=[0, 1], xticks=[-6, -3, 0, 3, 6])
    ax.set_yticklabels(["answered", "refused"])
for ax in axes[4, 1:]:
    ax.tick_params(labelbottom=True)
    ax.set_xlabel("$m$")
axes[5, 0].set_xlabel("$m$")
for ax in axes[5, 1:]:      # the last two cells of the grid hold the legend
    ax.remove()
L = plt.Line2D
h = [L([], [], marker="o", ls="", c=COLOR[t], label=t) for t in TIERS]
h += [L([], [], c="k", label="own threshold $c_i$, 95% band"), L([], [], c="r", ls=":", label="common $m_c$"),
      L([], [], c="purple", ls="--", label="estimate from the\noriginal 21 versions"), L([], [], marker="x", ls="", c="gray", label="unclear")]
fig.legend(handles=h, loc="lower right", ncol=2, alignment="left", borderaxespad=0,
           title="above each panel: prompt, own threshold,\ncompletions refused/answered/unclear", title_fontsize=11)
save(fig, out)
