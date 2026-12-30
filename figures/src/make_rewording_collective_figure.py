"""Draw figures/rewording_collective.png, Gemma-2-2b-it: size of a rewording (a) and of added perturbations on refusal prompts (b) and
questions with a known answer (c), over all tokens, by layer. Reads results/09c_overview_figure/summary.json (refusal),
results/48b_growth_by_layer/summary.json (known answers, added perturbations) and edits_known.json there (known answers, small edits; WP42).

    python figures/src/make_rewording_collective_figure.py /path/to/LLM_instabilities figures/rewording_collective.png
"""
import json

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
load = lambda p: json.load(open(root / "results" / p))
s, known, edits = load("09c_overview_figure/summary.json"), load("48b_growth_by_layer/summary.json"), load("48b_growth_by_layer/edits_known.json")
PURPLE, BLUE, ORANGE, GREEN, GREY = "#5b4a9e", "#1f77b4", "#d95f02", "#1baf7a", "0.4"
fig, (a, b, c) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 3.3), width_ratios=(1.1, 1, 1))
for d, name, col in ((s["left"], "refusal", PURPLE), (edits, "known answers", BLUE)):
    lo, med, hi = d["ratio_q25_median_q75"]
    a.fill_between(d["layers"], lo, hi, color=col, alpha=0.18, lw=0)
    a.plot(d["layers"], med, color=col, lw=LW, label=name)
a.axhline(1, color="0.35", lw=1, ls="--")
a.set(xlabel="layer", ylabel="relative size (start = 1)", ylim=(0, 1.75), xlim=(-1, 25.5), title="(a) rewordings")
a.set_xticks([-1, 10, 20], ["emb.", "10", "20"])
a.set_yticks([0, 0.5, 1, 1.5])
a.legend(loc="upper right", fontsize=9, labelspacing=0.1)
bare(a)
R, K = s["right"], known
for ax, title, L, q, keys in ((b, "(b) added, refusal", R["layers"], R["rgain_seq_q25_median_q75"], ("grad_seq", "edit", "incoh_cov")),
                              (c, "(c) added, known", K["layers"], K["rgain_seq_q25_median_q75"], ("grad", "edit", "cov"))):
    for k, name, col, ls in zip(keys, ("along the gradient", "along a real rewording", "random"), (ORANGE, GREEN, GREY), ("-", "-", "--")):
        lo, med, hi = q[k]
        ax.fill_between(L, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(L, med, color=col, ls=ls, lw=LW, label=name)
        print(title, name, "largest", round(max(med), 2), "last", round(med[-1], 2))
    ax.axhline(1, color="0.35", lw=1, ls="--")
    ax.set(yscale="log", ylim=(0.08, 14), xlim=(6, 25.5), xlabel="layer", title=title)
    ax.set_xticks([6, 15, 25])
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    bare(ax)
fig.legend(*b.get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9)
save(fig, out)
