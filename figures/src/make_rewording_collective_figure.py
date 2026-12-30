"""Draw figures/rewording_collective.png, Gemma-2-2b-it: size of a rewording (a) and of added perturbations on refusal prompts (b), questions
with a known answer (c) and benchmark questions (d), over all tokens, by layer. Reads results/09c_overview_figure/summary.json (refusal) and
results/48b_growth_by_layer/ (summary.json and edits_known.json: known answers; summary_public.json and edits_public.json: benchmarks).

    python figures/src/make_rewording_collective_figure.py /path/to/LLM_instabilities figures/rewording_collective.png
"""
import json

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
load = lambda p: json.load(open(root / "results" / p))
s = load("09c_overview_figure/summary.json")
b = "48b_growth_by_layer/"
known, public, e_known, e_public = (load(b + f) for f in ("summary.json", "summary_public.json", "edits_known.json", "edits_public.json"))
PURPLE, BLUE, TEAL, ORANGE, GREEN, GREY = "#5b4a9e", "#1f77b4", "#c9a227", "#d95f02", "#1baf7a", "0.4"
fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 5.6))
a = axes[0, 0]
for d, name, col in ((s["left"], "refusal", PURPLE), (e_known, "known answers", BLUE), (e_public, "benchmarks", TEAL)):
    lo, med, hi = d["ratio_q25_median_q75"]
    a.fill_between(d["layers"], lo, hi, color=col, alpha=0.14, lw=0)
    a.plot(d["layers"], med, color=col, lw=LW, label=name)
    print(name, "last", round(med[-1], 2))
a.axhline(1, color="0.35", lw=1, ls="--")
a.set(xlabel="layer", ylabel="relative size (start = 1)", ylim=(0, 1.75), xlim=(-1, 25.5), title="(a) rewordings")
a.set_xticks([-1, 5, 10, 15, 20, 25], ["emb.", "5", "10", "15", "20", "25"])
a.set_yticks([0, 0.5, 1, 1.5])
a.legend(loc="upper right", fontsize=9, labelspacing=0.1)
bare(a)
panels = ((axes[0, 1], "(b) added, refusal", s["right"], ("grad_seq", "edit", "incoh_cov")), (axes[1, 0], "(c) added, known answers", known, ("grad", "edit", "cov")),
          (axes[1, 1], "(d) added, benchmarks", public, ("grad", "edit", "cov")))
for ax, title, d, keys in panels:
    for k, name, col, ls in zip(keys, ("along the gradient", "along a real rewording", "random"), (ORANGE, GREEN, GREY), ("-", "-", "--")):
        lo, med, hi = d["rgain_seq_q25_median_q75"][k]
        ax.fill_between(d["layers"], lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(d["layers"], med, color=col, ls=ls, lw=LW, label=name)
        print(title, name, "largest", round(max(med), 2), "last", round(med[-1], 2))
    ax.axhline(1, color="0.35", lw=1, ls="--")
    ax.set(yscale="log", ylim=(0.08, 14), xlim=(6, 25.5), xlabel="layer", title=title)
    ax.set_xticks([6, 10, 15, 20, 25])
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.minorticks_off()
    bare(ax)
axes[1, 0].set_ylabel("relative size (start = 1)")
fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=9)
save(fig, out)
