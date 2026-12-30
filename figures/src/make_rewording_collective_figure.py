"""Draw figures/rewording_collective.png. Top: Gemma-2-2b-it, bottom: Qwen2.5-32B-Instruct. First column: size of a small edit; the others:
size of added perturbations on refusal prompts, questions with a known answer and benchmark questions; over all tokens, by layer. Reads
results/09c_overview_figure/summary.json, results/48b_growth_by_layer/ (Gemma) and results/48e_curves_by_layer/qwen32b.json (Qwen).

    python figures/src/make_rewording_collective_figure.py /path/to/LLM_instabilities figures/rewording_collective.png
"""
import json

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
load = lambda p: json.load(open(root / "results" / p))
s, b = load("09c_overview_figure/summary.json"), "48b_growth_by_layer/"
q = load("48e_curves_by_layer/qwen32b.json")["sets"]
models = (("Gemma 2B", (s["left"], load(b + "edits_known.json"), load(b + "edits_public.json")), (s["right"], load(b + "summary.json"), load(b + "summary_public.json")), (0, 10, 20)),
          ("Qwen 32B", tuple(q[k]["edits"] for k in "RKP"), tuple(q[k] for k in "RKP"), (0, 30, 60)))
PURPLE, BLUE, GOLD, ORANGE, GREEN, GREY = "#5b4a9e", "#1f77b4", "#c9a227", "#d95f02", "#1baf7a", "0.4"
KIND = (("refusal", PURPLE), ("known answers", BLUE), ("benchmarks", GOLD))
fig, axes = plt.subplots(2, 4, figsize=(TEXTWIDTH, 4.7), width_ratios=(1.25, 1, 1, 1))
for r, (model, edits, pushes, ticks) in enumerate(models):
    a = axes[r, 0]
    for d, (name, col) in zip(edits, KIND):
        lo, med, hi = d["ratio_q25_median_q75"]
        a.fill_between(d["layers"], lo, hi, color=col, alpha=0.12, lw=0)
        a.plot(d["layers"], med, color=col, lw=LW, label=name)
        print(model, name, "one before last", round(med[-2], 2), "last", round(med[-1], 2))
    a.axhline(1, color="0.35", lw=1, ls="--")
    a.set(ylabel=f"{model}\nrelative size", ylim=(0, 1.75), xticks=ticks, yticks=[0, 0.5, 1, 1.5])
    bare(a)
    for ax, d, (name, _) in zip(axes[r, 1:], pushes, KIND):
        for ks, col, ls, lab in ((("grad", "grad_seq"), ORANGE, "-", "along the gradient"), (("edit",), GREEN, "-", "along a real rewording"), (("cov", "incoh_cov"), GREY, "--", "random")):
            x = d["rgain_seq_q25_median_q75"]
            lo, med, hi = x[next(k for k in ks if k in x)]
            ax.fill_between(d["layers"], lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(d["layers"], med, color=col, ls=ls, lw=LW, label=lab)
            print(model, name, lab, "largest", round(max(med), 2), "one before last", round(med[-2], 2), "last", round(med[-1], 2))
        ax.axhline(1, color="0.35", lw=1, ls="--")
        ax.set(yscale="log", ylim=(0.08, 14), xticks=ticks[1:])
        ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"] if ax is axes[r, 1] else [])
        ax.minorticks_off()
        bare(ax)
for ax, t in zip(axes[0], ("(a) rewordings", "(b) refusal", "(c) known", "(d) benchmarks")):
    ax.set_title(t)
for ax in axes[1]:
    ax.set_xlabel("layer")
(h1, l1), (h2, l2) = axes[0, 0].get_legend_handles_labels(), axes[0, 1].get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc="outside lower center", ncols=2, fontsize=9.5)
save(fig, out)
