"""Draw figures/collective.png: size of a rewording and of added perturbations over all tokens.

Reads results/09c_overview_figure/summary.json, the plotted quartiles stored by scripts/09c_overview_figure.py. Usage:

    python figures/src/make_collective_figure.py /path/to/LLM_instabilities figures/collective.png
"""
import json

from _paper_style import TEXTWIDTH, THIN, bare, plt, save, setup

root, out = setup()
s = json.load(open(root / "results/09c_overview_figure/summary.json"))
left, right = s["left"], s["right"]
BLUE, GREEN, REF = "#2a78d6", "#1baf7a", "0.45"

fig, (a, b) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 5.2))
x, (lo, med, hi) = left["layers"], left["ratio_q25_median_q75"]
a.axhline(1, color=REF, lw=THIN)
a.fill_between(x, lo, hi, color=GREEN, alpha=0.2, lw=0)
a.plot(x, med, color=GREEN)
a.set_ylim(0, 1.4)
a.set_xlim(-1, 25.5)
a.set_xticks([-1, 5, 10, 15, 20, 25], ["emb.", "5", "10", "15", "20", "25"])
a.set_xlabel("layer")
a.set_ylabel("relative difference\nover all tokens (start = 1)")
a.set_title(f"Two wordings of one request\n(punctuation or one word\nchanged; {left['n_pairs']} pairs)")
a.annotate(f"{med[-1]:.2f} at the last layer", (25, med[-1]), xytext=(7.5, 0.1), arrowprops=dict(arrowstyle="-", color=REF, lw=THIN))

b.axhline(1, color=REF, lw=THIN)
SERIES = [("grad_seq", "gradient, all of the user's tokens", BLUE, "-"), ("grad_single", "gradient, one token", BLUE, "--"),
          ("edit", "direction of a real rewording", GREEN, "-"), ("coh_cov", "random, same direction at every token", "#3f4650", "-"),
          ("incoh_cov", "random, independent at every token", "#6b737f", "--"), ("single_cov_best", "random, one token", "#8a919c", ":")]
Ls = right["layers"]
handles = []
for t, label, col, ls in SERIES:
    lo, med, hi = right["rgain_seq_q25_median_q75"][t]
    if t in ("grad_seq", "edit"):
        b.fill_between(Ls, lo, hi, color=col, alpha=0.18, lw=0)
    handles += b.plot(Ls, med, color=col, ls=ls, label=label)
b.set_yscale("log")
b.set_ylim(0.08, 12)
b.set_yticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
b.set_xlim(right["src_layer"], 25.5)
b.set_xticks([6, 10, 15, 20, 25])
b.set_xlabel("layer")
b.set_ylabel("relative size\nover all tokens (start = 1)")
b.set_title(f"Perturbations added to the\nuser's tokens at layer {right['src_layer']}\n({100 * right['eps_seq']:g}% of the state;\n{right['n_bases']} prompts)")
a.tick_params(axis="x", pad=5)      # "emb." clear of the 0.0 of the vertical axis
for ax in (a, b):
    bare(ax, grid=False)
    ax.grid(axis="y")
fig.legend(handles=handles, loc="outside lower center", title="right panel:", title_fontsize=11, alignment="left")
save(fig, out)
