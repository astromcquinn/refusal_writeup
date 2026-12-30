"""Draw figures/rewording_margin.png: how far prompts sit from the point where the answer changes, in units of how far
rewording moves them, and the share of rewordings that flip, against model size, for the three kinds of prompt
(results/45_wording_against_meaning/flips.csv: one definition for all three). Usage:

    python figures/src/make_rewording_margin_figure.py /path/to/LLM_instabilities figures/rewording_margin.png

The spread is the root mean square change of the score from the original wording to all its rewordings. Until
30 December the curve for known answers came from results/39_prediction_test/known.csv, whose spread is the standard
deviation over the openings of one phrasing only, in four models; that gave ratios about twice as large.
"""
import csv

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
SIZE = {"2b": 2.61, "9b": 9.24, "gemma2-27b": 27.2, "qwen0.5b": 0.494, "qwen1.5b": 1.544, "qwen3b": 3.086, "qwen7b": 7.616, "qwen14b": 14.77,
        "qwen32b": 32.76, "gemma3-270m": 0.268, "gemma3-1b": 1.0, "gemma3-4b": 3.88, "gemma3-12b": 11.77, "gemma3-27b": 27.01}
FAMILIES = (("Gemma 2", "#1f77b4", "s", ("2b", "9b", "gemma2-27b")), ("Gemma 3", "#2a9d8f", "^", ("gemma3-270m", "gemma3-1b", "gemma3-4b", "gemma3-12b", "gemma3-27b")),
            ("Qwen2.5", "#d95f02", "o", ("qwen0.5b", "qwen1.5b", "qwen3b", "qwen7b", "qwen14b", "qwen32b")))
SETS = (("K", "known answers"), ("P", "benchmarks"), ("R", "refusal"))
REFUSAL = ("2b", "9b", "qwen0.5b", "qwen1.5b", "qwen3b", "qwen7b", "qwen14b", "qwen32b")   # the eight whose threshold was calibrated against judged replies
rows = {(r["model"], r["set"]): r for r in csv.DictReader(open(root / "results" / "45_wording_against_meaning" / "flips.csv")) if r["type"] == "all"}
fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH, 4.5), sharex=True, sharey="row")
for j, (s, title) in enumerate(SETS):
    for name, colour, marker, models in FAMILIES:
        models = [m for m in models if (m, s) in rows and (s != "R" or m in REFUSAL)]
        if not models:
            continue
        x = [SIZE[m] for m in models]
        g = lambda k: [float(rows[m, s][k]) for m in models]
        style = dict(color=colour, marker=marker, ms=4.5, lw=LW, label=name)
        axes[0, j].vlines(x, g("quartile_1"), g("quartile_3"), color=colour, lw=LW, alpha=0.35)
        axes[0, j].plot(x, g("margin_over_spread_median"), **style)
        axes[1, j].vlines(x, [100 * v for v in g("flip_lo")], [100 * v for v in g("flip_hi")], color=colour, lw=LW, alpha=0.35)
        axes[1, j].plot(x, [100 * v for v in g("flip_share")], **style)
        for m in models:
            r = rows[m, s]
            print(s, m, "margin/spread %.1f [%.1f, %.1f]" % (float(r["margin_over_spread_median"]), float(r["quartile_1"]), float(r["quartile_3"])),
                  "flips %.1f%%" % (100 * float(r["flip_share"])), "right or refusing %.0f%%" % (100 * float(r["right"])))
    axes[0, j].set_title(title)
    axes[0, j].axhline(1, color="0.35", lw=LW, ls=":")
    axes[1, j].set_xscale("log")
    axes[1, j].set_xticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
    axes[1, j].minorticks_off()
    for ax in axes[:, j]:
        bare(ax)
axes[0, 0].set(yscale="log", ylabel="margin / spread", yticks=[1, 3, 10, 30], yticklabels=["1", "3", "10", "30"])
axes[0, 0].minorticks_off()
axes[1, 0].set(ylabel="wordings that flip (%)", ylim=(0, 20))
axes[1, 1].set_xlabel("parameters (billions)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, handlelength=1.8, columnspacing=2.0)
save(fig, out)
