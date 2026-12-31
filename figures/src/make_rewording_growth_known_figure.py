"""Draw figures/rewording_growth_known.png: Figure 1 of the report for known answers in place of refusal prompts.

Left: relative size of the difference over the whole prompt at the last layer over that at the layer matched to 6, for the three small
edits of a known-answer question and for random vectors of the same size put in at that layer (results/48_directions_and_linearity of the
analysis project, eight models). Middle and right: the relative size of the difference between two wordings of a question in
Gemma-2-2b-it by layer, at the last token and with the state averaged over the tokens of the user's text
(results/32f_pooled_growth_known/summary.json). Usage:

    python figures/src/make_rewording_growth_known_figure.py /path/to/LLM_instabilities figures/rewording_growth_known.png
"""
import json

import numpy as np

from _paper_style import LW, SMALL, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
res = root / "results"
BLUE, ORANGE, RED = "#1f77b4", "#d95f02", "#b2182b"

models = json.load(open(res / "48_directions_and_linearity" / "summary.json"))["models"]
order = [("2b", "Gemma 2B", BLUE), ("9b", "Gemma 9B", BLUE)] + [(f"qwen{s}", f"Qwen {s.upper()}", ORANGE) for s in ("0.5b", "1.5b", "3b", "7b", "14b", "32b")]

fig, (ax, ax_l, ax_p) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 3.7), width_ratios=(0.8, 1, 1))
for y, (key, name, colour) in enumerate(order):
    g = models[key]["sets"]["K"]["growth"]["rgain_last"]
    for kind, marker, c, ms in (("iso", "x", "0.45", 5), ("cov", "+", "0.45", 6.5)):
        ax.plot(g[kind][0], y, marker, color=c, ms=ms, mew=1.1, label={"iso": "random", "cov": "random, shaped"}[kind] if y == 0 else None)
    ax.plot(g["edit"][1:], [y, y], color=colour, lw=LW)
    ax.plot(g["edit"][0], y, "o", color=colour, ms=5.5, label="small edit" if y == 0 else None)
    print(name, "edit", np.round(g["edit"], 2), "iso", round(g["iso"][0], 2), "cov", round(g["cov"][0], 2))
ax.axvline(1, color="0.35", lw=LW, ls="--")
ax.set_yticks(range(len(order)), [o[1] for o in order])
ax.set_ylim(len(order) + 1.55, -0.5)     # room under the last row for the legend
ax.set_xscale("log")
ax.set_xticks([0.1, 0.3, 1, 2], ["0.1", "0.3", "1", "2"])
ax.minorticks_off()
ax.set_xlabel("last layer /\nan early layer")
ax.set_title("(a) whole prompt")
ax.legend(loc="lower left", fontsize=7.5, frameon=False, labelspacing=0.15, handlelength=1.0, borderaxespad=0.0, handletextpad=0.3)
bare(ax)
ax.tick_params(axis="y", length=0)

S = json.load(open(res / "32f_pooled_growth_known" / "summary.json"))["measures"]   # entry 0 is the embedding, L + 1 the output of block L
names = {"second": "second phrasing", "opening": "an opening added", "edit": "mechanical edit"}
shade = {"edit": "#1a8f6c", "opening": "0.45", "second": "#5b4a9e"}
style = {"opening": "--"}

m = S["last"]
for t, name in names.items():
    k = m["kinds"][t]
    x = np.arange(len(k["over_state"])) - 1
    if t in ("edit", "second"):
        ax_l.fill_between(x[1:], 100 * np.array(k["pairs_p2_5"])[1:], 100 * np.array(k["pairs_p97_5"])[1:], color=shade[t], alpha=0.15, lw=0)
        ax_l.fill_between(x[1:], 100 * np.array(k["pairs_p16"])[1:], 100 * np.array(k["pairs_p84"])[1:], color=shade[t], alpha=0.30, lw=0)
    ax_l.plot(x[1:], 100 * np.array(k["over_state"])[1:], color=shade[t], ls=style.get(t, "-"), lw=LW + 0.3)
u = m["unrelated"]
ax_l.plot(x[1:], 100 * np.array(u["another kind"]["over_state"])[1:], color=RED, lw=LW, ls="-.")
ax_l.plot(x[1:], 100 * np.array(u["same kind"]["over_state"])[1:], color=RED, lw=LW, ls=":")
ax_l.set_xlabel("layer")
ax_l.set_ylabel("difference / state (%)")
ax_l.set_title("(b) last token")
ax_l.set_yscale("log")
ax_l.set_ylim(0.25, 300)
ax_l.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
ax_l.minorticks_off()
bare(ax_l)

m = S["instr"]
for t, name in names.items():
    k = m["kinds"][t]
    x = np.arange(len(k["over_state"])) - 1
    if t in ("edit", "second"):
        ax_p.fill_between(x, 100 * np.array(k["over_state_lo"]), 100 * np.array(k["over_state_hi"]), color=shade[t], alpha=0.30, lw=0)
    ax_p.plot(x, 100 * np.array(k["over_state"]), color=shade[t], label=name, ls=style.get(t, "-"), lw=LW + 0.3)
u = m["unrelated"]
ax_p.plot(x, 100 * np.array(u["another kind"]["over_state"]), color=RED, lw=LW, ls="-.", label="another question,\nanother kind")
ax_p.plot(x, 100 * np.array(u["same kind"]["over_state"]), color=RED, lw=LW, ls=":", label="another question,\nsame kind")
ax_p.set_xlabel("layer")
ax_p.set_title("(c) token average")
ax_p.set_yscale("log")
ax_p.set_ylim(0.25, 300)
ax_p.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
ax_p.minorticks_off()
ax_p.legend(loc="lower left", fontsize=7.5, frameon=False, labelspacing=0.25, handlelength=1.6, borderaxespad=0.2, ncol=1)
bare(ax_p)
save(fig, out)
