"""Draw figures/rewording_growth.png: does the difference between two wordings grow through the layers?

Left: relative size of the difference over the whole prompt, last layer over embedding, for trained and untrained
models (results/18_scale, 29_size_ladder, 33_null_models of the analysis project). Right: the relative size at the
last token of Gemma-2-2b-it by layer and kind of rewording (results/32_growth_literature/part_b.json). Usage:

    python figures/src/make_rewording_growth_figure.py /path/to/LLM_instabilities figures/rewording_growth.png
"""
import json

import numpy as np

from _paper_style import LW, SMALL, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
res = root / "results"
BLUE, ORANGE = "#1f77b4", "#d95f02"

null = json.load(open(res / "33_null_models" / "summary.json"))["architectures"]
damp = json.load(open(res / "29_size_ladder" / "compare.json"))["trends"]["damping"]
nine = json.load(open(res / "18_scale" / "9b" / "measure.json"))["part_a"]["ratio_to_layer_minus1_median_by_layer"][-1]


def arm(key, name):
    r = null[key]["chat"]["r"][name]
    return r["r"], r["ci"]


rows = [("chat", None, None, None), ("Gemma 2B", *arm("2b", "chat"), BLUE), ("Gemma 9B", nine, None, BLUE)]
rows += [(f"Qwen {s[4:].upper()}", v, ci, ORANGE) for s, v, ci in zip(damp["sizes"], damp["values"], damp["value_ci"])]
rows += [("base", None, None, None)]
rows += [(n, *arm(k, "base"), c) for n, k, c in (("Gemma 2B", "2b", BLUE), ("Qwen 1.5B", "qwen1.5b", ORANGE), ("Qwen 7B", "qwen7b", ORANGE))]
rows += [("untrained", None, None, None)]
rows += [(n, *arm(k, "init"), c) for n, k, c in (("Gemma 2B", "2b", BLUE), ("Qwen 1.5B", "qwen1.5b", ORANGE), ("Qwen 7B", "qwen7b", ORANGE))]

fig, (ax, ax_l) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 4.3), width_ratios=(1.25, 1))
for y, (name, v, ci, colour) in enumerate(rows):
    if v is None:
        continue
    if ci:
        ax.plot(ci, [y, y], color=colour, lw=LW)
    ax.plot(v, y, "o", color=colour, ms=5.5)
ax.axvline(1, color="0.35", lw=LW, ls="--")
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
for label, r in zip(ax.get_yticklabels(), rows):
    if r[1] is None:
        label.set_fontweight("bold")
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xscale("log")
ax.set_xticks([0.4, 0.6, 1, 2], ["0.4", "0.6", "1", "2"])
ax.minorticks_off()
ax.set_xlabel("last layer / embedding")
ax.set_title("(a) whole prompt")
bare(ax)
ax.tick_params(axis="y", length=0)

last = json.load(open(res / "32_growth_literature" / "part_b.json"))["gemma2b_it"]["liu_chu"]
names = {"T0": "punctuation", "T1": "one or two words", "T2": "rephrasing", "T3": "register"}
shade = {"T0": "#8fbfe0", "T1": "#4a94cb", "T2": "#0d3552", "T3": "#1b6699"}
for t, name in names.items():
    y = 100 * np.array(last[t]["median_rel_d_by_layer"])
    x = np.arange(len(y))
    ax_l.plot(x, y, color=shade[t], label=name)
    print(t, "last token, layer 0 and last: %.3f %.3f" % (y[0] / 100, y[-1] / 100), "layers", len(y))
ax_l.set_xlabel("layer")
ax_l.set_ylabel("difference / state (%)")
ax_l.set_title("(b) last token")
ax_l.set_ylim(0, 41)
ax_l.legend(loc="upper left", fontsize=SMALL)
bare(ax_l)
for r in rows:
    print(r[0], r[1], r[2])
save(fig, out)
