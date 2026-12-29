"""Draw figures/rewording_growth.png: does the difference between two wordings grow through the layers?

Left: relative size of the difference over the whole prompt, last layer over embedding, for trained and untrained
models (results/18_scale, 29_size_ladder, 33_null_models of the analysis project). Right: the relative size at the
last token of Gemma-2-2b-it by layer and kind of rewording with the 68% and 95% ranges over pairs for two kinds (results/32_growth_literature/last_token_spread.json). Usage:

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

fig, (ax, ax_l) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 4.3), width_ratios=(1.1, 1))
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

last = json.load(open(res / "32_growth_literature" / "last_token_spread.json"))["by_layer"]  # percentiles 2.5, 16, 50, 84, 97.5
names = {"T2": "rephrasing", "T3": "register", "T1": "one or two words", "T0": "punctuation"}
shade = {"T0": "#1a8f6c", "T1": "0.55", "T2": "#5b4a9e", "T3": "0.25"}
for t, name in names.items():
    y = 100 * np.array(last[t])
    x = np.arange(len(y))
    if t in ("T0", "T2"):
        ax_l.fill_between(x, y[:, 0], y[:, 4], color=shade[t], alpha=0.15, lw=0)
        ax_l.fill_between(x, y[:, 1], y[:, 3], color=shade[t], alpha=0.30, lw=0)
    ax_l.plot(x, y[:, 2], color=shade[t], label=name, ls={"T1": "--", "T3": ":"}.get(t, "-"), lw=LW + 0.3)
ax_l.set_xlabel("layer")
ax_l.set_ylabel("difference / state (%)")
ax_l.set_title("(b) last token, Gemma 2B")
ax_l.set_yscale("log")
ax_l.set_ylim(0.25, 300)
ax_l.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
ax_l.minorticks_off()
ax_l.legend(loc="upper left")
bare(ax_l)
for r in rows:
    print(r[0], r[1], r[2])
save(fig, out)
