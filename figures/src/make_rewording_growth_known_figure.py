"""Draw figures/rewording_growth_known.png: Figure 1 of the report for known answers in place of refusal prompts.

Left: relative size of the difference over the whole prompt at the last layer over that at the embedding, for the three small edits of
a known-answer question in the eight chat models and in base and untrained copies of three (results/59_growth_from_embedding of the
analysis project), with Gaussian noise put in at the embedding where the real edit is (results/58_without_pushback, Part C). Middle and right: the relative size of the difference between two wordings of a question in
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

grow = json.load(open(res / "59_growth_from_embedding" / "summary.json"))
push = json.load(open(res / "58_without_pushback" / "summary.json"))["models"]
NAMES = [("2b", "Gemma 2B", BLUE), ("9b", "Gemma 9B", BLUE)] + [(f"qwen{s}", f"Qwen {s.upper()}", ORANGE) for s in ("0.5b", "1.5b", "3b", "7b", "14b", "32b")]
THREE = [NAMES[0], NAMES[3], NAMES[5]]


def noise(key, kind, which="K"):
    """Last layer over embedding for noise put in at the embedding where a real edit is (WP58, Part C; from the median curve by block)."""
    size = push[key]["C"][which]["by_block"][kind]["size"]
    return size[-1] / size[0]


rows = [("chat", None, None, None, None)]
rows += [(n, grow["chat"][k]["K"]["r"], grow["chat"][k]["K"]["ci"], c, k) for k, n, c in NAMES]
for label, arm in (("base", "base"), ("untrained", "init")):
    rows += [(label, None, None, None, None)]
    rows += [(n, grow["architectures"][k]["chat"][arm]["K"]["r"], grow["architectures"][k]["chat"][arm]["K"]["ci"], c, None) for k, n, c in THREE]

fig, (ax, ax_l, ax_p) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 3.7), width_ratios=(0.8, 1, 1))
first = True
for y, (name, v, ci, colour, key) in enumerate(rows):
    if v is None:
        continue
    if key:
        for kind, marker, ms in (("gauss_iso", "x", 5), ("gauss_cov", "+", 6.5)):
            ax.plot(noise(key, kind), y, marker, color="0.45", ms=ms, mew=1.1, label={"gauss_iso": "noise", "gauss_cov": "noise, shaped"}[kind] if first else None)
        print(name, "edit", round(v, 2), "iso", round(noise(key, "gauss_iso"), 2), "cov", round(noise(key, "gauss_cov"), 2))
    ax.plot(ci, [y, y], color=colour, lw=LW)
    ax.plot(v, y, "o", color=colour, ms=5.5, label="small edit" if first else None)
    first = False
ax.axvline(1, color="0.35", lw=LW, ls="--")
ax.set_yticks(range(len(rows)), [r[0] for r in rows])
for label, r in zip(ax.get_yticklabels(), rows):
    if r[1] is None:
        label.set_fontweight("bold")
ax.set_ylim(len(rows) - 0.5, -0.5)
ax.set_xscale("log")
ax.set_xticks([0.1, 0.3, 1, 2], ["0.1", "0.3", "1", "2"])
ax.minorticks_off()
ax.set_xlabel("last layer /\nembedding")
ax.set_title("(a) whole prompt")
ax.legend(loc="lower left", fontsize=7, frameon=False, labelspacing=0.1, handlelength=1.0, borderaxespad=0.0, handletextpad=0.3)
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

# random noise at the embedding of the original wording, of the real difference's size (check 32g, Gemma 2B): for the small edit on the tokens it changes,
# for the rephrasing on every token of the user's text with the same average length; isotropic draws, median over prompts
from matplotlib.lines import Line2D
emb_noise = json.load(open(res / "32g_embedding_noise" / "summary.json"))["sets"]['K']["curves"]
NOISE_LS = (0, (4, 1.2, 1, 1.2, 1, 1.2))
for key, col in (("edit|changed|iso", shade["edit"]), ("second|all|iso", shade["second"])):
    c = emb_noise[key]
    x = np.arange(len(c["last"]["median"])) - 1
    ax_l.plot(x[1:], 100 * np.array(c["last"]["median"])[1:], color=col, ls=NOISE_LS, lw=0.9)
    ax_p.plot(x, 100 * np.array(c["average"]["median"]), color=col, ls=NOISE_LS, lw=0.9)
ax_l.legend(handles=[Line2D([], [], color="0.3", ls=NOISE_LS, lw=0.9, label="random noise at the\nembedding, same size")], loc="lower right", fontsize=7, frameon=False, handlelength=2.2, borderaxespad=0.2)
save(fig, out)
