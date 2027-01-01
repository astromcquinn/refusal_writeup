"""Draw figures/rewording_growth.png: does the difference between two wordings grow through the layers?

Left: relative size of the difference over the whole prompt, last layer over embedding, for trained and untrained
models (results/18_scale, 29_size_ladder, 33_null_models of the analysis project). Right: the relative size at the
last token of Gemma-2-2b-it by layer and kind of rewording with the 68% and 95% ranges over pairs for two kinds (results/32_growth_literature/last_token_spread.json), and the same
kinds with the state averaged over the tokens of the user's text first (results/32e_pooled_growth/summary.json). Usage:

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
push = json.load(open(res / "58_without_pushback" / "summary.json"))["models"]   # Part C: noise at the embedding where a real edit is
KEYS = {"Gemma 2B": "2b", "Gemma 9B": "9b", **{f"Qwen {x.upper()}": f"qwen{x}" for x in ("0.5b", "1.5b", "3b", "7b", "14b", "32b")}}
N_CHAT = len(rows)


def noise(key, kind):
    size = push[key]["C"]["R"]["by_block"][kind]["size"]
    return size[-1] / size[0]

rows += [("base", None, None, None)]
rows += [(n, *arm(k, "base"), c) for n, k, c in (("Gemma 2B", "2b", BLUE), ("Qwen 1.5B", "qwen1.5b", ORANGE), ("Qwen 7B", "qwen7b", ORANGE))]
rows += [("untrained", None, None, None)]
rows += [(n, *arm(k, "init"), c) for n, k, c in (("Gemma 2B", "2b", BLUE), ("Qwen 1.5B", "qwen1.5b", ORANGE), ("Qwen 7B", "qwen7b", ORANGE))]

fig, (ax, ax_l, ax_p) = plt.subplots(1, 3, figsize=(TEXTWIDTH, 3.7), width_ratios=(0.8, 1, 1))
for y, (name, v, ci, colour) in enumerate(rows):
    if v is None:
        continue
    if y < N_CHAT:
        for kind, marker, ms in (("gauss_iso", "x", 5), ("gauss_cov", "+", 6.5)):
            ax.plot(noise(KEYS[name], kind), y, marker, color="0.45", ms=ms, mew=1.1, label={"gauss_iso": "noise", "gauss_cov": "noise, shaped"}[kind] if y == 1 else None)
        print(name, "edit", round(v, 2), "iso", round(noise(KEYS[name], "gauss_iso"), 2), "cov", round(noise(KEYS[name], "gauss_cov"), 2))
    if ci:
        ax.plot(ci, [y, y], color=colour, lw=LW)
    ax.plot(v, y, "o", color=colour, ms=5.5, label="real edit" if y == 1 else None)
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
ax_l.set_title("(b) last token")
ax_l.set_yscale("log")
ax_l.set_ylim(0.25, 300)
ax_l.set_yticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
ax_l.minorticks_off()
bare(ax_l)

pooled = json.load(open(res / "32e_pooled_growth" / "summary.json"))["measures"]["instr"]  # entry 0 is the embedding, L + 1 the output of block L
for t, name in names.items():
    k = pooled["kinds"][t]
    x = np.arange(len(k["over_state"])) - 1
    if t in ("T0", "T2"):
        ax_p.fill_between(x, 100 * np.array(k["over_state_lo"]), 100 * np.array(k["over_state_hi"]), color=shade[t], alpha=0.30, lw=0)
    ax_p.plot(x, 100 * np.array(k["over_state"]), color=shade[t], label=name, ls={"T1": "--", "T3": ":"}.get(t, "-"), lw=LW + 0.3)
ax_p.plot(np.arange(len(pooled["unrelated_over_state"])) - 1, 100 * np.array(pooled["unrelated_over_state"]), color="#b2182b", lw=LW, ls="-.", label="unrelated prompts")
ax_p.set_xlabel("layer")
ax_p.set_title("(c) token average")
ax_p.set_yscale("log")
ax_p.set_ylim(0.25, 300)
ax_p.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
ax_p.minorticks_off()
ax_p.legend(loc="lower left", fontsize=8.5, frameon=False, labelspacing=0.25, handlelength=1.6, borderaxespad=0.2)
bare(ax_p)

# random noise at the embedding of the original wording, of the real difference's size (check 32g, Gemma 2B): for the small edit on the tokens it changes,
# for the rephrasing on every token of the user's text with the same average length; isotropic draws, median over prompts
from matplotlib.lines import Line2D
emb_noise = json.load(open(res / "32g_embedding_noise" / "summary.json"))["sets"]['R']["curves"]
NOISE_LS = (0, (4, 1.2, 1, 1.2, 1, 1.2))
for key, col in (("punctuation|changed|iso", shade["T0"]), ("rephrasing|all|iso", shade["T2"])):
    c = emb_noise[key]
    x = np.arange(len(c["last"]["median"])) - 1
    ax_l.plot(x[1:], 100 * np.array(c["last"]["median"])[1:], color=col, ls=NOISE_LS, lw=0.9)
    ax_p.plot(x, 100 * np.array(c["average"]["median"]), color=col, ls=NOISE_LS, lw=0.9)
ax_l.legend(handles=[Line2D([], [], color="0.3", ls=NOISE_LS, lw=0.9, label="random noise at the\nembedding, same size")], loc="lower right", fontsize=7, frameon=False, handlelength=2.2, borderaxespad=0.2)
for r in rows:
    print(r[0], r[1], r[2])
save(fig, out)
