"""Draw figures/model_sizes.png: the eight models against their number of parameters.

Reads the per-model summaries written by the analysis project (LLM_instabilities):
scripts/18_scale.py for the two Gemma models, scripts/29_size_ladder.py for the six
Qwen2.5 sizes. Only quantities that need no outcome label are drawn. Usage:

    python figures/src/make_model_sizes_figure.py /path/to/LLM_instabilities figures/model_sizes.png
"""
import json

import numpy as np

from _paper_style import LW, TEXTWIDTH, THIN, bare, plt, save, setup

root, out = setup()
res = root / "results"

# Parameters in billions, tied embeddings counted once. Gemma: embedding plus other
# parameters in the Gemma 2 report. Qwen: the count of the loaded model
# (results/29_size_ladder/<key>/check.json), less the copy of the embedding where it is tied.
GEMMA = [("2b", 2.61), ("9b", 9.24)]
QWEN = [("qwen0.5b", 0.494), ("qwen1.5b", 1.544), ("qwen3b", 3.086),
        ("qwen7b", 7.616), ("qwen14b", 14.77), ("qwen32b", 32.76)]
BLUE, ORANGE = "#1f77b4", "#d95f02"
RANDOM = ("grad_seq", "grad_single", "edit")


def gemma(key):
    d = json.load(open(res / "18_scale" / key / "measure.json"))
    which = "median_a" if key == "2b" else "median_b"
    table = json.load(open(res / "18_scale" / "compare.json"))["nu_ratio_tables"]["t1"]
    return d, d, [row["nu_m"][which] for row in table.values()]


def qwen(key):
    a = json.load(open(res / "29_size_ladder" / key / "measure_A_rel.json"))
    c = json.load(open(res / "29_size_ladder" / key / "measure_C.json"))
    layers = json.load(open(res / "29_size_ladder" / key / "measure.json"))["part_a"]["layers"]
    return a, c, [layers[str(l)]["nu_m_fixed_mask_by_t"][-1] for l in a["source_layers"]]


def numbers(a, c, nu_m):
    src = a["source_layers"]
    table = c["part_c"]["table"]
    rnd = [r["rgain_seq_25"] for r in table if r["type"] not in RANDOM]
    grad = [r["rgain_seq_25"] for r in table if r["type"] == "grad_seq" and abs(r["eps"] - 0.03) < 1e-9]
    corr = [a["linear_prediction_all_pairs"][f"L{l}"]["corr"] for l in src]
    return dict(edit=a["part_a"]["ratio_to_layer_minus1_median_by_layer"][-1], rnd=rnd, grad=grad,
                corr=corr, nu_m=nu_m)


fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 6.6))
(ax_d, ax_g), (ax_l, ax_n) = axes

for family, models, load, colour, marker in (("Gemma-2", GEMMA, gemma, BLUE, "s"),
                                             ("Qwen2.5", QWEN, qwen, ORANGE, "o")):
    xs = [x for _, x in models]
    v = [numbers(*load(key)) for key, _ in models]
    full = dict(color=colour, marker=marker, markersize=5.5, linewidth=LW)
    hollow = dict(full, markerfacecolor="white", linestyle="--")

    # (a) a small edit, and the range of the random kinds
    for x, m in zip(xs, v):
        ax_d.plot([x, x], [min(m["rnd"]), max(m["rnd"])], color=colour, linewidth=4, alpha=0.3,
                  solid_capstyle="butt")
    ax_d.plot(xs, [m["edit"] for m in v], label=family, **full)

    # (b) along the gradient: range over the three starting layers
    for x, m in zip(xs, v):
        ax_g.plot([x, x], [min(m["grad"]), max(m["grad"])], color=colour, linewidth=4, alpha=0.3,
                  solid_capstyle="butt")
    ax_g.plot(xs, [float(np.median(m["grad"])) for m in v], **full)

    # (c) linear response at about 0.5 and 0.7 of the depth (fourth and sixth layer of the grid)
    ax_l.plot(xs, [m["corr"][5] for m in v], **full)
    ax_l.plot(xs, [m["corr"][3] for m in v], **hollow)

    # (d) deviation of m from linear response, edit followed from the second and the sixth layer
    ax_n.plot(xs, [m["nu_m"][1] for m in v], **full)
    ax_n.plot(xs, [m["nu_m"][5] for m in v], **hollow)

ax_d.axhline(1.0, color="0.5", linewidth=THIN)
ax_d.set_ylim(0, 1.1)
ax_d.set_ylabel("relative size at the last\nlayer (start = 1)")
ax_d.set_title("(a) A small edit (points) and\nrandom perturbations (bars)")
fig.legend(*ax_d.get_legend_handles_labels(), loc="outside lower center", ncol=2)

ax_g.axhline(1.0, color="0.5", linewidth=THIN)
ax_g.set_ylim(0, 13)
ax_g.set_ylabel("all-token gain\nat the last layer")
ax_g.set_title("(b) A perturbation along\nthe gradient grows")

ax_l.set_ylim(0, 1)
ax_l.set_ylabel("correlation of $g\\cdot\\Delta$\nwith the change of $m$")
ax_l.set_title("(c) Linear response at depth\n0.7 (full) and 0.5 (open)")

ax_n.set_yscale("log")
ax_n.set_ylim(0.03, 1.5)
ax_n.set_ylabel("deviation of $m$\nfrom linear response")
ax_n.set_title("(d) Edit followed from depth\n0.25 (full) and 0.7 (open)")

for ax in axes.ravel():
    ax.set_xscale("log")
    ax.set_xlim(0.35, 45)
    ax.set_xticks([0.5, 1.5, 3, 7, 14, 32])
    ax.set_xticklabels(["0.5", "1.5", "3", "7", "14", "32"])
    ax.minorticks_off()
    ax.set_xlabel("parameters (billions)")
    bare(ax)
save(fig, out)
