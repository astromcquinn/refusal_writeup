"""Draw figures/models.png: the four-model comparison.

Reads the per-model summaries written by the analysis project
(LLM_instabilities, scripts/18_scale.py) and draws four panels against
relative depth. Usage:

    python figures/src/make_models_figure.py /path/to/LLM_instabilities figures/models.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1]) / "results" / "18_scale"
out = sys.argv[2]

MODELS = [
    ("Gemma-2-2b-it", "2b", "#1f77b4", "--"),
    ("Gemma-2-9b-it", "9b", "#1f77b4", "-"),
    ("Qwen2.5-1.5B", "qwen1.5b", "#d95f02", "--"),
    ("Qwen2.5-7B", "qwen7b", "#d95f02", "-"),
]
COMPARE = {"2b": ("compare.json", "median_a"), "9b": ("compare.json", "median_b"),
           "qwen1.5b": ("qwen/compare.json", "median_a"), "qwen7b": ("qwen/compare.json", "median_b")}

fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6))
(ax_d, ax_c), (ax_l, ax_n) = axes

for name, key, colour, style in MODELS:
    d = json.load(open(root / key / "measure.json"))
    a = d["part_a"]
    ratio = a["ratio_to_layer_minus1_median_by_layer"]      # layers -1 .. N-1
    n_layers = len(ratio) - 1
    depth_all = [(l - 1) / (n_layers - 1) for l in range(len(ratio))]
    src = d["source_layers"]
    depth_src = [l / (n_layers - 1) for l in src]
    kw = dict(color=colour, linestyle=style, linewidth=1.8)

    ax_d.plot(depth_all, ratio, label=name, **kw)

    ax_c.plot(depth_src, a["cos_real_abs_median"], marker="o", markersize=4, **kw)
    ax_c.plot(depth_src, a["cos_iso_rms_median"], color=colour, linestyle=style,
              linewidth=0.9, alpha=0.45)

    corr = [d["linear_prediction_all_pairs"][f"L{l}"]["corr"] for l in src]
    ax_l.plot(depth_src, corr, marker="o", markersize=4, **kw)

    fname, which = COMPARE[key]
    table = json.load(open(root / fname))["nu_ratio_tables"]["t1"]
    nu_m = [row["nu_m"][which] for row in table.values()]
    ax_n.plot(depth_src, nu_m, marker="o", markersize=4, **kw)

ax_d.axhline(1.0, color="0.5", linewidth=0.8)
ax_d.set_ylim(0, 1.25)
ax_d.set_xlabel("relative depth of the layer")
ax_d.set_ylabel("relative difference between two wordings\n(all tokens; embeddings = 1)")
ax_d.set_title("(a) A small edit shrinks with depth", fontsize=10, loc="left")
ax_d.legend(frameon=False, fontsize=8.5)

ax_c.set_ylim(0, 0.014)
ax_c.set_xlabel("relative depth of the layer")
ax_c.set_ylabel("|cosine| of the edit with the gradient")
ax_c.set_title("(b) The edit is nearly orthogonal to the gradient", fontsize=10, loc="left")
ax_c.text(0.03, 0.93, "thick: real edits; thin: isotropic displacements",
          transform=ax_c.transAxes, fontsize=8, va="top")

ax_l.set_ylim(0, 1)
ax_l.set_xlabel("relative depth of the layer")
ax_l.set_ylabel("correlation of gradient x displacement\nwith the change of m")
ax_l.set_title("(c) Linear response sets in with depth", fontsize=10, loc="left")

ax_n.set_yscale("log")
ax_n.set_xlabel("relative depth of the layer the edit is followed from")
ax_n.set_ylabel("deviation of m from linear response")
ax_n.set_title("(d) The larger model is not more linear", fontsize=10, loc="left")

for ax in axes.ravel():
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="0.9", linewidth=0.6)

fig.tight_layout()
fig.savefig(out, dpi=200)
print("wrote", out)
