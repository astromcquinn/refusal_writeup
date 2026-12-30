"""Draw figures/rewording_width.png: does a wider model dilute the noise of wording? Refusal, six Qwen2.5 sizes
(results/48a_directions_first_look/width.json of the analysis project). Usage:

    python figures/src/make_rewording_width_figure.py /path/to/LLM_instabilities figures/rewording_width.png
"""
import json

import numpy as np

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
w = json.load(open(root / "results" / "48a_directions_first_look" / "width.json")); Q = [m for m in w["width"] if m[0] == "q"]
X = np.array([w["width"][m] for m in Q], float); jit = np.array([1, 1, 1, 1, 0.97, 1.03]); x = np.array([850, 5400])
fig, (ax, aw) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.8))
for key, name, c, mk in (("21", "layer 21", "#1a8f6c", "s"), ("18", "layer 18", "#5b4a9e", "D"), ("13", "layer 13", "#c9a227", "^")):
    e = [w["layers"][key]["cosine"][m] for m in Q]; v = np.array([y["value"] for y in e]); lo, hi = np.array([y["ci"] for y in e]).T
    ax.errorbar(X * jit, v, [v - lo, hi - v], color=c, fmt=mk, ms=4.5, lw=1, label=name)
ax.plot(x, (5 * x) ** -0.5, color="0.25", lw=1, ls="--", label="random")
ax.set(yscale="log", ylabel="cosine with gradient", title="(a) alignment", ylim=(0.0055, 0.13)); ax.set_yticks([0.01, 0.03, 0.1], ["0.01", "0.03", "0.1"])
ax.legend(loc="upper right", ncols=2, fontsize=9, labelspacing=0.1)
y = np.array([w["movement_per_gradient_length"][m] for m in Q]); y = y / y[1]
aw.plot(X * jit, y, "o", color="#d95f02", ms=5.5, label="observed"); aw.plot(x, (x / 1536) ** -0.5, color="0.25", lw=1, ls="--", label="random")
aw.set(yscale="log", ylabel="relative to 1.5B", title="(b) movement of the answer", ylim=(0.4, 2.5)); aw.set_yticks([0.5, 1, 2], ["0.5", "1", "2"])
aw.legend(loc="upper right", ncols=2, fontsize=9)
for p in (ax, aw):
    p.set(xscale="log", xlabel="model width"); p.set_xticks([1000, 2000, 5000], ["1000", "2000", "5000"]); p.minorticks_off(); bare(p)
print(np.round(y, 2))
save(fig, out)
