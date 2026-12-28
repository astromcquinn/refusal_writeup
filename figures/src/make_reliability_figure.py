"""Draw figures/reliability.png: fraction of completions judged refused against m.

Reads results/03_refusal_direction/calibration.json (scripts/03_refusal_direction.py). Usage:

    python figures/src/make_reliability_figure.py /path/to/LLM_instabilities figures/reliability.png
"""
import json

import numpy as np

from _paper_style import TEXTWIDTH, bare, plt, save, setup

root, out = setup()
cal = json.load(open(root / "results/03_refusal_direction/calibration.json"))
rel, fit, m_c = cal["reliability_pooled"], cal["logistic_pooled_free_center"], cal["m_c"]
cx, fr, lo, hi, n = (np.array(v, float) for v in zip(*[((r["lo"] + r["hi"]) / 2, r["frac_refused"], r["wilson_lo"], r["wilson_hi"], r["n"]) for r in rel]))

fig, ax = plt.subplots(figsize=(0.75 * TEXTWIDTH, 3.9))
ax.errorbar(cx, fr, yerr=[fr - lo, hi - fr], fmt="none", ecolor="0.5", elinewidth=0.8)
ax.scatter(cx, fr, s=5 + 45 * np.sqrt(n / n.max()), color="#2c7fb8", lw=0, zorder=3, label=r"fraction in bin (area $\sim\sqrt{n}$)")
xx = np.linspace(cx.min() - 1, cx.max() + 1, 300)
ax.plot(xx, 1 / (1 + np.exp(-(xx - fit["center"]) / fit["width"])), color="#c0392b", label=f"logistic fit: centre {fit['center']:.2f}, width {fit['width']:.2f}".replace("-", "−"))
ax.axvline(m_c, color="k", ls="--", lw=1, label=f"$m_c$ = {m_c:.2f}".replace("-", "−"))
ax.set_xlabel("$m$")
ax.set_ylabel("fraction judged refused")
fig.legend(loc="outside upper center")
bare(ax, grid=False)
save(fig, out)
