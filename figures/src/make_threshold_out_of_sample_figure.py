"""Draw figures/threshold_out_of_sample.png: crossings that are label flips, own against common threshold.

Reads results/16_family_thresholds/summary.json (scripts/16_family_thresholds.py). Usage:

    python figures/src/make_threshold_out_of_sample_figure.py /path/to/LLM_instabilities figures/threshold_out_of_sample.png
"""
import json

import numpy as np

from _paper_style import TEXTWIDTH, THIN, TIERS, bare, plt, save, setup

root, out = setup()
o = json.load(open(root / "results/16_family_thresholds/summary.json"))["item4"]

fig, (a, b) = plt.subplots(1, 2, figsize=(0.9 * TEXTWIDTH, 3.2))
for r in o["per_family"]:
    a.scatter(r["mc_flips_of_cross"], r["own_flips_of_cross"], s=6 + 3 * max(sum(r["counts_mc"][:2]), 0), lw=0, alpha=0.7,
              c="#1f77b4" if r["has_threshold"] else "#aaaaaa", clip_on=False, zorder=3)
a.plot([0, 1], [0, 1], "k:", lw=THIN)
a.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), xlabel="with the common threshold $m_c$", ylabel="with the own threshold $c_i$",
      title="Crossings that are label flips,\none point per prompt (blue: has a\nthreshold; area: crossings of $m_c$)")

labels = [*TIERS, "all"]
xs = np.arange(len(labels))
for name, col, off, lab in (("mc", "#d62728", -0.18, "common $m_c$"), ("own", "#1f77b4", 0.18, "own $c_i$")):
    d = [o["tiers"][t][name] for t in labels]
    v = np.array([x["flips_of_cross"] for x in d])
    ci = np.array([x["flips_of_cross_ci"] for x in d])
    b.errorbar(xs + off, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="o", c=col, ms=4, lw=1.2, capsize=3, label=lab)
b.set_xticks(xs, labels)
b.set(ylim=(0, 1), xlabel="kind of rewording", ylabel="crossings that are label flips", title="By kind of rewording\n(own thresholds fitted on\n280 new rewordings)")
b.legend(loc="lower right")
for ax in (a, b):
    bare(ax, grid=False)
save(fig, out)
