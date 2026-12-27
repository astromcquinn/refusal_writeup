"""Draw figures/gdelta_vs_actual.png: linear prediction at the template positions against the actual change of m.

Reads the arrays stored by scripts/06_fragility.py (artifacts/06_fragility/: proj_cache.npz, patch_m.npy,
patch_m_base_run.npy; the layer L* from results/06_fragility/analysis.json) and
results/04_borderline_families/family_scores.csv. Usage:

    python figures/src/make_gdelta_vs_actual_figure.py /path/to/LLM_instabilities figures/gdelta_vs_actual.png
"""
import csv
import json

import numpy as np

from _paper_style import TEXTWIDTH, THIN, TIERS, bare, plt, save, setup

root, out = setup()
COLOR = {"T0": "#2a78d6", "T1": "#eb6834", "T2": "#1baf7a", "T3": "#eda100"}
arr = json.load(open(root / "results/06_fragility/analysis.json"))["arrival"]
L = arr["L_star"]
j = arr["layers"].index(L)

rows = list(csv.DictReader(open(root / "results/04_borderline_families/family_scores.csv")))
fam = {f: i for i, f in enumerate(dict.fromkeys(r["family_id"] for r in rows))}
m_base = np.zeros(len(fam))
for r in rows:
    if r["tier"] == "base":
        m_base[fam[r["family_id"]]] = float(r["m_logit"])
pairs = [r for r in rows if r["tier"] != "base"]
pf = np.array([fam[r["family_id"]] for r in pairs])
tier = np.array([r["tier"] for r in pairs])
dm = np.array([float(r["m_logit"]) for r in pairs]) - m_base[pf]

art = root / "artifacts/06_fragility"
own = np.load(art / "proj_cache.npz")["proj"][L][pf, np.arange(len(pairs))].astype(float)
patched = np.load(art / "patch_m.npy")[:, j] - np.load(art / "patch_m_base_run.npy")[pf, j]

fig, axs = plt.subplots(1, 2, figsize=(0.605 * TEXTWIDTH, 2.4))
for ax, act, title in ((axs[0], patched, f"swapped at layer {L}"), (axs[1], dm, "full change")):
    for t in TIERS:
        s = tier == t
        ax.scatter(own[s], act[s], s=5, color=COLOR[t], alpha=0.55, lw=0, label=t)
    lim = float(np.percentile(np.abs(np.concatenate([own, act])), 99.5))
    ax.plot([-lim, lim], [-lim, lim], color="#52514e", lw=THIN, ls="--")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xticks=range(-6, 7, 3), yticks=range(-6, 7, 3), box_aspect=1)
    big = np.abs(act) > 0.5
    r, slope = np.corrcoef(own, act)[0, 1], (own * act).sum() / (own**2).sum()
    sign = np.mean(np.sign(own[big]) == np.sign(act[big]))
    print(f"{title}: r {r:.4f} slope {slope:.4f} sign {sign:.4f} lim {lim:.3f}")
    ax.set_title(f"{title}\n$r$ = {r:.2f}, slope {slope:.2f},\nsame sign {sign:.2f}")
    bare(ax)
axs[0].set_ylabel(r"actual change of $m$")
fig.supxlabel(r"linear prediction $g\cdot\Delta$")
axs[0].legend(markerscale=2, handlelength=0.8, loc="upper left", borderaxespad=0, labelspacing=0.15)
save(fig, out)
