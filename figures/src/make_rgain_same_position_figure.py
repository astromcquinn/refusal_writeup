"""Draw figures/rgain_same_position.png: one-token relative gain by starting layer and token.

Reads the sweep stored in artifacts/05_amplification/sweep/ (scripts/05_amplification.py) and takes the medians and
quartiles as scripts/05b_rgain_same_position.py does. Usage:

    python figures/src/make_rgain_same_position_figure.py /path/to/LLM_instabilities figures/rgain_same_position.png
"""
import numpy as np

from _paper_style import TEXTWIDTH, THIN, bare, plt, save, setup

root, out = setup()
SWEEP = root / "artifacts/05_amplification/sweep"
TOKEN = {-6: "−6 (last user token)", -2: "−2 (“model”)", -1: "−1 (last token)"}
STYLE = {"grad": ("#2a78d6", 1.6, "-", "gradient of $m$", 5), "refusal": ("#eb6834", 1.6, "-", "refusal direction", 4),
         "paraphrase": ("#1baf7a", 1.6, "-", "difference between rewordings", 3),
         "cov_perp": ("#52514e", 1.3, "-", "random, covariance-matched,\nwith quartiles", 2),
         "actdiff": ("#52514e", 1.1, (0, (4, 2)), "difference between two prompts", 2),
         "iso": ("#77766f", 1.2, (0, (1, 1.5)), "random, isotropic", 1)}


def load_site(L, p):
    same = {}
    for f in sorted(SWEEP.glob(f"p*_L{L}_p{p}.npz")):
        z = np.load(f)
        types = z["types"].astype(str)
        r = z["dnorm_lin"][:, :, 0] * float(z["h_src_norm"]) / z["h_tgt_norm"][None, :, 0]
        for t in np.unique(types):
            same.setdefault(t, []).append(r[types == t])
        layers = z["target_layers"]
    return {t: np.concatenate(v) for t, v in same.items()}, layers


fig, axes = plt.subplots(3, 3, figsize=(TEXTWIDTH, 7.8), sharey=True)
handles = {}
for i, L in enumerate((6, 12, 18)):
    for j, p in enumerate((-6, -2, -1)):
        ax = axes[i, j]
        same, layers = load_site(L, p)
        x = np.concatenate([[L], layers])
        ax.axhline(1, color="#52514e", lw=THIN, zorder=0.9)
        for t, (c, lw, ls, label, z) in STYLE.items():
            if t not in same:
                continue
            lo, med, hi = (np.concatenate([[1.0], np.nanpercentile(same[t], q, axis=0)]) for q in (25, 50, 75))
            if t == "cov_perp":
                ax.fill_between(x, lo, hi, color=c, alpha=0.18, lw=0, zorder=0.5)
            (handles[t],) = ax.plot(x, med, color=c, lw=lw, ls=ls, zorder=z, label=label)
            print(f"L{L}_p{p}", t, repr(float(med[-1])), repr(float(med.max())))
        ax.set_yscale("log")
        ax.set_xlim(L - 0.3, 25.3)
        ax.set_xticks(range(L, 26, {6: 6, 12: 4, 18: 3}[L]))
        ax.set_title(f"layer {L},\n{TOKEN[p]}")
        bare(ax)
axes[0, 0].set_ylim(0.05, 8)
axes[0, 0].set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
axes[0, 0].yaxis.set_minor_formatter(plt.NullFormatter())
fig.supxlabel("layer where the change is measured")
fig.supylabel("relative size of the change (start = 1)")
fig.legend(handles=[handles[t] for t in ("grad", "refusal", "paraphrase", "cov_perp", "actdiff", "iso")], loc="outside upper center", ncol=2)
save(fig, out)
