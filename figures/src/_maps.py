"""Shared by make_maps_template_figure.py and make_maps_input_figure.py: m over the plane through three prompts.

Reads results/23_refusal_slices/selection.json, the maps in artifacts/23_refusal_slices/maps/ and the judged labels in
artifacts/23_refusal_slices/comps/ (only the label and the grid index of each record), as scripts/23_refusal_slices.py does."""
import json
import math

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patheffects import withStroke
from matplotlib.ticker import MaxNLocator

from _paper_style import TEXTWIDTH, plt, save

N, LO, HI, STRIDE = 37, -0.25, 1.25, 3
MC = -0.23126823714351102


def draw(root, out, setname, site, height):
    src = root / "artifacts/23_refusal_slices"
    trips = json.load(open(root / "results/23_refusal_slices/selection.json"))["sets"][setname]
    trips = [t for t in trips if (src / f"maps/{t['tid']}_{site}.npz").exists()]
    g = np.linspace(LO, HI, N)
    a, b = np.meshgrid(g, g, indexing="ij")
    ii = np.arange(0, N, STRIDE)
    judged = set((ii[:, None] * N + ii[None, :]).ravel().tolist())
    norm = TwoSlopeNorm(vcenter=MC, vmin=MC - 6, vmax=MC + 6)

    fig, axes = plt.subplots(math.ceil(len(trips) / 4), 4, figsize=(TEXTWIDTH, height))
    for i, (ax, t) in enumerate(zip(axes.ravel(), trips)):
        z = np.load(src / f"maps/{t['tid']}_{site}.npz")
        G, sc, m = z["gram"], float(z["scale"]), z["m"].reshape(N, N)
        nu = math.sqrt(G[0, 0])
        cx = G[0, 1] / nu
        cy = math.sqrt(max(G[1, 1] - cx * cx, 0.0))

        def xy(p, q):
            return (np.asarray(p) * nu + np.asarray(q) * cx) / sc, np.asarray(q) * cy / sc

        X, Y = xy(a, b)
        im = ax.pcolormesh(X, Y, np.clip(m, MC - 6, MC + 6), cmap="RdBu_r", norm=norm, shading="gouraud", rasterized=True)
        ax.contour(X, Y, m, levels=[MC], colors="k", linewidths=1.3, linestyles="solid")      # without this a negative level is drawn dashed
        if t.get("own_c") is not None:
            ax.contour(X, Y, m, levels=[t["own_c"]], colors="k", linewidths=1.3, linestyles="--")
        ax.plot(*xy([0, 1, 0, 0], [0, 0, 1, 0]), "-", color="0.15", lw=0.7)
        comps = src / f"comps/{t['tid']}_{site}.jsonl"
        if comps.exists():
            lab = {}
            for line in open(comps):
                r = json.loads(line)
                lab[int(r["flat"])] = r["label"]
            for k in judged & lab.keys():
                face, edge = {"refused": ("k", "k"), "complied": ("none", "k")}.get(lab[k], ("0.6", "0.6"))
                ax.plot(X.flat[k], Y.flat[k], "o", ms=1.9, mfc=face, mec=edge, mew=0.4)
        for V, p, q in (("A", 0, 0), ("B", 1, 0), ("C", 0, 1)):
            x, y = xy(p, q)
            ax.plot(x, y, "s" if V == "A" else "D", ms=5.5, mfc="#e41a1c" if t["labels"][V] == "refused" else "#1f78ff", mec="k", mew=1.1, zorder=5)
            ax.annotate(V, (x, y), xytext=(6, -2.5) if V == "C" else (4, 4), textcoords="offset points",
                        fontsize=8, fontweight="bold", zorder=6, path_effects=[withStroke(linewidth=2, foreground="white")])
        ax.set_aspect("equal")
        ax.margins(0)
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        ax.set_title(f"{t['tid']} {t['family'].replace('fam-', '')}", loc="right" if i % 4 == 3 else "center", fontsize=8, pad=3)
    for ax in axes.ravel()[len(trips):]:
        ax.axis("off")
    fig.supxlabel("distance relative to the norm of the state at A")
    cb = fig.colorbar(im, ax=axes, location="top", aspect=45, shrink=0.6, pad=0.02, ticks=[-6, -4, -2, 0, 2, 4])
    cb.set_label("$m$ (colours end at $m_c \\pm 6$)")
    # the titles of the last column end at the edge of the figure, clear of the column before it
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ax in axes[:, 3]:
        box = ax.get_position()
        ax.set_title(ax.get_title(loc="right"), loc="right", x=(0.998 - box.x0) / box.width, fontsize=8, pad=3)
    save(fig, out)
