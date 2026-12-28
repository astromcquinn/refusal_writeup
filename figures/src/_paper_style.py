"""Common look of the draft's figures: every figure is drawn at its printed size,
so font sizes and line widths here are the ones on the page."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXTWIDTH = 6.5     # inches
SMALL, BASE = 11.0, 12.0     # ticks, legends and annotations; axis labels and titles (body text is 10.95)
LW, THIN, GRID = 1.4, 0.8, 0.5
TIERS = ("T0", "T1", "T2", "T3")


def setup():
    """Set the defaults and return (path of the analysis project, output file) from the command line."""
    if len(sys.argv) != 3:
        sys.exit(f"usage: python {sys.argv[0]} /path/to/LLM_instabilities out.png")
    plt.rcParams.update({
        "font.size": SMALL, "axes.titlesize": SMALL, "axes.labelsize": BASE, "figure.labelsize": BASE,
        "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
        "lines.linewidth": LW, "lines.markersize": 3.5, "axes.linewidth": THIN,
        "xtick.major.width": THIN, "ytick.major.width": THIN, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5, "axes.titlepad": 4,
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.2, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.3,
        "grid.color": "0.88", "grid.linewidth": GRID, "axes.axisbelow": True, "axes.titlelocation": "left",
        "figure.constrained_layout.use": True, "figure.constrained_layout.w_pad": 0.04,
        "figure.constrained_layout.h_pad": 0.04,
    })
    return Path(sys.argv[1]), sys.argv[2]


def bare(ax, grid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if grid:
        ax.grid(True)


def save(fig, out):
    fig.savefig(out, dpi=300, facecolor="white")
    print("wrote", out)
