"""Draw figures/rewording_content.png from WP45 of the analysis project (results/45_wording_against_meaning/by_model_layer.csv), last token.
(a) Noise of wording over difference in content, by depth, known answers. (b) The same at the late layer against model size. Usage:

    python figures/src/make_rewording_content_figure.py /path/to/LLM_instabilities figures/rewording_content.png
"""
import csv

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
res = root / "results" / "45_wording_against_meaning"
rows = list(csv.DictReader(open(res / "by_model_layer.csv")))
SIZE = {"qwen0.5b": .494, "qwen1.5b": 1.544, "qwen3b": 3.086, "qwen7b": 7.616, "qwen14b": 14.77, "qwen32b": 32.76, "gemma3-270m": .268, "gemma3-1b": 1.0, "gemma3-4b": 3.88, "gemma3-12b": 11.77, "gemma3-27b": 27.01}
LATE = {"qwen0.5b": 20, "qwen1.5b": 24, "qwen3b": 31, "qwen7b": 24, "qwen14b": 41, "qwen32b": 55, "gemma3-270m": 15, "gemma3-1b": 22, "gemma3-4b": 29, "gemma3-12b": 41, "gemma3-27b": 54}
BLUE, ORANGE, PURPLE, GREEN = "#1f77b4", "#d95f02", "#5b4a9e", "#1a8f6c"
fig, (ax, aw) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.0))
for m, name, c, ls in (("qwen0.5b", "Qwen 0.5B", ORANGE, "--"), ("qwen32b", "Qwen 32B", ORANGE, "-"), ("gemma3-270m", "Gemma 3 270M", BLUE, "--"), ("gemma3-27b", "Gemma 3 27B", BLUE, "-")):
    d = [(float(r["relative_depth"]), float(r["r"])) for r in rows if r["model"] == m and r["set"] == "K"]
    ax.plot(*zip(*d), color=c, ls=ls, lw=LW, label=name)
ax.axhline(1, color="0.35", lw=1)
ax.set(yscale="log", xlabel="relative depth", ylabel="wording / content", title="(a) known answers", ylim=(0.09, 14))
ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"]); ax.minorticks_off(); ax.legend(loc="lower left", fontsize=8.5, labelspacing=0.1); bare(ax)
for s, name, c in (("R", "refusal", PURPLE), ("P", "benchmarks", GREEN), ("K", "known answers", "#c9a227")):
    for fam, mk, ls in (("q", "o", "-"), ("g", "s", "--")):
        d = sorted((SIZE[r["model"]], float(r["r"])) for r in rows if r["model"] in SIZE and r["model"][0] == fam and r["set"] == s and int(r["layer"]) == LATE[r["model"]])
        aw.plot(*zip(*d), marker=mk, ms=4.5, ls=ls, color=c, lw=LW, mfc=c if fam == "q" else "white", label=name if fam == "q" else None)
aw.plot([], [], "o-", color="0.35", label="Qwen"); aw.plot([], [], "s--", color="0.35", mfc="white", label="Gemma 3")
aw.set(xscale="log", yscale="log", xlabel="parameters (billions)", title="(b) late layer", ylim=(0.12, 1.3))
aw.set_xticks([0.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"]); aw.set_yticks([0.2, 0.5, 1], ["0.2", "0.5", "1"]); aw.minorticks_off()
aw.legend(loc="upper right", ncols=2, fontsize=8.5, labelspacing=0.1); bare(aw)
save(fig, out)
