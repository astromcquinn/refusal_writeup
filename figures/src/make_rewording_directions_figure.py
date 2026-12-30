"""Draw figures/rewording_directions.png, Gemma-2-2b-it. (a) How much of the noise of wording lies in the ten directions in which prompts
differ most, over the share of the content that lies there, last token (results/48a_directions_first_look of the analysis project).
(b) Squared cosine between a rewording and the gradient, in units of chance, template positions (same folder). Usage:

    python figures/src/make_rewording_directions_figure.py /path/to/LLM_instabilities figures/rewording_directions.png
"""
import json

from _paper_style import LW, TEXTWIDTH, bare, plt, save, setup

root, out = setup()
res = root / "results"
PURPLE, BLUE, ORANGE = "#5b4a9e", "#1f77b4", "#d95f02"
fig, (ax, aw) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.9))
sets = json.load(open(res / "48a_directions_first_look" / "overlap.json"))["sets"]
for key, name, c in (("refusal", "refusal", PURPLE), ("known answers, second phrasing", "known, second phrasing", ORANGE), ("known answers, openings", "known, opening added", BLUE)):
    s = sets[key]; L = [int(x) for x in s]
    ax.fill_between(L, *zip(*[s[str(x)]["ratio_range"] for x in L]), color=c, alpha=0.18, lw=0)
    ax.plot(L, [s[str(x)]["ratio"] for x in L], "o-", color=c, lw=LW, label=name)
ax.axhline(1, color="0.35", lw=1, ls="--")
ax.set(xlabel="layer", ylabel="wording share / content share", ylim=(0, 1.5), xlim=(5, 26), title="(a) share in content directions")
ax.set_yticks([0, 0.5, 1])
ax.legend(loc="upper left", fontsize=9, labelspacing=0.1)
bare(ax)
for case, name, c in (("refusal", "refusal", PURPLE), ("known", "known answers", BLUE)):
    d = json.load(open(res / "48a_directions_first_look" / f"chance_{case}.json"))["layers"]; L = [6, 10, 13, 15, 18, 21]; a = [d[str(x)]["a_over_chance"] for x in L]
    aw.fill_between(L, [x[1] for x in a], [x[2] for x in a], color=c, alpha=0.18, lw=0)
    aw.plot(L, [x[0] for x in a], "o-", color=c, lw=LW, label=name); print(name, [round(x[0], 1) for x in a])
aw.axhline(1, color="0.35", lw=1, ls="--")
aw.set(yscale="log", xlabel="layer", ylabel="times chance", ylim=(0.5, 150), title="(b) alignment with gradient")
aw.set_yticks([1, 10, 100], ["1", "10", "100"]); aw.minorticks_off()
aw.legend(loc="upper left", fontsize=9, labelspacing=0.1)
bare(aw)
save(fig, out)
