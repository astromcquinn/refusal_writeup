"""Draw figures/rewording_popqa.png from results/57_popqa_tp/ of the analysis project (WP57, PopQA-TP scored on the
whole answer). (a) Share of rewordings that change the answer, by the whole-answer margin at the original wording, for the
six Qwen sizes (questions.csv of each model; questions with a margin above 0). (b) Correlation of the linear prediction
with the real change, by layer, for the first-token gap and for the whole-answer margin, known questions, seven test
models (summary.json). Usage:

    python figures/src/make_rewording_popqa_figure.py /path/to/LLM_instabilities figures/rewording_popqa.png
"""
import csv
import json

import numpy as np

from _paper_style import LW, THIN, bare, plt, save, setup

root, out = setup()
res = root / "results" / "57_popqa_tp"
QWEN = (("qwen0.5b", "0.5B"), ("qwen1.5b", "1.5B"), ("qwen3b", "3B"), ("qwen7b", "7B"), ("qwen14b", "14B"), ("qwen32b", "32B"))
TEST = ("9b",) + tuple(k for k, _ in QWEN)
EDGES = (0, 0.5, 1, 2, 4, 8, np.inf)
LABELS = ("<0.5", "0.5-1", "1-2", "2-4", "4-8", ">8")
num = lambda x: float(x) if x != "" else np.nan

fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.9))
cmap = plt.get_cmap("viridis")
for i, (key, name) in enumerate(QWEN):
    rows = [r for r in csv.DictReader(open(res / key / "questions.csv")) if r["status"] == "ok"]
    W = np.array([num(r["W_original"]) for r in rows])
    n = np.array([int(r["wordings"]) - 1 for r in rows])
    f = np.array([num(r["flips_any"]) for r in rows])
    y = [100 * f[(W > lo) & (W <= hi)].sum() / n[(W > lo) & (W <= hi)].sum() for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    a.plot(range(len(y)), y, marker="o", color=cmap(i / 5.5), lw=LW, label=name)
    print(key, np.round(y, 1))
a.set_xticks(range(len(LABELS)), LABELS)
a.set(xlabel="margin of the whole answer (nats)", ylabel="rewordings that change\nthe answer (%)", ylim=(0, 90), title="(a) Qwen, by size")
a.legend(loc="lower left", fontsize=9.5)
bare(a)

S = json.load(open(res / "summary.json"))["models"]
for key in TEST:
    by = S[key]["part_b"]["by_layer"]
    for name, c in (("known_with_forced", "#1f77b4"), ("first_token_known", "#d95f02")):
        b.plot(range(5), [by[L]["linear"][name]["corr"][0] for L in by], color=c, lw=THIN, alpha=0.55)
for name, c, lab in (("known_with_forced", "#1f77b4", "whole answer"), ("first_token_known", "#d95f02", "first token")):
    med = np.median([[S[k]["part_b"]["by_layer"][L]["linear"][name]["corr"][0] for L in S[k]["part_b"]["by_layer"]] for k in TEST], 0)
    b.plot(range(5), med, color=c, lw=2.2, marker="o", label=lab)
    print(name, np.round(med, 2))
b.axhline(0.8, color="0.35", lw=1, ls="--")
b.set_xticks(range(5), ("6", "13", "18", "21", "last"))
b.set(xlabel="matched layer", ylabel="r, predicted and real change", ylim=(-0.2, 1.02), title="(b) linear test, seven models")
b.legend(loc="lower right")
bare(b)
save(fig, out)
