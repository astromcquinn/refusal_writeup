# refusal_writeup

LaTeX draft: "Why does rewording flip a refusal? A perturbation analysis of Gemma-2-2b-it, with three further chat models".

- `main.tex`: the main text (introduction, setup, results, interpretation, related work, limitations, open questions) and the references, which are in a `thebibliography` block.
- `appendix.tex`: Appendices A to M, pulled in by `main.tex`. They hold the further definitions, the longer derivations, the results that support the main text without changing it, and the table of where each result comes from.
- `figures/`: PNG figures. Each is drawn by its own script in `figures/src/` (`make_<name>_figure.py`) from data stored in the analysis project, at its printed width with text at 11 to 12 pt; `_paper_style.py` holds the fonts and line weights. For example:

  ```bash
  python3 figures/src/make_models_figure.py /path/to/LLM_instabilities figures/models.png
  python3 figures/src/make_model_sizes_figure.py /path/to/LLM_instabilities figures/model_sizes.png
  ```

- `dictionaries.tex`: a separate note with the feature-dictionary work (what the ten heads read in sparse-autoencoder features, and the fidelity of the dictionaries at the template positions). That work is set aside for the current project. On 5 December 2026 its text was taken out of `main.tex` (then Section 3.9) and `appendix.tex` (then Appendix H), with cross-references adapted and no number changed. The note stands alone: it restates what it needs from the main draft and has its own references. Its two figures are `figures/feature_dose_curve.png` and `figures/dict_by_position.png`.
- `rewording_status.tex`: a stand-alone status report (29 December 2026) on what rewording does to a chat model's answer, for refusal and for known answers, with what is still open. It is not a paper draft. Its figures are `figures/rewording_*.png`, drawn like the others by `figures/src/make_rewording_*_figure.py`.
- `main.pdf`, `dictionaries.pdf`, `rewording_status.pdf`: the compiled documents, committed for convenience.

Build with `latexmk -pdf main.tex`, `latexmk -pdf dictionaries.tex` and `latexmk -pdf rewording_status.tex`.

## How the draft is organized

The main text carries the results that the picture rests on: flips depend on the distance from the threshold, rewordings are damped, one steep direction exists and rewordings barely touch it, each flip is a linear-response effect, the maps over a plane through three rewordings, the comparison with Gemma-2-9b-it and six sizes of Qwen2.5, the heads that write the difference, the threshold of a single prompt, and the flips decided after the first token. Section 2 defines only the quantities those sections use. The model comparison and the thresholds are each a short section in the main text; their tables, figures and details are in Appendices K and H.

The appendices carry the rest: the calibration of the output scalar, one-token perturbations and the most amplified directions, why the steepness exceeds the gain, the gradient direction in detail, the linear range by direction, the test of whether flips can be predicted from the prompt alone (they cannot, beyond the distance from the threshold), the definitions and details for heads, thresholds, later flips, maps and the other models, and two checks made from stored data after an outside review (Appendix L: the size of a rewording relative to the differences between prompts, and one linear readout for all prompts).

## Sources

The analysis project (`LLM_instabilities`) is the source for every number. Its `WRITEUP.md` is the plain-language version of the same results, and Appendix M of the draft lists the report behind each one. The dictionary measurements on Gemma-2-9b-it and the base models (Section 4 of `dictionaries.tex`) come from `results/21_it_dictionaries/` and had not been reviewed by the planning session when the note was written.

The author field in `main.tex` is a placeholder.
