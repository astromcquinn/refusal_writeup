# refusal_writeup

LaTeX draft: "Why does rewording flip a refusal? A perturbation analysis of Gemma-2-2b-it, with three further chat models".

- `main.tex`: the main text (introduction, setup, results, interpretation, related work, limitations, open questions) and the references, which are in a `thebibliography` block.
- `appendix.tex`: Appendices A to M, pulled in by `main.tex`. They hold the further definitions, the longer derivations, the results that support the main text without changing it, and the table of where each result comes from.
- `figures/`: PNG figures. All but one are copied from the analysis project's `results/` folder. `figures/models.png` is drawn by `figures/src/make_models_figure.py` from the summaries in `results/18_scale/`:

  ```bash
  python3 figures/src/make_models_figure.py /path/to/LLM_instabilities figures/models.png
  ```

- `main.pdf`: the compiled draft, committed for convenience.

Build with `latexmk -pdf main.tex`.

## How the draft is organized

The main text carries the results that the picture rests on: flips depend on the distance from the threshold, rewordings are damped, one steep direction exists and rewordings barely touch it, each flip is a linear-response effect, the maps over a plane through three rewordings, the comparison with Gemma-2-9b-it and two Qwen2.5 models, the heads and features that write the difference, the threshold of a single prompt, and the flips decided after the first token. Section 2 defines only the quantities those sections use.

The appendices carry the rest: the calibration of the output scalar, one-token perturbations and the most amplified directions, why the steepness exceeds the gain, the gradient direction in detail, the linear range by direction, the test of whether flips can be predicted from the prompt alone (they cannot, beyond the distance from the threshold), and the definitions and details for heads, features and dictionaries, thresholds, later flips, maps and the other models.

## Sources

The analysis project (`LLM_instabilities`) is the source for every number. Its `WRITEUP.md` is the plain-language version of the same results, and Appendix M of the draft lists the report behind each one. The dictionary measurements on Gemma-2-9b-it and the base models (Appendix H.2) come from `results/21_it_dictionaries/` and had not been reviewed by the planning session when this draft was written.

The author field in `main.tex` is a placeholder.
