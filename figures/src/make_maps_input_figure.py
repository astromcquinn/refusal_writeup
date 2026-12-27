"""Draw figures/maps_input.png: m over the plane through three prompts, set E, input site.

Data and plotting are in _maps.py. Usage:

    python figures/src/make_maps_input_figure.py /path/to/LLM_instabilities figures/maps_input.png
"""
from _maps import draw
from _paper_style import setup

root, out = setup()
draw(root, out, "E", "input", height=3.9)
