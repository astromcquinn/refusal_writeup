"""Draw figures/maps_template.png: m over the plane through three prompts, set R, template site.

Data and plotting are in _maps.py. Usage:

    python figures/src/make_maps_template_figure.py /path/to/LLM_instabilities figures/maps_template.png
"""
from _maps import draw
from _paper_style import setup

root, out = setup()
draw(root, out, "R", "template", height=4.85)
