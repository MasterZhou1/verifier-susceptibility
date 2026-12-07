"""Shared visual constants for the figures compiled in the manuscript.

Color identifies a comparison, not the page furniture. Keep labels, axes and
containers neutral; combine color with the existing line and marker encodings.
"""

BLUE = '#35729A'
RED = '#C86B3E'
INK = '#263848'
MUTED = '#627482'
GREY = '#909BA3'
RULE = '#B8C0C6'
GRID = '#E4E8EB'
LIGHT_RULE = '#CECECE'
TINT = '#F4F4F4'

STYLE = {
    'font.family': 'DejaVu Sans',
    'text.color': INK,
    'axes.labelcolor': INK,
    'axes.edgecolor': RULE,
    'axes.titleweight': 'bold',
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}
