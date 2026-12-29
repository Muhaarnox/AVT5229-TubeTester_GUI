"""How the tube reference writes numbers and names: shared by the card,
its pages and the comparison of types."""
from __future__ import annotations

import math

from lm19.constants import MODEL_TYPE_DEMPWOLF, MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN
from lm19.label_formats import MINUS_SIGN, PARTS_SEPARATOR

MINUS = MINUS_SIGN
DOT_JOINER = PARTS_SEPARATOR
# the star of a favourite tube, and its empty place
STAR_ON, STAR_OFF = chr(0x2605), chr(0x2606)
# the names of the reference models, as their authors are cited
MODEL_NAMES = {MODEL_TYPE_KOREN: "Koren", MODEL_TYPE_REEFMAN: "Reefman",
               MODEL_TYPE_DEMPWOLF: "Dempwolf"}

# ── module local constants ──
_WHOLE_FROM = 10.0 ** 4           # from here a number is shown whole
_FIXED_BELOW = 10.0 ** -4         # below it the %g form would turn to exponents
_SIGNIFICANT = 4


def number_text(value: float) -> str:
    """A value as the tables show it: up to four significant digits (a
    larger number whole, never in exponent form) and a true minus sign."""
    if abs(value) >= _WHOLE_FROM:
        text = f"{value:.0f}"
    elif value and abs(value) < _FIXED_BELOW:
        decimals = _SIGNIFICANT - 1 - math.floor(math.log10(abs(value)))
        text = f"{value:.{decimals}f}".rstrip("0")
    else:
        text = f"{value:.{_SIGNIFICANT}g}"
    return text.replace("-", MINUS)
