"""Every reason the distortion analysis gives for having no figures is in
one registry (``DIST_ERR_CODES``). The texts are held to that registry by
tests/test_conventions_guards.py: a code left out of it would have none, and
would reach the user raw."""
from __future__ import annotations


import lm19.amplifier.constants as constants
from lm19.amplifier.constants import DIST_ERR_CODES

REGISTRY_NAME = "DIST_ERR_CODES"


def test_the_registry_holds_every_code_of_the_module() -> None:
    codes = {value for name, value in vars(constants).items()
             if name.startswith("DIST_ERR_") and name != REGISTRY_NAME}
    assert codes == set(DIST_ERR_CODES)
