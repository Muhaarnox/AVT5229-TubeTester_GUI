"""What the window says of a trip of the tester."""
from __future__ import annotations

import pytest

from app.trip_words import names_of_the_error
from i18n_setup import t
from lm19.protocol import ERR_FLAGS


@pytest.mark.parametrize("flag, key", [(flag, key) for flag, _short, key in ERR_FLAGS])
def test_each_error_has_its_words(flag: int, key: str) -> None:
    assert names_of_the_error(flag) == t(key) != key


def test_all_that_stand_are_named() -> None:
    every = 0
    for flag, _short, _key in ERR_FLAGS:
        every |= flag
    assert names_of_the_error(every) == ", ".join(t(key) for _flag, _short, key in ERR_FLAGS)
    assert names_of_the_error(0) == ""
