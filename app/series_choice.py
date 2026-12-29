"""A list of the series on the plots that stands on the scan.

A new scan takes the points of the one before off the plots, and until it has
brought some of its own there is no scan to stand on: a measurement shown
beside it takes the place in the list. It gives it back with the first curve -
what the user had said of the scan holds of the next one, and the stage of the
amplifier stayed on the other tube without a word.
"""
from __future__ import annotations

from typing import Collection, Optional

# The number the points of the scan carry among the series of the plots.
SCAN_SERIES = 0


class StandsOnTheScan:
    """Whether ONE list goes back to the scan when that has points again."""

    def __init__(self) -> None:
        self._waits = False

    def series_of(self, stood_on: Optional[int], listed: Collection[int]) -> Optional[int]:
        """The series a list that ``stood_on`` one stands on, filled anew with
        ``listed``."""
        if not listed:
            self._waits = False         # (nothing has taken the place)
        elif stood_on == SCAN_SERIES and SCAN_SERIES not in listed:
            self._waits = True
        elif self._waits and SCAN_SERIES in listed:
            self._waits = False
            return SCAN_SERIES
        return stood_on

    @property
    def waits(self) -> bool:
        """Another series has the place of the scan until it has a curve."""
        return self._waits

    def chosen(self) -> None:
        """The user has chosen a series in the list."""
        self._waits = False
