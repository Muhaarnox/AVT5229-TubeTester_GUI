"""The screen current a sweep forecasts from its readings
(``lm19/scan/forecast.py::extrapolated``), when the readings are too close
together to say how the current goes on.

These guards are pinned on readings as the tester could give them, not on
the constants that set them: a guard made narrower than the noise it is
there for passes every test written from its own constant. The rest of the
estimate is pinned in ``test_scan_forecast.py``.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from lm19.scan.forecast import extrapolated

_KEY = "ig2"


def _readings(*pairs) -> List[Dict]:
    return [{"ua": ua, _KEY: ig2} for ua, ig2 in pairs]


class TestReadingsTooCloseTogether:

    def test_a_tenth_of_a_volt_apart_they_are_continued_by_a_line(self) -> None:
        """Three readings within 0.11 V that bend upward. The parabola
        through them, 5 V on, is a hundred milliamperes: the noise of the
        readings divided by their span. The line of the last two is taken."""
        readings = _readings((200.00, 5.00), (200.05, 5.02), (200.11, 5.07))
        slope = (5.07 - 5.02) / (200.11 - 200.05)
        line = 5.07 + slope * (195.0 - 200.11)
        assert extrapolated(readings, _KEY, 195.0) == pytest.approx(line)
        assert 0.0 < line < 1.0

    def test_a_few_millivolts_apart_they_say_nothing(self) -> None:
        readings = _readings((200.000, 5.00), (200.005, 5.05), (200.011, 5.07))
        assert extrapolated(readings, _KEY, 195.0, 10.0) is None
