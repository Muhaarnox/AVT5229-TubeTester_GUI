"""How many points a scan will take."""
from __future__ import annotations

from typing import Dict

import pytest

from lm19.scan import ScanRange, ScanSettings, scan_point_count


@pytest.mark.smoke
@pytest.mark.smoke_scan
@pytest.mark.parametrize("mode, screens", [
    ({}, 2), ({"is_triode": True}, 1), ({"ug2_track_ua": True}, 1),
], ids=["a screen of its own", "no screen", "a screen that follows the anode"])
def test_the_screen_counts_where_it_is_swept(mode: Dict[str, bool],
                                             screens: int) -> None:
    """Every anode step at every grid level, and at every screen level only
    where the screen is swept on its own: two levels stand in the range in
    each case."""
    settings = ScanSettings(
        ua=ScanRange(0, 300, 10), ug1=ScanRange(-6, 0, 1),
        ug2=ScanRange(200, 250, 50), uh=6.3, ih=0.0, **mode)
    assert scan_point_count(settings) == 31 * 7 * screens
