"""The test schematic draws a curve at every grid level of the scan.

The tester reads a level a few hundredths of a volt off, now more, now less.
The step of the sweep was the widest gap between two readings — 1.01 V for a
scan by 1 V — and the curves went off the measured ones by a hundredth each:
at the end of twenty levels by most of a step, and the last of them, the one
of the highest current, was not drawn at all.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

import app.export_manager as export_manager
from app.main_window import MainWindow
from lm19.analysis import grid_levels
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.ltspice_asc import _extract_sweep_params, generate_test_schematic
from lm19.ltspice_raw import LTSPICE_EXE, parse_raw
from lm19.spice_export import export_spice_from_model
from lm19.tube_sim import load_model

# How far from its level a curve of the sweep may stand, V: the noise of the
# readings the level is the mean of.
NEAR_V = 0.03
READING_NOISE_V = 0.012
# How much lower than it is a tester reads the grid at the first level of a
# scan and at the last one: the levels it has read span another width.
READS_LOW_V = (0.03, 0.08)
_DC = re.compile(r"!\.dc V1 0 (\S+) (\S+) V2 (\S+) (\S+) (\S+)")


def _scan(tube: str, levels: np.ndarray, screen: float = 0.0) -> List[Dict]:
    """What the tester reads of a tube at these levels of the grid: every
    point of a level a little apart from the others."""
    model = load_model(tube)
    noise = np.random.default_rng(5)
    points = []
    for level, low in zip(levels, np.linspace(*READS_LOW_V, len(levels))):
        for ua in range(20, 301, 20):
            point = {"ua": float(ua),
                     "ug1": round(level - low
                                  + noise.uniform(-READING_NOISE_V, READING_NOISE_V), 3)}
            point["ia"] = round(model.ia(point["ua"], point["ug1"], screen), 2)
            if screen:
                point["ug2"] = round(screen + noise.uniform(-0.8, 0.8), 1)
                point["ig2"] = round(model.ig2(point["ua"], point["ug1"], screen), 2)
            points.append(point)
    return points


def _swept(start: float, stop: float, step: float) -> List[float]:
    """The grid voltages of a ``.dc`` sweep."""
    return [start + k * step
            for k in range(int(np.floor((stop - start) / step + 1e-9)) + 1)]


def _assert_a_curve_at_every_level(swept: List[float], points: List[Dict]) -> None:
    levels = grid_levels(points)
    assert len(swept) == len(levels)
    assert np.abs(np.array(swept) - np.array(levels)).max() < NEAR_V
    assert abs(swept[-1] - levels[-1]) < NEAR_V / 10, "the scan ends there"


class TestTheSweep:

    @pytest.mark.parametrize("first, step, count", [
        (-13.5, 1.0, 11), (-24.0, 1.0, 21), (-5.0, 0.5, 11), (-30.0, 2.0, 16),
        (-14.27, 1.04, 12)])
    def test_goes_over_the_levels(self, first: float, step: float, count: int) -> None:
        points = _scan("12AU7", first + step * np.arange(count))
        params = _extract_sweep_params(points, TOPOLOGY_TRIODE)
        _assert_a_curve_at_every_level(_swept(*(
            float(params[key]) for key in ("ug1_start", "ug1_stop", "ug1_step"))), points)

    def test_a_scan_of_one_level_is_one_curve(self) -> None:
        points = _scan("12AU7", np.array([-6.0]))
        params = _extract_sweep_params(points, TOPOLOGY_TRIODE)
        assert float(params["ug1_step"]) > 0
        assert len(_swept(*(float(params[key]) for key in (
            "ug1_start", "ug1_stop", "ug1_step")))) == 1

    def test_the_screen_stands_at_a_level_not_at_a_reading(self) -> None:
        """Of three screens the middle one: the mean of what was read of it."""
        points = [p for screen in (200.0, 225.0, 250.0)
                  for p in _scan("EL84", np.arange(-12.0, -1.0, 2.0), screen)]
        assert len({p["ug2"] for p in points}) > 3
        params = _extract_sweep_params(points, TOPOLOGY_PENTODE)
        assert float(params["ug2"]) == pytest.approx(225.0, abs=0.2)


class TestTheStepOfTheLevels:

    def test_is_that_of_most_of_them(self) -> None:
        from lm19.analysis import grid_level_step
        assert grid_level_step([-9.0, -8.03, -7.02, -6.01, -5.0]) == pytest.approx(1.01, abs=0.005)
        # (a level the scan left out is one gap, not the step)
        assert grid_level_step([-9.0, -8.0, -7.0, -5.0, -4.0]) == 1.0

    def test_one_level_has_none(self) -> None:
        from lm19.analysis import grid_level_step
        assert grid_level_step([-5.0]) is None and grid_level_step([]) is None


class TestTheFileOfTheWindow:

    def test_the_schematic_written_beside_the_model(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path) -> None:
        points = _scan("6S19P", np.arange(-24.0, -7.0, 1.0))
        window.plot_mgr.points = [{**p, "series_id": 0} for p in points]
        window.plot_mgr.render_all()
        path = tmp_path / "tube.sub"
        monkeypatch.setattr(export_manager.SpiceExportDialog, "exec",
                            lambda dialog: dialog.cb_test_schematic.setChecked(True)
                            or QDialog.DialogCode.Accepted)
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *args, **kwargs: (str(path), "")))
        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *args: None))
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: pytest.fail(text)))
        window.exports.spice()
        (schematic,) = tmp_path.glob("*.asc")
        _ua_max, _ua_step, *grid = _DC.search(
            schematic.read_text(encoding="utf-8")).groups()
        _assert_a_curve_at_every_level(_swept(*map(float, grid)), points)


def _curves_of(raw: Dict) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``(Ua, Ia)`` of each curve of a nested sweep: the anode voltage starts
    anew with every one of them."""
    ua = raw["data"][:, 0]
    (column,) = [i for i, name in enumerate(raw["variables"]) if name == "I(V1)"]
    starts = [0, *(np.flatnonzero(np.diff(ua) < 0) + 1), len(ua)]
    return [(ua[a:b], np.abs(raw["data"][a:b, column]))
            for a, b in zip(starts, starts[1:])]


@pytest.mark.ltspice
@pytest.mark.skipif(not Path(LTSPICE_EXE).exists(), reason="no LTspice here")
def test_ltspice_draws_the_measured_curves(tmp_path: Path) -> None:
    """The schematic as LTspice runs it: a curve a level, the last one among
    them, each that of the tube at its level."""
    points = _scan("6S19P", np.arange(-24.0, -7.0, 1.0))
    model, levels = load_model("6S19P"), grid_levels(points)
    path = tmp_path / "tube.sub"
    export_spice_from_model(str(path), model, tube_type="tube")
    schematic = generate_test_schematic(str(path), "tube", points, TOPOLOGY_TRIODE)
    subprocess.run([LTSPICE_EXE, "-b", schematic], timeout=60, check=False)
    curves = _curves_of(parse_raw(str(Path(schematic).with_suffix(".raw"))))
    assert len(curves) == len(levels)
    for level, (ua, ia) in zip(levels, curves):
        top = float(np.interp(250.0, ua, ia)) * 1000.0
        assert top == pytest.approx(model.ia(250.0, level), rel=0.02, abs=0.05)
