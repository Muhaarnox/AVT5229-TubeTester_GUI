"""A point the optimizer offers is said one way wherever it is offered.

The status of a run, the line of the point applied, the box beside the cursor and
the list each wrote the point in its own words: volts and watts in Latin letters
in one line of a label and translated in the next, the load rounded to a tenth of
a kilohm, a bias of four hundredths of a volt as "-0.0 V", the dissipation at the
very limit of the card as less than it - and no word of the screen voltage the
panel was put at. The lines of the status were drawn as one paragraph.
"""
from __future__ import annotations

import re
from typing import List

import pytest
from PySide6.QtWidgets import QApplication

from app.amp_control_panel import AmpControlPanel
from app.amplifier_controller import AmplifierController
from app.optimizer_top_n_dialog import OptimizerTopNDialog
from app.stage_text import point_figures, point_takes, point_text
from i18n_setup import available_locales, locale_override, t
from lm19.amplifier.constants import CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE
from lm19.label_formats import as_set
from lm19.optimizer import OptimizerResult, OptPoint
from tests._main_window import lines_drawn, window_after_a_run

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
# a triode next to its limit, biased next to zero, at a load between two tenths
POINT = OptPoint(ub=250.5, ug2=0.0, ug1=-0.04, ra=6.04, thd=1.52, hd2=1.5, hd3=0.2,
                 pout_mw=1800.0, pa_mw=2750.0, ia_0=11.0, ua_0=250.0, amp_class="A",
                 max_swing=4.0, half_swing=3.25)
SCREEN_V = 220.0
# a figure with the unit of a volt, a watt or a kilohm in Latin letters
LATIN_UNIT = re.compile(r"\d ?(?:V|W|k\S)\b")


def _with_a_screen() -> OptPoint:
    return OptPoint(**{**vars(POINT), "ug2": SCREEN_V, "pg2_mw": 1100.0})


@pytest.fixture
def panel(qapp: QApplication) -> AmpControlPanel:
    return AmpControlPanel()


def _told(panel: AmpControlPanel, point: OptPoint) -> AmplifierController:
    """The tab of a window whose run has ended with ``point`` the best."""
    window = window_after_a_run(panel=panel)
    window.optimizer.check_of = lambda _point: ""
    window.optimizer._on_finished(OptimizerResult(grid_points=[point], pareto_front=[point],
                                                  best=point))
    return window


class TestTheStatusOfARun:

    @pytest.mark.parametrize("locale", available_locales())
    def test_the_point_applied_reads_as_the_point_offered(
            self, panel: AmpControlPanel, locale: str) -> None:
        with locale_override(locale):
            window = _told(panel, POINT)
            window.optimizer.apply_best()
            said = point_text(POINT, CIRCUIT_SE, t)
            lines = lines_drawn(panel.optimizer.opt_status_label)
            applied = t("amp.opt_applied", point=said)
        # each a line of its own, and the last one that of the point applied
        assert said in lines[:-1] and lines[-1] == applied

    def test_its_units_are_of_one_language(self, panel: AmpControlPanel) -> None:
        with locale_override("ru"):
            _told(panel, POINT).optimizer.apply_best()
            text = "\n".join(lines_drawn(panel.optimizer.opt_status_label))
        assert "250.5" in text and LATIN_UNIT.findall(text) == []

    def test_by_what_its_figures_are_and_what_it_takes(self, panel: AmpControlPanel) -> None:
        _told(panel, POINT)
        lines = lines_drawn(panel.optimizer.opt_status_label)
        assert lines[0].endswith(point_figures(POINT, CIRCUIT_SE, t))
        assert point_takes(POINT, t) in lines
        assert t("amp.opt_point_pa", sign="=", watts="2.75") in point_takes(POINT, t)

    def test_the_panel_set_by_hand_from_it_is_the_panel_it_sets(
            self, panel: AmpControlPanel) -> None:
        _told(panel, POINT).optimizer.apply_best()
        fields = (panel.ub_spin, panel.ra_spin, panel.ug1_spin, panel.swing_spin)
        assert [field.value() for field in fields] == [250.5, 6.04, -0.04, 3.25]
        said = lines_drawn(panel.optimizer.opt_status_label)[-1]
        for field in fields:
            assert f"={as_set(field.value())}" in said

    def test_the_screen_voltage_of_the_point_is_named(self, panel: AmpControlPanel) -> None:
        """... the panel is put at it with the rest."""
        window = _told(panel, _with_a_screen())
        window.optimizer._put_on_the_panel = lambda *_point: True
        window.optimizer.apply_best()
        assert t("amp.opt_point_ug2", ug2="220") in lines_drawn(panel.optimizer.opt_status_label)[-1]


class TestTheListOfThem:

    @staticmethod
    def _cells(point: OptPoint) -> List[str]:
        table = OptimizerTopNDialog([point]).table
        return [table.item(0, column).text() for column in range(table.columnCount())]

    def test_it_holds_what_the_fields_do(self, qapp: QApplication) -> None:
        cells = self._cells(POINT)
        assert {"250.50 V", "-0.04 V", "6.04 k" + chr(0x3A9), "3.25 V", "2.75 W"} <= set(cells)

    def test_a_bias_of_nothing_is_not_below_zero(self, qapp: QApplication) -> None:
        """... as rounding a hair below it to the step of the field leaves it."""
        point = OptPoint(**{**vars(POINT), "ug1": round(-0.004, 2)})
        assert "0.00 V" in self._cells(point)
        assert "Ug1=0V" in point_text(point, CIRCUIT_SE, t)

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_PP, CIRCUIT_CF])
    def test_every_header_says_what_it_is(self, qapp: QApplication, circuit: str) -> None:
        table = OptimizerTopNDialog([POINT], circuit=circuit).table
        tips = [table.horizontalHeaderItem(column).toolTip()
                for column in range(table.columnCount())]
        assert all(tips) and len(set(tips)) == len(tips)
        # ... in words, not by a key that stands in no language file
        assert [tip for tip in tips if tip.startswith("amp.")] == []

    def test_the_rows_are_numbered_once(self, qapp: QApplication) -> None:
        dialog = OptimizerTopNDialog([POINT])
        assert dialog.table.horizontalHeaderItem(0).text() == "#"
        assert dialog.table.verticalHeader().isHidden()
