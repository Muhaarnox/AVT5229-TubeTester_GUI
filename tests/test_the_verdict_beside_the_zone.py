"""The verdict of a scan is in the language of the window, and whole somewhere.

"Strong (Ia 98%  S 129%)" stood there in every language, cut by the row it stands
in, and nothing told what it goes by.
"""
from __future__ import annotations

from typing import Dict, List

import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QLabel

from app.main_window import MainWindow
from app.ui_theme import COLOR_MID_GRAY, STYLE_BOLD, text_color_style
from app.widget_factory import OneLineLabel
from i18n_setup import available_locales, locale_override, t
from lm19.config import LampConfig, find_lamp
from lm19.constants import TOPOLOGY_PENTODE, VERDICT_GOOD, VERDICT_REPLACE, VERDICT_STRONG, VERDICT_WEAK
from lm19.quality import VERDICT_GOOD_MIN_PCT, VERDICT_STRONG_MIN_PCT, VERDICT_WEAK_MIN_PCT
from lm19.simulator.session import SimulatorSession
from tests._main_window import main_window
from tests._sim_rig import wait_for


pytestmark = pytest.mark.smoke_ui


def _points(lamp: LampConfig, share: float) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": lamp.ug2, "ig2": 5.0,
             "ia": share * (lamp.ia + (ug1 - lamp.ug1) * lamp.s + (ua - lamp.ua) / 40.0)}
            for ug1 in (lamp.ug1 - 1.0, lamp.ug1, lamp.ug1 + 1.0) for ua in (200.0, 250.0, 300.0)]


@pytest.mark.parametrize("share, word", [
    (1.25, VERDICT_STRONG), (0.95, VERDICT_GOOD), (0.6, VERDICT_WEAK), (0.3, VERDICT_REPLACE)])
def test_is_said_in_words_and_explained(window: MainWindow, share: float, word: str) -> None:
    lamp = find_lamp(window.lamps, "EL84")
    points = _points(lamp, share)
    for locale in sorted(available_locales()):
        with locale_override(locale):
            window._update_quality_label(points, lamp, {"s": share * lamp.s}, mode=TOPOLOGY_PENTODE)
            text, tip = window.quality_label.text(), window.quality_label.toolTip()
            assert text.startswith(t(f"quality.{word}")), (locale, text)
            assert tip == f"{text}\n\n" + t(
                "tip.Quality_verdict", strong=f"{VERDICT_STRONG_MIN_PCT:g}",
                good=f"{VERDICT_GOOD_MIN_PCT:g}", weak=f"{VERDICT_WEAK_MIN_PCT:g}")
    window._update_quality_label([], lamp)
    assert (window.quality_label.text(), window.quality_label.toolTip()) == ("", "")


class TestWhoseItIs:
    """The next lamp of the type was in the socket, its ID typed and its S/R/K
    measured: beside them stood "Good (Ia 80 %, S 81 %)" of the lamp before."""

    @pytest.fixture
    def said(self, window: MainWindow) -> Dict[str, str]:
        """The verdict and the S/R/K of the lamp E1, whose ID is on the panel."""
        lamp = find_lamp(window.lamps, "EL84")
        window.lamp_combo.setCurrentText("EL84")
        window.lamp_id_edit.setText("E1")
        window.records.scan = {
            "tube_type": "EL84", "lamp_id": "E1", "points": _points(lamp, 0.85),
            "srk": {"s": 0.85 * lamp.s}, "scan": {"ug2_mode": TOPOLOGY_PENTODE}}
        window._show_the_verdict_of(window.records.scan)
        self._measured(window, "E1", "S: 9.61")
        verdict = window.quality_label.text()
        assert verdict.startswith(t("quality.Good")) and window.srk_label.text() == "S: 9.61"
        return {"verdict": verdict, "srk": "S: 9.61"}

    @staticmethod
    def _measured(window: MainWindow, lamp_id: str, text: str) -> None:
        window.srk._run_is_of({}, find_lamp(window.lamps, "EL84"), lamp_id, TOPOLOGY_PENTODE)
        window._on_srk_says(text)

    def test_the_next_lamp_of_the_type_does_not_take_it(self, window: MainWindow, said: Dict[str, str]) -> None:
        window.lamp_id_edit.setText("E2")
        assert window.quality_label.text() == f"E1: {said['verdict']}"
        assert window.quality_label.toolTip().startswith(f"E1: {said['verdict']}\n")
        assert window.srk_label.text() == f"E1: {said['srk']}"
        self._measured(window, "E2", "S: 7.15")
        assert window.srk_label.text() == "S: 7.15"
        assert window.quality_label.text() == f"E1: {said['verdict']}"

    def test_its_own_id_has_it_back_as_it_was(self, window: MainWindow, said: Dict[str, str]) -> None:
        for typed in ("E", "E2", "E1"):
            window.lamp_id_edit.setText(typed)
        assert (window.quality_label.text(), window.srk_label.text()) == (said["verdict"], said["srk"])

    def test_a_tube_of_another_type_has_neither(self, window: MainWindow, said: Dict[str, str]) -> None:
        window.lamp_combo.setCurrentText("ECC83")
        window.lamp_id_edit.setText("E2")
        assert window.quality_label.text() == "" and said["srk"] not in window.srk_label.text()
        window.lamp_combo.setCurrentText("EL84")
        assert window.quality_label.text() == f"E1: {said['verdict']}"
        assert window.srk_label.text() == f"E1: {said['srk']}"

    def test_a_label_that_gives_no_verdict_says_whose_as_well(self, window: MainWindow, said: Dict[str, str]) -> None:
        # (with the current of a hot tube, or its S, it would be one heated by
        # something else)
        window.records.scan.update(srk={}, points=[
            dict(p, uh=0.0, ih=0.0, ia=0.01 * p["ia"]) for p in window.records.scan["points"]])
        window.lamp_id_edit.setText("E2")
        assert window.quality_label.text() == f"E1: {t('msg.Quality_cold')}"

    def test_with_nothing_measured_the_line_is_that_of_the_card(self, window: MainWindow) -> None:
        window.lamp_combo.setCurrentText("EL84")
        stood = window.srk_label.text()
        window.lamp_id_edit.setText("E7")
        assert window.srk_label.text() == stood and window.quality_label.text() == ""


class TestWhatTheRowHasNoRoomFor:
    """"catalogue point not mea" stood there: cut through the word, with nothing
    to say that there was more of it."""

    ELLIPSIS = "\u2026"

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_ends_in_an_ellipsis_and_the_short_phrases_do_not(self, qapp: QApplication, locale: str) -> None:
        with locale_override(locale), main_window() as window:
            window.resize(1536, 800)
            window.show()
            label = window.quality_label

            def said(text: str) -> str:
                window._say_the_verdict(text)
                QApplication.processEvents()
                assert label.text() == text and label.toolTip().startswith(f"{text}\n")
                return label.shown()

            verdict = t("msg.Quality_verdict", verdict=t(f"quality.{VERDICT_GOOD}"), ia="102", s="103")
            for phrase in (verdict, t("msg.Quality_point_not_measured"), t("msg.Quality_cold")):
                assert said(phrase) == phrase
            long = t("msg.Quality_screen_off", screen="+20 V")
            cut = said(long)
            assert cut.endswith(self.ELLIPSIS) and len(cut) > 8 and long.startswith(cut[:-1].rstrip())
            window._say_the_verdict("")
            assert label.shown() == ""

    @staticmethod
    def _picture(label: QLabel, style: str, width: int) -> QImage:
        label.setStyleSheet(style)
        label.resize(width, 20)
        return label.grab().toImage()

    @pytest.mark.parametrize("style", [STYLE_BOLD, f"{STYLE_BOLD} {text_color_style(COLOR_MID_GRAY)}"])
    def test_it_looks_like_any_other_label(self, qapp: QApplication, style: str) -> None:
        """... in the colour and the weight of its style."""
        text, wide, narrow = "Strong (Ia 102%  S 103%)", 400, 90
        ours = OneLineLabel(text)
        assert self._picture(ours, style, wide) == self._picture(QLabel(text), style, wide)
        cut = self._picture(ours, style, narrow)
        assert ours.shown().endswith(self.ELLIPSIS)
        assert cut == self._picture(QLabel(ours.shown()), style, narrow) != self._picture(QLabel(text), style, narrow)


class TestTheLineOfSRKHasItsRowForItself:

    def test_whatever_the_verdict_says(self, window: MainWindow) -> None:
        """Beside it the verdict cut the figures of the card off its end: of an
        EL84 173 pixels of 264 were left."""
        window.resize(1536, 800)
        window.show()
        window._show_srk_line("S: 11.33  R: 38.80  K: 19.00  (S: 11.0  R: 40.0  K: 19.0)" * 3)
        window._say_the_verdict("")
        QApplication.processEvents()
        alone = window.srk_label.width()
        window._say_the_verdict("Strong (Ia 102%  S 103%)")
        QApplication.processEvents()
        assert window.srk_label.width() == alone > 0
        assert window.quality_label.width() > 0


class TestAMeasurementRemembersItsLamp:

    def _id_typed_meanwhile(self, window: MainWindow) -> str:
        window.lamp_id_edit.setText("the next")
        return window.srk_label.text()

    def test_an_s_r_k_by_its_button(self, window: MainWindow, tester: SimulatorSession, told: List[tuple]) -> None:
        window.lamp_id_edit.setText("E1")
        window._measure_srk()
        wait_for(lambda: window._hw_busy_reason() is not None)
        assert self._id_typed_meanwhile(window).startswith("E1: ")
        window._on_reset_all_clicked()
        wait_for(lambda: window._hw_busy_reason() is None, 20.0)

    @pytest.mark.timeout(60)        # (a scan and the S, R and K after it, to their end)
    @pytest.mark.parametrize("of_its_own", [False, True])
    def test_that_of_a_scan(self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
                            of_its_own: bool) -> None:
        window.lamp_id_edit.setText("E1")
        window.srk_measure_separately.setChecked(of_its_own)
        for name, value in (("ua_start", 200), ("ua_stop", 250), ("ua_step", 50), ("ug1_start", -10),
                            ("ug1_stop", -8), ("ug1_step", 2), ("ug2_start", 200), ("ug2_stop", 200)):
            getattr(window, name).setValue(value)
        window._run_scan()
        wait_for(lambda: window.srk.lamp_id_of_run == "E1", 20.0)
        assert self._id_typed_meanwhile(window).startswith("E1: ")
        wait_for(lambda: window.records.scan is not None and "srk" in window.records.scan
                 and window._hw_busy_reason() is None, 40.0)
        assert window.records.scan["lamp_id"] == "E1"
        assert window.quality_label.text().startswith("E1: ")
