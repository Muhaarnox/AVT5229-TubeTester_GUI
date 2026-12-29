"""A run that goes past the card of its tube begins at the word of the user.

A scan to 250 V of an ECC88 of 130 asked; its S/R/K went to 248 V without a
word, and a Health test to 260. A pentode on the anode of its other system was
scanned to curves of 0 mA with its screen taking the whole current, and a Health
test went by the plan of the first tube of its list, whatever stood in the
socket.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from app.card_questions import may_go_above_the_card, may_leave_its_anode
from app.main_window import MainWindow
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.config import find_lamp, load_lamps
from lm19.health import compute_shifted_r_center, default_deltas, r_step_top
from lm19.health_planning import compute_planned_steps
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import stands
from tests._card_tube import CardTube, Connected, every_card, health_test_of
from tests._sim_rig import window_on_a_tester

# (what a box only tells)

CARDS = every_card()
# A tube of 130 V, and a pentode whose own anode is the second.
LOW_VOLTAGE, OF_THE_SECOND_ANODE = "ECC88", "ECL82P"


class _Asked(List[str]):
    """The questions a run began with; *says* - how they are answered."""

    says = QMessageBox.No


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> _Asked:
    heard = _Asked()

    def question(_parent: object, _title: str, text: str, *_more: object) -> object:
        heard.append(text)
        return heard.says

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    return heard


@pytest.fixture
def low_voltage(window: MainWindow) -> Iterator[SimulatorSession]:
    """The window on a tester with a warm ECC88."""
    with window_on_a_tester(window, LOW_VOLTAGE) as session:
        yield session


@pytest.fixture
def second_anode(window: MainWindow) -> Iterator[SimulatorSession]:
    with window_on_a_tester(window, OF_THE_SECOND_ANODE) as session:
        yield session


def _above(tube: str, top: float) -> str:
    limit = find_lamp(load_lamps(), tube).ua_max_limit
    return t("msg.Ua_above_the_card", tube=tube, top=f"{top:g}", limit=f"{limit:g}")


def _runs(window: MainWindow) -> bool:
    return window._hw_busy_reason() is not None


def _nothing_was_sent(session: SimulatorSession) -> bool:
    return stands(session)["Ua"] == 0 and stands(session)["Ug2"] == 0


def _set(window: MainWindow, **fields: float) -> None:
    for name, value in fields.items():
        getattr(window, name).setValue(value)


# ── what the program proposes by itself ────────────────────────────────


class TestWhatIsProposedStaysWithinTheCard:

    @pytest.mark.parametrize("of", CARDS, ids=str)
    def test_the_step_of_r_of_a_health_test(self, of: Connected) -> None:
        """Around the voltage of the card, and it went by half of itself above
        it: 262 V on tubes of 250."""
        card = of.card
        ua = min(card.ua, card.ua_reach)
        step, *_ = default_deltas(AppConfig(), ua, card.ug1, card.ug2)
        centre, _method = compute_shifted_r_center(ua, step, r_step_top(card, ua))
        assert centre + step <= card.ua_reach + 1e-6
        assert centre - step > 0.0

    def test_the_window_says_where_the_step_of_r_goes(self, window: MainWindow) -> None:
        """Beside the plan, before the test: at the top of its card a tube has
        one side left to step to."""
        limit = find_lamp(load_lamps(), LOW_VOLTAGE).ua_max_limit
        tab = window.health_tab
        tab.tube_combo.setCurrentText(LOW_VOLTAGE)
        tab.plan.ua_target.setValue(limit)
        step = tab.plan.delta_ua.value()
        assert t("health.Plan_warn_shifted_r", center=int(limit - step), low=int(limit - 2 * step),
                 high=int(limit)) in tab.plan.validation_label.text()

    def test_a_health_test_steps_where_its_plan_says(self) -> None:
        """The same at the most the card gives: neither goes a volt above."""
        of = next(of for of in CARDS if of.card.tube_type == LOW_VOLTAGE)
        top, cfg = of.card.ua_max_limit, AppConfig()
        # the current of the card, held at the higher voltage
        bias = of.point.ug1 - (top - of.point.ua) / of.point.k
        told: List[Tuple[str, int]] = []
        health_test_of(of._replace(point=replace(of.point, ug1=bias)), CardTube(of.card, of.point),
                       cfg=cfg, ua=top, told=told)
        sent = {value for name, value in told if name == "Ua"}
        step, *_ = default_deltas(cfg, top, bias, 0.0)
        planned = {taken["ua"] for taken in compute_planned_steps(
            plan={"op": {"ua": top, "ug1": bias}, "srk": {"delta_ua": step, "points": 3}},
            lamp=of.card, emission_enabled=False, uh_ratio_default=0.8, cfg=cfg)}
        assert planned == {top - 2 * step, top}
        assert planned <= sent and max(sent) == top

    def test_there_are_cards_it_would_have_gone_above(self) -> None:
        """(the ones named above are not all of a kind)"""
        assert [of for of in CARDS if of.card.ua_max_limit and of.card.ua + 10.0 > of.card.ua_max_limit]

    def test_a_plan_the_user_has_let_go_above_it_has_the_range_of_the_tester(self) -> None:
        card = find_lamp(load_lamps(), LOW_VOLTAGE)
        assert r_step_top(card, 250.0) == 300.0
        assert r_step_top(card, card.ua) == card.ua_max_limit == 130.0


# ── a voltage above the card ───────────────────────────────────────────


class TestAVoltageAboveTheCard:

    @pytest.mark.parametrize("says, begins", [(QMessageBox.No, False), (QMessageBox.Yes, True)], ids=["no", "yes"])
    def test_of_s_r_and_k(self, window: MainWindow, low_voltage: SimulatorSession, asked: _Asked,
                          told: List[tuple], says: QMessageBox.StandardButton, begins: bool) -> None:
        asked.says = says
        _set(window, zone_ua_min=228.0, zone_ua_max=248.0, zone_ug1_min=-3.2, zone_ug1_max=-2.8)
        window._measure_srk()
        assert asked == [_above(LOW_VOLTAGE, 248.0)]
        assert _runs(window) is begins
        if not begins:
            assert _nothing_was_sent(low_voltage)
        window._on_reset_all_clicked()

    def test_of_s_r_and_k_after_a_scan_it_is_asked_with_the_scan(
            self, window: MainWindow, low_voltage: SimulatorSession, asked: _Asked) -> None:
        """One question for the two: the second would come when nobody sits
        there any more."""
        window.srk_measure_separately.setChecked(True)
        _set(window, ua_start=50, ua_stop=100, ua_step=25, zone_ua_min=228.0, zone_ua_max=248.0)
        window._run_scan()
        assert asked == [_above(LOW_VOLTAGE, 248.0)] and not _runs(window)

    @pytest.mark.parametrize("asked_about, raised_to, measured", [
        (None, 248.0, False), (None, 125.0, True), (200.0, 248.0, False), (248.0, 248.0, True)],
        ids=["above the card", "within the card", "above what was asked about", "what was asked about"])
    def test_a_zone_raised_as_the_scan_runs_is_not_measured_by_itself(
            self, window: MainWindow, low_voltage: SimulatorSession, asked: _Asked,
            monkeypatch: pytest.MonkeyPatch, asked_about: Optional[float], raised_to: float,
            measured: bool) -> None:
        """Nobody is there to be asked any more: the S/R/K comes from the scan,
        and the line says why."""
        asked.says = QMessageBox.Yes
        by_itself = MagicMock()
        monkeypatch.setattr(window.srk, "measure_after_scan", by_itself)
        monkeypatch.setattr(window.scan_ctrl, "start_scan", MagicMock())
        window.srk_measure_separately.setChecked(True)
        _set(window, ua_start=50, ua_stop=100, ua_step=25, zone_ua_min=80.0, zone_ua_max=asked_about or 100.0)
        window._run_scan()
        assert asked == ([] if asked_about is None else [_above(LOW_VOLTAGE, asked_about)])
        _set(window, zone_ua_max=raised_to)
        window._on_scan_finished([
            {"ua": ua, "ug1": ug1, "ug2": 0.0, "ia": 20.0 + ua / 10.0 + 8.0 * ug1, "ig2": 0.0, "uh": 6.3, "ih": 0.3}
            for ug1 in (-2.0, -1.0) for ua in (50.0, 75.0, 100.0)])
        assert by_itself.called is measured
        assert (t("srk.Not_measured_above_the_card") in window.srk_label.text()) is not measured

    def test_a_scan_within_it_asks_nothing(self, window: MainWindow, low_voltage: SimulatorSession,
                                           asked: _Asked) -> None:
        window.srk_measure_separately.setChecked(False)
        _set(window, ua_start=50, ua_stop=100, ua_step=25, ug1_start=-6, ug1_stop=-4, ug1_step=1,
             zone_ua_max=248.0)
        window._run_scan()
        assert asked == [] and _runs(window)
        window._on_reset_all_clicked()

    @pytest.mark.parametrize("says, begins", [(QMessageBox.No, False), (QMessageBox.Yes, True)], ids=["no", "yes"])
    def test_of_a_health_test(self, window: MainWindow, low_voltage: SimulatorSession, asked: _Asked,
                              told: List[tuple], says: QMessageBox.StandardButton, begins: bool) -> None:
        asked.says = says
        tab = window.health_tab
        tab.tube_combo.setCurrentText(LOW_VOLTAGE)
        tab.plan.ua_target.setValue(250.0)
        tab.plan.ug1_target.setValue(-9.0)
        tab._start_test()
        assert asked == [_above(LOW_VOLTAGE, 250.0)]
        assert _runs(window) is begins
        if not begins:
            assert _nothing_was_sent(low_voltage)
        window._on_reset_all_clicked()


# ── a scan nobody has named, and one that did not begin ────────────────


class TestAScanOfATubeWithoutAnId:
    """Filed as L1 without a word, the scan of a nameless tube stood in
    Compare in the place of the real L1, and paired for it."""

    @pytest.mark.parametrize("says, begins", [(QMessageBox.No, False), (QMessageBox.Yes, True)], ids=["no", "yes"])
    def test_is_asked_about(self, window: MainWindow, low_voltage: SimulatorSession, asked: _Asked,
                            told: List[tuple], says: QMessageBox.StandardButton, begins: bool) -> None:
        asked.says = says
        window.srk_measure_separately.setChecked(False)
        _set(window, ua_start=50, ua_stop=100, ua_step=25)
        window.lamp_panel.lamp_id_edit.setText("  ")
        window._run_scan()
        assert asked == [t("msg.No_lamp_id_of_a_record", id="L1")]
        assert _runs(window) is begins
        # (said yes to, it stands where it is seen)
        assert window.lamp_panel.lamp_id_edit.text().strip() == ("L1" if begins else "")
        window._on_reset_all_clicked()

    def test_one_that_has_it_is_not(self, window: MainWindow, low_voltage: SimulatorSession, asked: _Asked) -> None:
        window.srk_measure_separately.setChecked(False)
        _set(window, ua_start=50, ua_stop=100, ua_step=25)
        window.lamp_panel.lamp_id_edit.setText("B7")
        window._run_scan()
        assert asked == [] and _runs(window)
        window._on_reset_all_clicked()


def test_a_scan_that_fails_before_it_begins_is_not_under_way(
        window: MainWindow, low_voltage: SimulatorSession, asked: _Asked, monkeypatch: pytest.MonkeyPatch) -> None:
    """With an error of the program in the drawing of the plots there was no
    scan, and "another measurement is running" to every other run."""
    monkeypatch.setattr(window.plot_mgr, "render_all", MagicMock(side_effect=RuntimeError("a slip")))
    paused: List[bool] = []
    monkeypatch.setattr(window.conn_mgr, "set_poller_active", paused.append)
    with pytest.raises(RuntimeError, match="a slip"):
        window._run_scan()
    assert window._hw_busy_reason() is None and paused == [False, True]
    assert _nothing_was_sent(low_voltage)


# ── a card without a limit ─────────────────────────────────────────────


class TestACardThatGivesNoLimit:
    """Under a slip in its name the limit of a 6N3P was none: the run was held
    to the 12.5 W the program has for a tube without a card, and took one of
    1.5 W to 8.4."""

    STARTS = {"a scan": lambda window: window._run_scan(),
              "S/R/K": lambda window: window._measure_srk(),
              "a Health test": lambda window: window.health_tab._start_test()}

    @staticmethod
    def _without_a_limit(window: MainWindow, tube: str) -> None:
        window.lamps = [replace(lamp, pa_max=None) if lamp.tube_type == tube else lamp for lamp in window.lamps]
        window.health_tab.tube_combo.setCurrentText(tube)

    @pytest.mark.parametrize("says, begins", [(QMessageBox.No, False), (QMessageBox.Yes, True)], ids=["no", "yes"])
    @pytest.mark.parametrize("what", sorted(STARTS))
    def test_is_asked_about(self, window: MainWindow, low_voltage: SimulatorSession, asked: _Asked,
                            told: List[tuple], what: str, says: QMessageBox.StandardButton, begins: bool) -> None:
        asked.says = says
        window.srk_measure_separately.setChecked(False)
        _set(window, ua_start=50, ua_stop=100, ua_step=25, zone_ua_min=80.0, zone_ua_max=100.0)
        self._without_a_limit(window, LOW_VOLTAGE)
        self.STARTS[what](window)
        assert asked[:1] == [t("msg.No_limit_in_the_card", tube=LOW_VOLTAGE, limits="Pa_max",
                               menu=t("menu.Reload_lamp_config"))]
        assert _runs(window) is begins
        if not begins:
            assert len(asked) == 1 and _nothing_was_sent(low_voltage)
        window._on_reset_all_clicked()


# ── a pentode without its own anode ────────────────────────────────────


class TestAnAnodeOfTheOtherSystem:

    @staticmethod
    def _question(window: MainWindow) -> str:
        return t("msg.Run_not_on_its_anode", tube=OF_THE_SECOND_ANODE, own=2, chosen=1)

    def test_a_scan(self, window: MainWindow, second_anode: SimulatorSession, asked: _Asked) -> None:
        window.anode_group.button(1).setChecked(True)
        window._run_scan()
        assert asked == [self._question(window)] and not _runs(window)
        assert _nothing_was_sent(second_anode)

    def test_s_r_and_k(self, window: MainWindow, second_anode: SimulatorSession, asked: _Asked) -> None:
        window.anode_group.button(1).setChecked(True)
        window._measure_srk()
        assert asked == [self._question(window)] and not _runs(window)

    def test_a_health_test(self, window: MainWindow, second_anode: SimulatorSession, asked: _Asked,
                           told: List[tuple]) -> None:
        tab = window.health_tab
        tab.tube_combo.setCurrentText(OF_THE_SECOND_ANODE)
        tab.lamp_panel.anode_group.button(1).setChecked(True)
        tab._start_test()
        assert asked == [self._question(window)] and not _runs(window)

    def test_on_its_own_there_is_nothing_to_ask(self, window: MainWindow, second_anode: SimulatorSession,
                                                asked: _Asked) -> None:
        window.anode_group.button(2).setChecked(True)
        window._run_scan()
        assert asked == [] and _runs(window)
        window._on_reset_all_clicked()


class TestWhereThereIsNothingToAsk:

    @pytest.mark.parametrize("of", CARDS, ids=str)
    def test_a_run_within_the_card(self, qapp: QApplication, asked: _Asked, of: Connected) -> None:
        above = QWidget()
        assert may_go_above_the_card(above, of.card, of.card.ua_reach)
        assert may_leave_its_anode(above, of.card, of.card.measuring_anode)
        assert asked == []

    def test_a_tube_without_a_card(self, qapp: QApplication, asked: _Asked) -> None:
        above = QWidget()
        assert may_go_above_the_card(above, None, 300.0) and may_leave_its_anode(above, None, 2)
        assert asked == []


# ── one socket, two choices of a tube ──────────────────────────────────


class TestAnotherTubeIsChosenForAScan:
    """An EL84 warmed up on the Measure tab was tested by the plan and the
    limits of the 6AC7 the list of the Health tab begins with."""

    @pytest.fixture
    def other(self, window: MainWindow, low_voltage: SimulatorSession) -> str:
        window.health_tab.tube_combo.setCurrentText("ECC82")
        return t("health.Another_tube_chosen", tube="ECC82", other=LOW_VOLTAGE, tab=t("tab.Measure"))

    def test_it_asks_and_nothing_begins(self, window: MainWindow, low_voltage: SimulatorSession, other: str,
                                        asked: _Asked, told: List[tuple]) -> None:
        window.health_tab._start_test()
        assert asked[0] == other and len(asked) == 1
        assert not _runs(window) and _nothing_was_sent(low_voltage)

    def test_what_was_answered_is_not_asked_again(self, window: MainWindow, low_voltage: SimulatorSession,
                                                  other: str, asked: _Asked, told: List[tuple]) -> None:
        """A box of one type is tested tube by tube."""
        tab = window.health_tab
        card = find_lamp(window.lamps, "ECC82")
        asked.says = QMessageBox.Yes
        assert tab._may_test_this_tube(card) and asked == [other]
        assert tab._may_test_this_tube(card) and asked == [other]
        # ... but once something of it has changed
        tab.plan.ua_target.setValue(310.0 if card.ua_max_limit else 200.0)
        tab._may_test_this_tube(card)
        assert asked[1] == other

    def test_a_no_is_asked_again(self, window: MainWindow, low_voltage: SimulatorSession, other: str,
                                 asked: _Asked) -> None:
        tab, card = window.health_tab, find_lamp(window.lamps, "ECC82")
        assert not tab._may_test_this_tube(card)
        assert not tab._may_test_this_tube(card)
        assert asked == [other, other]

    def test_of_the_same_tube_there_is_nothing_to_ask(self, window: MainWindow, low_voltage: SimulatorSession,
                                                      asked: _Asked) -> None:
        window.health_tab.tube_combo.setCurrentText(LOW_VOLTAGE)
        assert window.health_tab._may_test_this_tube(find_lamp(window.lamps, LOW_VOLTAGE))
        assert asked == []
