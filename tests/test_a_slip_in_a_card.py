"""A slip in the card of one tube costs that tube, and nothing else.

``lamps.json`` is edited by hand. The name of one field typed wrong in the card
of one tube left the program without all of them, with "'type'" for an
explanation; the list of Compare was emptied along with them, and stayed empty
when the slip had been put right.

Read anew, the cards also put the first tube of the list in the place of the
one chosen: its heater, its ranges and its limits, and its stage in the place
of the one the user had set.
"""
from __future__ import annotations

import json
import logging
import shutil
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import pytest
from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox

from app.main import _StartupWarningCollector
from app.main_window import MainWindow
from i18n_setup import t
from lm19 import config
from lm19.config import (
    CARD_FIELD_IMPOSSIBLE, CARD_FIELD_MISSING, CARD_FIELD_NOT_A_NUMBER, CARD_FIELD_NOT_AN_OBJECT,
    CARD_FIELD_UNKNOWN, CARD_LIMIT_MISSING, CARD_PROBLEMS, CARD_WORD_UNKNOWN, DEFAULT_LIMITS, LampsFileError, find_lamp,
    load_lamps, read_lamp_cards,
)
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from tests._fixtures import make_triode_points
from tests._main_window import trigger_menu_action

SHIPPED = Path(config.__file__).resolve().parents[1] / "config"
# a pentode, a double triode, and a tube of two unlike systems
PENTODE, DOUBLE, COMPOUND = "KT88", "ECC83", "ECL82P"
KEPT = "EL84"
NOT_NUMBERS = ("250,5", [1], {"v": 1}, True, float("nan"))


class Cards:
    """The cards the program comes with, in a folder of the test."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / "config" / "lamps.json"
        self._whole = self.path.read_bytes()

    def data(self) -> Dict:
        return json.loads(self._whole.decode("utf-8"))

    def card(self, tube: str) -> Dict:
        return next(card for card in self.data()["lamps"] if card["type"] == tube)

    def write(self, data: object) -> None:
        self.path.write_text(json.dumps(data), encoding="utf-8")

    def spoil(self, tube: str, spoilt: Callable[[Dict], object]) -> None:
        """The file with the card of *tube* put through *spoilt*."""
        data = self.data()
        spoilt(next(card for card in data["lamps"] if card["type"] == tube))
        self.write(data)

    def put_right(self) -> None:
        self.path.write_bytes(self._whole)


@pytest.fixture
def cards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cards:
    (tmp_path / "config").mkdir()
    for name in ("lamps.json", "device.json"):
        shutil.copy(SHIPPED / name, tmp_path / "config" / name)
    monkeypatch.setattr(config, "_resolve_paths", lambda: tmp_path)
    return Cards(tmp_path)


def _figures(card: Dict, place: Tuple[str, ...] = ()) -> Iterator[Tuple[str, ...]]:
    """Where the numbers of a card stand."""
    for key, value in card.items():
        if isinstance(value, dict):
            yield from _figures(value, place + (key,))
        elif isinstance(value, (int, float)):
            yield place + (key,)


def _at(place: Tuple[str, ...], value: object) -> Callable[[Dict], None]:
    def put(card: Dict) -> None:
        for key in place[:-1]:
            card = card[key]
        card[place[-1]] = value
    return put


class TestTheReadingOfTheCards:

    def test_the_cards_the_program_comes_with_have_none(self) -> None:
        lamps, problems = read_lamp_cards()
        shipped = json.loads((SHIPPED / "lamps.json").read_text(encoding="utf-8"))["lamps"]
        assert problems == []
        assert [lamp.tube_type for lamp in lamps] == [card["type"] for card in shipped]
        assert len(lamps) > 50

    @pytest.mark.parametrize("tube", [PENTODE, DOUBLE, COMPOUND])
    def test_a_number_that_is_none_costs_its_tube_alone(self, cards: Cards, tube: str) -> None:
        """Every number the card has, with everything a hand can put there."""
        few = [cards.card(one) for one in (KEPT, tube, "EL34")]
        figures = list(_figures(few[1]))
        assert len(figures) > 15
        for place in figures:
            for wrong in NOT_NUMBERS:
                spoilt = json.loads(json.dumps(few))
                _at(place, wrong)(spoilt[1])
                cards.write({"lamps": spoilt})
                lamps, problems = read_lamp_cards()
                assert [lamp.tube_type for lamp in lamps] == [KEPT, "EL34"], (place, wrong)
                (problem,) = problems
                assert (problem.tube, problem.field) == (tube, ".".join(place)), (place, wrong)
                assert problem.problem in CARD_PROBLEMS and problem.card_is_lost
                assert problem.value == repr(wrong)

    @pytest.mark.parametrize("spoilt, field, problem", [
        (lambda card: card.pop("ua"), "ua", CARD_FIELD_MISSING),
        (lambda card: card.pop("ug1"), "ug1", CARD_FIELD_MISSING),
        (lambda card: card.pop("ug2"), "ug2", CARD_FIELD_MISSING),
        (lambda card: card.update({"topology": "penthode"}), "topology", CARD_WORD_UNKNOWN),
        (lambda card: card.update({"topology": [TOPOLOGY_PENTODE]}), "topology", CARD_WORD_UNKNOWN),
        (lambda card: card.update(limits=[300]), "limits", CARD_FIELD_NOT_AN_OBJECT),
        (lambda card: card.update(ranges="wide"), "ranges", CARD_FIELD_NOT_AN_OBJECT),
        (lambda card: card.update(ranges={"ua": 300}), "ranges.ua", CARD_FIELD_NOT_AN_OBJECT),
        (lambda card: card.update(ranges={"ua": {"max": "wide"}}), "ranges.ua.max",
         CARD_FIELD_NOT_A_NUMBER),
        (lambda card: card.update({TOPOLOGY_TRIODE_CONNECTED: 5}), TOPOLOGY_TRIODE_CONNECTED,
         CARD_FIELD_NOT_AN_OBJECT),
        (lambda card: card.update(anodes=2, anode_default=3), "anode_default", CARD_WORD_UNKNOWN),
    ])
    def test_the_field_and_the_slip_are_named(
            self, cards: Cards, spoilt: Callable, field: str, problem: str) -> None:
        cards.spoil(PENTODE, spoilt)
        lamps, problems = read_lamp_cards()
        assert find_lamp(lamps, PENTODE) is None and len(lamps) == len(cards.data()["lamps"]) - 1
        assert [(one.tube, one.field, one.problem) for one in problems] == [(PENTODE, field, problem)]

    def test_a_slip_in_the_word_type_leaves_the_tube_to_be_found(self, cards: Cards) -> None:
        cards.spoil(PENTODE, lambda card: card.update(tipe=card.pop("type")))
        _lamps, problems = read_lamp_cards()
        assert [one.field for one in problems] == ["type"] and PENTODE in problems[0].tube
        number = [card["type"] for card in cards.data()["lamps"]].index(PENTODE) + 1
        assert f"#{number}" in problems[0].tube

    def test_a_card_that_is_no_card(self, cards: Cards) -> None:
        cards.write({"lamps": [5, None, cards.card(KEPT), {}]})
        lamps, problems = read_lamp_cards()
        assert [lamp.tube_type for lamp in lamps] == [KEPT]
        assert [one.tube for one in problems] == ["#1", "#2", "#4"]

    def test_a_name_the_program_does_not_know_is_said_and_the_card_stays(self, cards: Cards) -> None:
        """A limit under a mistyped name is no limit."""
        cards.spoil(PENTODE, lambda card: card.update(Pa_maxx=35.0, _note="bench"))
        lamps, problems = read_lamp_cards()
        assert find_lamp(lamps, PENTODE) is not None
        assert [(one.tube, one.field, one.problem, one.card_is_lost) for one in problems] == [
            (PENTODE, "Pa_maxx", CARD_FIELD_UNKNOWN, False)]

    @pytest.mark.parametrize("tube", [PENTODE, DOUBLE, COMPOUND])
    def test_the_case_of_a_name_makes_no_difference(self, cards: Cards, tube: str) -> None:
        """All of them stand in small letters but three: ``pa_max`` was no
        limit, and a tube of 1.5 W was taken to 8.4."""
        whole = find_lamp(load_lamps(), tube)
        for spelt in (str.lower, str.upper):
            cards.spoil(tube, lambda card: [card.update({spelt(name): card.pop(name)}) for name in list(card)])
            lamps, problems = read_lamp_cards()
            assert problems == [] and find_lamp(lamps, tube) == whole
        assert whole.pa_max

    def test_of_a_name_typed_twice_the_right_one_holds(self, cards: Cards) -> None:
        cards.spoil(PENTODE, lambda card: card.update(pa_max=1.0))
        assert find_lamp(load_lamps(), PENTODE).pa_max == cards.card(PENTODE)["Pa_max"] > 1.0

    @pytest.mark.parametrize("tube", [PENTODE, DOUBLE, COMPOUND])
    def test_a_figure_below_nothing_costs_the_card(self, cards: Cards, tube: str) -> None:
        """... all but the bias of the grid: a screen of -0.2 W had no limit."""
        card = cards.card(tube)
        figures = [place for place in _figures(card) if "ug1" not in place]
        assert len(figures) > 12 and card["ug1"] < 0
        for place in figures:
            spoilt = json.loads(json.dumps(card))
            _at(place, -0.2)(spoilt)
            cards.write({"lamps": [spoilt, cards.card(KEPT)]})
            lamps, (problem,) = read_lamp_cards()
            assert [lamp.tube_type for lamp in lamps] == [KEPT], place
            assert (problem.field, problem.problem) == (".".join(place), CARD_FIELD_IMPOSSIBLE)

    @pytest.mark.parametrize("place", [("ug1",), (TOPOLOGY_TRIODE_CONNECTED, "ug1")])
    def test_so_does_a_bias_without_its_minus(self, cards: Cards, place: Tuple[str, ...]) -> None:
        """7.3 for -7.3: the test was planned at 0 V, led an EL84 to 18.7 W of 12
        and ended by the protection."""
        cards.spoil(PENTODE, _at(place, 7.3))
        lamps, (problem,) = read_lamp_cards()
        assert find_lamp(lamps, PENTODE) is None
        assert (problem.field, problem.problem, problem.value) == (".".join(place), CARD_FIELD_IMPOSSIBLE, "7.3")

    @pytest.mark.parametrize("given, field, slip", [
        ({"ranges": {"ua": {"min": 200, "max": 100, "step": 10}}}, "ranges.ua.max", CARD_FIELD_IMPOSSIBLE),
        ({"ranges": {"ua": {"step": 5}}}, "ranges.ua.max", CARD_FIELD_MISSING),
        ({"anodes": 0}, "anodes", CARD_WORD_UNKNOWN), ({"anodes": 1.5}, "anodes", CARD_WORD_UNKNOWN)])
    def test_so_do_a_range_and_a_number_of_anodes_that_are_none(
            self, cards: Cards, given: Dict, field: str, slip: str) -> None:
        cards.spoil(PENTODE, lambda card: card.update(given))
        lamps, (problem,) = read_lamp_cards()
        assert find_lamp(lamps, PENTODE) is None and (problem.field, problem.problem) == (field, slip)

    def test_a_limit_above_that_of_the_tester_is_that_of_the_tester(self, cards: Cards) -> None:
        cards.spoil(PENTODE, lambda card: card.update(limits={"ua_max": 500, "ug2_max": 120}))
        lamps, problems = read_lamp_cards()
        limits = find_lamp(lamps, PENTODE).limits
        assert problems == [] and (limits["ua_max"], limits["ug2_max"]) == (DEFAULT_LIMITS["ua_max"], 120.0)

    @pytest.mark.parametrize("field, level", [("uh", 63), ("ih", 760)])
    def test_so_does_a_heater_the_tester_does_not_give(self, cards: Cards, field: str, level: float) -> None:
        """63 for 6.3 stood in the field of the heater as 15 V, the most there
        is; and a current is in amperes."""
        cards.spoil(PENTODE, lambda card: card.update({field: level}))
        lamps, (problem,) = read_lamp_cards()
        assert find_lamp(lamps, PENTODE) is None
        assert (problem.field, problem.problem, problem.value) == (field, CARD_FIELD_IMPOSSIBLE, str(level))

    @pytest.mark.parametrize("tube, gives_none", [
        (PENTODE, ("Pa_max",)), (PENTODE, ("Pig2_max",)), (PENTODE, ("Pa_max", "Pig2_max")), (DOUBLE, ("Pa_max",))])
    @pytest.mark.parametrize("how", ["left out", "a slip in the name", "zero"])
    def test_a_card_without_a_limit_says_so(
            self, cards: Cards, tube: str, gives_none: Tuple[str, ...], how: str) -> None:
        def without(card: Dict) -> None:
            for name in gives_none:
                limit = card.pop(name)
                card.update({} if how == "left out" else {name: 0} if how == "zero" else {name + "x": limit})
        cards.spoil(tube, without)
        lamps, problems = read_lamp_cards()
        assert find_lamp(lamps, tube).limits_missing == gives_none
        assert [one.field for one in problems if one.problem == CARD_LIMIT_MISSING] == list(gives_none)
        assert not any(one.card_is_lost for one in problems)
        assert len(problems) == len(gives_none) * (2 if how == "a slip in the name" else 1)

    def test_a_triode_has_no_screen_to_limit(self, cards: Cards) -> None:
        cards.spoil(DOUBLE, lambda card: card.pop("Pig2_max", None))
        assert read_lamp_cards()[1] == [] and find_lamp(load_lamps(), DOUBLE).limits_missing == ()

    @pytest.mark.parametrize("text", ["{ not json", "[]", "{}", '{"lamps": {}}', ""])
    def test_a_file_that_cannot_be_read_at_all_is_named(self, cards: Cards, text: str) -> None:
        cards.path.write_text(text, encoding="utf-8")
        with pytest.raises(LampsFileError) as said:
            read_lamp_cards()
        assert str(cards.path) in str(said.value)

    def test_a_file_that_is_not_there(self, cards: Cards) -> None:
        cards.path.rename(cards.path.with_name("elsewhere.json"))
        with pytest.raises(FileNotFoundError, match="lamps.json"):
            read_lamp_cards()

    def test_the_mark_of_an_editor_is_no_part_of_the_file(self, cards: Cards) -> None:
        cards.path.write_bytes(b"\xef\xbb\xbf" + cards.path.read_bytes())
        assert read_lamp_cards() == (load_lamps(), []) and len(load_lamps()) > 50

    def test_what_the_window_tells_is_not_told_again_by_the_log_of_the_start(
            self, cards: Cards) -> None:
        """The list of what was logged at the start is never read anew: a card
        put right went on being called broken there."""
        collector, logger = _StartupWarningCollector(), logging.getLogger("lm19.config")
        logger.addHandler(collector)
        try:
            cards.spoil(PENTODE, lambda card: card.update(ua="high"))
            assert len(read_lamp_cards()[1]) == 1
            assert collector.messages == []
            logger.warning("what no window tells")
            assert collector.messages == ["what no window tells"]
        finally:
            logger.removeHandler(collector)


# ── the window ──

def _reload(window: MainWindow) -> None:
    assert trigger_menu_action(window.menuBar(), t("menu.Reload_lamp_config"))


def _tubes(window: MainWindow) -> List[List[str]]:
    """The lists of the tubes: of the Measure tab, and of Health."""
    return [[combo.itemText(i) for i in range(combo.count())]
            for combo in (window.lamp_combo, window.health_tab.tube_combo)]


def _controls(window: MainWindow) -> Dict[Any, object]:
    """What stands in every field, list and button of the two tabs."""
    pages = (window.measure_tab, window.health_tab)
    read = ((QAbstractSpinBox, lambda w: w.text()), (QComboBox, lambda w: w.currentText()),
            (QAbstractButton, lambda w: w.isChecked()))
    return {widget: value(widget) for page in pages for kind, value in read
            for widget in page.findChildren(kind)}


class TestTheWindow:

    @pytest.fixture
    def window(self, cards: Cards, window: MainWindow, told: List[tuple]) -> MainWindow:
        assert told == []
        window.lamp_combo.setCurrentText(KEPT)
        return window

    def test_a_slip_costs_one_tube_and_comes_back_by_itself(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        whole = _tubes(window)
        shown = [{"lamp_type": KEPT, "lamp_id": "L1", "name": "", "timestamp": "",
                  "points": [], "data": {}}]
        window.compare_tab.rows.entries = shown
        window.compare_tab.rows.render()
        cards.spoil(PENTODE, lambda card: card.update(ua="250,5"))
        _reload(window)
        assert _tubes(window) == [[tube for tube in tubes if tube != PENTODE] for tubes in whole]
        assert window.lamp_combo.currentText() == KEPT
        assert window.compare_tab.table.rowCount() == 1
        line = t("msg.Card_problem", tube=PENTODE, problem=t(
            "msg.card_field_not_a_number", field="ua", value="'250,5'"))
        assert told == [("warning", t(
            "msg.Cards_left_out", file=str(cards.path), count=len(whole[0]) - 1, cards=line,
            menu=t("menu.Reload_lamp_config")))]
        assert window.warning_indicator.told["cards"] == [line] and not window.warning_indicator.isHidden()
        cards.put_right()
        _reload(window)
        assert _tubes(window) == whole and len(told) == 1
        assert "cards" not in window.warning_indicator.told
        assert window.compare_tab.table.rowCount() == 1

    def test_the_tube_chosen_comes_back_with_its_card(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        window.lamp_combo.setCurrentText(PENTODE)
        window.health_tab.tube_combo.setCurrentText(PENTODE)
        lamp, first = find_lamp(window.lamps, PENTODE), window.lamps[0]
        cards.spoil(PENTODE, lambda card: card.pop("ua"))
        _reload(window)
        assert (window.lamp_combo.currentText(), window.health_tab.tube_combo.currentText()) == (
            first.tube_type, first.tube_type)
        assert window.uh_input.value() == first.uh          # its card is in the fields, whole
        (_kind, text), = told
        assert t("msg.Tube_gone_from_the_list", tube=PENTODE, now=first.tube_type) in text
        cards.put_right()
        _reload(window)
        assert (window.lamp_combo.currentText(), window.health_tab.tube_combo.currentText()) == (
            PENTODE, PENTODE)
        assert window.pa_max_input.value() == lamp.pa_max
        assert window.health_tab.plan.ua_target.value() == lamp.ua
        assert len(told) == 1

    def test_a_tube_chosen_in_health_alone_is_named_too(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        window.health_tab.tube_combo.setCurrentText(PENTODE)
        cards.spoil(PENTODE, lambda card: card.pop("ua"))
        _reload(window)
        (_kind, text), = told
        assert text.endswith(t("msg.Tube_gone_from_the_list", tube=PENTODE,
                               now=window.health_tab.tube_combo.currentText()))
        assert window.lamp_combo.currentText() == KEPT

    def test_the_cards_read_before_stay_while_the_file_cannot_be_read(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        whole, before = _tubes(window), _controls(window)
        cards.path.write_bytes(cards.path.read_bytes().replace(b",", b" ", 1))
        _reload(window)
        (kind, text), = told
        assert kind == "warning" and str(cards.path) in text
        assert _tubes(window) == whole and _controls(window) == before
        cards.put_right()
        _reload(window)
        assert len(told) == 1 and "cards" not in window.warning_indicator.told

    def test_a_dialog_of_many_slips_fits_the_screen(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        """One word replaced all through the file."""
        cards.path.write_bytes(cards.path.read_bytes().replace(b'"warmup_s": ', b'"warmup_s": "", "x": '))
        _reload(window)
        (_kind, text), = told
        lost = len(window.warning_indicator.told["cards"])
        assert lost > 50 and "\u2026" in text and text.count("\n") < 25

    def test_nothing_moves_when_the_file_is_as_it_was(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        """Whatever the user has set: the ranges, the heater, the zone, the
        stage, the plan of Health and its connection."""
        window.lamp_combo.setCurrentText("ECC82")
        window.health_tab.tube_combo.setCurrentText(PENTODE)
        window.health_tab.plan.ug2_track_radio.setChecked(True)
        stage = window.amp_control_panel
        for field, value in ((stage.ub_spin, 222.0), (stage.ra_spin, 33.0), (stage.ug1_spin, -6.5),
                             (window.ua_start, 40.0), (window.uh_input, 6.0), (window.zone_ua_min, 111.0),
                             (window.pa_max_input, 1.5), (window.health_tab.plan.ua_target, 205.0)):
            field.setValue(value)
            assert field.value() == value
        window.anode_group.button(2).setChecked(True)
        window.health_tab.lamp_id_edit.setText("B7")
        before = _controls(window)
        _reload(window)
        after = _controls(window)
        assert {type(w).__name__: (before[w], after.get(w)) for w in before if after.get(w) != before[w]} == {}
        assert window.health_tab.lamp_id_edit.text() == "B7" and told == []

    def test_a_card_that_has_changed_leaves_what_the_user_set(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        """The new figures of the card go into the fields nobody touched."""
        health, stage = window.health_tab, window.amp_control_panel
        window.lamp_combo.setCurrentText(PENTODE)
        health.tube_combo.setCurrentText(PENTODE)
        card = cards.card(PENTODE)
        stage.ub_spin.setValue(222.0)
        window.ug1_step.setValue(0.5)
        health.plan.ug1_target.setValue(-19.5)
        health.plan.ug2_track_radio.setChecked(True)
        # (the plan is of the triode connection by now, which has a point of its own)
        cards.spoil(PENTODE, lambda card: card.update(
            ua=card["ua"] - 10.0, Pa_max=card["Pa_max"] - 1.0, ug1=card["ug1"] - 1.0, uh=6.0,
            triode_connected={**card["triode_connected"], "ua": 235.0}))
        _reload(window)
        assert window.pa_max_input.value() == stage.pa_max_spin.value() == card["Pa_max"] - 1.0
        assert window.uh_input.value() == 6.0
        assert (stage.ub_spin.value(), stage.ug1_spin.value()) == (222.0, card["ug1"] - 1.0)
        assert window.ug1_step.value() == 0.5
        assert health.plan.ua_target.value() == 235.0
        assert health.plan.ug1_target.value() == -19.5 and health.plan.ug2_track_radio.isChecked()
        health.plan.ug2_independent_radio.setChecked(True)
        assert health.plan.ua_target.value() == card["ua"] - 10.0 and health.plan.ug1_target.value() == -19.5

    @pytest.mark.parametrize("chosen", [PENTODE, KEPT])
    @pytest.mark.parametrize("users_limit", [None, 33.0], ids=["the card's", "the user's"])
    def test_the_stage_of_a_measured_tube_takes_its_new_limits_and_keeps_its_point(
            self, cards: Cards, window: MainWindow, told: List[tuple],
            users_limit: Optional[float], chosen: str) -> None:
        """The stage is computed on what was measured, whatever the card
        specifies the tube at; it is held to the limits of the card, unless
        the user has set one. The measurement alone has made it the stage of
        this tube: it was chosen for a run only then, or another was."""
        stage = window.amp_control_panel
        window.lamp_combo.setCurrentText(KEPT)
        window._on_compare_show_main_plot(
            [dict(point, lamp_type=PENTODE, lamp_id="K1") for point in make_triode_points(4, 10)],
            {1: "measured"}, {}, {}, {})
        window.lamp_combo.setCurrentText(chosen)
        stage.ub_spin.setValue(222.0)
        bias = stage.ug1_spin.value()
        if users_limit is not None:
            stage.pa_max_spin.setValue(users_limit)
        card = cards.card(PENTODE)
        cards.spoil(PENTODE, lambda card: card.update(
            ua=card["ua"] - 10.0, Pa_max=card["Pa_max"] - 1.0, ug1=card["ug1"] - 1.0))
        _reload(window)
        assert (stage.ub_spin.value(), stage.ug1_spin.value()) == (222.0, bias)
        assert stage.pa_max_spin.value() == (users_limit or card["Pa_max"] - 1.0)
        assert window.amplifier.result.params.pa_max == stage.pa_max_spin.value()
        # with the data gone the stage stays the one the user has set
        window.plot_mgr.clear_all()
        assert (stage.ub_spin.value(), stage.ug1_spin.value()) == (222.0, bias)

    def test_the_fields_a_card_fills_are_those_it_is_said_to(self, window: MainWindow) -> None:
        """What the user has set on the stage is told from what a card has put
        there by these lists: a value of the user's in a field missing from
        them passes for the card's and is lost when the card is read again."""
        panel, chosen = window.amp_control_panel, window.lamp_combo
        fields = panel.findChildren(QAbstractSpinBox)

        def moved(choices: List[Callable[[], object]]) -> set:
            found = set()
            for choose in choices:
                before = {field: field.value() for field in fields}
                choose()
                found |= {field for field in fields if field.value() != before[field]}
            return found

        assert moved([partial(chosen.setCurrentIndex, index)
                      for index in range(chosen.count())]) == set(panel.card_fields())
        # the data of another tube bring its limits alone: two whose cards
        # agree in none of them
        two = {1: PENTODE, 2: "EL86"}
        window._on_compare_show_main_plot(
            [dict(point, lamp_type=tube, lamp_id=tube, series_id=sid)
             for sid, tube in two.items() for point in make_triode_points(4, 10)], two, {}, {}, {})
        assert moved([partial(panel.source_combo.setCurrentIndex, index)
                      for index in (1, 0)]) == set(panel.limit_fields())

    def test_a_tube_chosen_over_a_measured_stage_does_not_make_it_the_cards(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        """The choice fills the fields of the run alone: what the user has set
        on the stage is still the user's when a card is read again."""
        stage = window.amp_control_panel
        window.lamp_combo.setCurrentText(PENTODE)
        window._on_compare_show_main_plot(
            [dict(point, lamp_type=PENTODE, lamp_id="K1") for point in make_triode_points(4, 10)],
            {1: "measured"}, {}, {}, {})
        stage.ub_spin.setValue(222.0)
        for tube in (KEPT, PENTODE):
            window.lamp_combo.setCurrentText(tube)
        window.plot_mgr.clear_all()
        card = cards.card(PENTODE)
        cards.spoil(PENTODE, lambda card: card.update(ua=card["ua"] - 10.0, ug1=card["ug1"] - 1.0))
        _reload(window)
        assert (stage.ub_spin.value(), stage.ug1_spin.value()) == (222.0, card["ug1"] - 1.0)

    def test_a_card_of_one_section_leaves_no_second(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        """What the user had chosen is switched off."""
        window.lamp_combo.setCurrentText(DOUBLE)
        window.anode_group.button(2).setChecked(True)
        cards.spoil(DOUBLE, lambda card: card.update(anodes=1))
        _reload(window)
        assert window.anode_group.checkedId() == 1

    def test_a_card_that_has_changed_is_no_order_to_the_heater(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        heard: List[float] = []
        window.uh_input.setValue(6.1)
        for field in (window.uh_input, window.ih_input):
            field.valueChanged.connect(heard.append)
        cards.spoil(KEPT, lambda card: card.update(uh=6.2, ih=0.7))
        _reload(window)
        assert (window.uh_input.value(), window.ih_input.value()) == (6.1, 0.7) and heard == []

    def test_the_reference_shows_the_cards_of_the_window(
            self, cards: Cards, window: MainWindow, told: List[tuple]) -> None:
        """... and not what the file holds by then: a tube offered there and
        not in the list could not be measured."""
        cards.spoil(PENTODE, lambda card: card.pop("ua"))
        assert PENTODE in {record.key for record in window.reference_tab._loader().records
                           if record.lamp is not None}
        _reload(window)
        assert PENTODE not in {record.key for record in window.reference_tab._loader().records
                               if record.lamp is not None}
