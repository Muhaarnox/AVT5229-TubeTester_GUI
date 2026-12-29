"""Tube types side by side: the parameters, pinouts, modes and curves of
the compare view, and the analogs a click marks.

Built on the small world of ``tests/_tube_fixtures.py`` (EL84 the base,
6P18X its pin-compatible twin with a borrowed model, ECC82 a noval dual
triode, 6SC7 on an octal base, two directly heated triodes for
calculation only, ECC83 not in the catalogue).
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Dict, List

import pytest

from lm19.config import load_lamps
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_catalog import (
    ELECTRODE_ANODE as A,
    ELECTRODE_BEAM_PLATES as BP,
    ELECTRODE_CATHODE as K,
    ELECTRODE_FREE as NC,
    ELECTRODE_GRID1 as G1,
    ELECTRODE_HEATER as H,
    ELECTRODE_HEATER_TAP as HCT,
    KIND_DUAL_TRIODE,
    KIND_PENTODE,
    MODE_CIRCUIT_PUSH_PULL,
    MODE_CIRCUIT_SINGLE,
    MODE_CLASS_A,
    MODE_CLASS_AB,
    MODE_CLASS_AB2,
    MODE_CONNECTION_ULTRALINEAR,
    MODE_CLASS_B,
    CAP_PIN,
    MODE_CLASSES,
    RELATION_SIMILAR,
    SECTION_FIRST,
    SECTION_SECOND,
    catalogue,
    parse_catalogue,
    panel,
)
from lm19.tube_reference import (
    MODE_ROW_SHEET,
    TubeRecord,
    build_records,
    mode_rows,
    own_modes,
)
from lm19.tube_reference_compare import (
    COMPARE_MAX,
    CONNECTION_OWN,
    CURVES_DRAWN,
    CURVES_NO_MODEL,
    CURVES_NO_SCREEN,
    CURVES_SAME_MODEL,
    DIFFERENCE_SHOWN_REL,
    MODES_NONE_OF_KIND,
    MODES_NOT_IN_REFERENCE,
    NUMBER_ROWS,
    PARAM_ROWS,
    PINOUT_DIFFERS_FROM_BASE,
    PINOUT_NOT_KNOWN,
    PINOUT_OTHER_BASE,
    PINOUT_SAME_AS_BASE,
    ROW_BASE,
    ROW_HEATER,
    ROW_IA,
    ROW_KIND,
    ROW_MINE,
    ROW_MODELS,
    ROW_PA_MAX,
    ROW_S,
    ROW_TESTER_MODE,
    TOLD_ROWS,
    ModeKind,
    RatedPoint,
    analogs_to_mark,
    common_levels,
    compare_pinout,
    curve_plan,
    mode_cell,
    mode_family,
    mode_kinds,
    operating_point,
    parameter_rows,
    relative_change,
)
from lm19.tube_bases import BASE_NOVAL, BASE_OCTAL
from tests._tube_fixtures import (
    COUNTS,
    SOURCE,
    catalogue_dict,
    lamp,
    sec,
    world_catalogue,
    world_lamps,
)


def _records(cat=None, lamps=None) -> Dict[str, TubeRecord]:
    rows = build_records(lamps if lamps is not None else world_lamps(),
                         cat if cat is not None else world_catalogue(), dict(COUNTS))
    return {r.key: r for r in rows}


def _rows(records: List[TubeRecord]):
    return {row.code: row for row in parameter_rows(records)}


class TestParameterRows:
    def test_the_rows_are_the_registry_in_its_order(self):
        rec = _records()
        assert [row.code for row in parameter_rows([rec["EL84"], rec["6P18X"]])] == \
            list(PARAM_ROWS)

    def test_a_number_row_gives_the_change_from_the_base(self):
        rec = _records()
        rows = _rows([rec["EL84"], rec["6P18X"]])
        ia = rows[ROW_IA].cells[1]
        assert ia.value == pytest.approx(70.0)
        assert ia.change == pytest.approx((70.0 - 48.0) / 48.0)
        assert ia.differs
        s = rows[ROW_S].cells[1]
        assert s.change == pytest.approx((10.0 - 11.0) / 11.0) and s.differs
        pa = rows[ROW_PA_MAX].cells[1]
        assert pa.change == pytest.approx(0.0) and not pa.differs

    def test_the_base_never_differs_from_itself(self):
        rec = _records()
        rows = parameter_rows([rec["EL84"], rec["ECC82"], rec["6SC7"]])
        assert all(not row.cells[0].differs and row.cells[0].change is None for row in rows)

    @pytest.mark.parametrize("factor, differs", [
        (1.0 + DIFFERENCE_SHOWN_REL, True), (1.0 - DIFFERENCE_SHOWN_REL, True),
        (1.0 + DIFFERENCE_SHOWN_REL * 0.98, False), (1.0 - DIFFERENCE_SHOWN_REL * 0.98, False)])
    def test_the_mark_starts_at_the_shown_share_on_both_sides(self, factor, differs):
        lamps = [lamp("EL84", socket="B", s=10.0),
                 lamp("6P18X", socket="B", s=10.0 * factor)]
        rec = _records(lamps=lamps)
        cell = _rows([rec["EL84"], rec["6P18X"]])[ROW_S].cells[1]
        assert cell.differs is differs

    def test_an_unknown_value_is_no_difference(self):
        # ECC83 is not in the catalogue: its heater current is unknown, its
        # voltage the same as 6SC7's
        rec = _records()
        heater = _rows([rec["6SC7"], rec["ECC83"]])[ROW_HEATER].cells[1]
        assert heater.value == (6.3, None) and heater.change is None and not heater.differs
        # a voltage apart is a difference, though the current is unknown
        assert _rows([rec["ECC82"], rec["ECC83"]])[ROW_HEATER].cells[1].differs

    @pytest.mark.parametrize("base, other, change", [
        ((6.3, 0.76), (6.3, 0.9), (0.9 - 0.76) / 0.76),     # one voltage: the current tells
        ((6.3, 0.6), (12.6, 0.15), -0.5),                    # 3.78 W against 1.89
        ((12.6, 0.15), (6.3, 0.3), 0.0),                     # the two halves of one heater in line
        ((None, 0.3), (None, 0.45), 0.5),                    # two of a series string
        ((None, 0.3), (6.3, 0.3), None), ((6.3, None), (6.3, 0.3), None)])
    def test_a_heater_is_compared_by_the_power_it_takes(self, base, other, change):
        cat = catalogue_dict()
        for tube, (uh, ih) in (("EL84", base), ("6P18X", other)):
            cat["tubes"][tube]["heater"] = [{**({"uh": uh} if uh else {}), **({"ih": ih} if ih else {}),
                                             "between": [[4], [5]]}]
        lamps = [dataclasses.replace(lamp(tube, socket="B"), uh=uh or 0.0, ih=0.0 if uh else ih)
                 for tube, (uh, ih) in (("EL84", base), ("6P18X", other))]
        rec = _records(parse_catalogue(cat), lamps)
        cell = _rows([rec["EL84"], rec["6P18X"]])[ROW_HEATER].cells[1]
        assert (cell.change is None) if change is None else cell.change == pytest.approx(change)
        # another voltage is a difference whatever the power
        assert cell.differs is (bool(change) or bool(base[0] and other[0] and base[0] != other[0]))

    def test_a_triode_mode_differs_from_a_pentode_mode(self):
        rec = _records()
        rows = _rows([rec["EL84"], rec["ECC82"]])
        assert rows[ROW_TESTER_MODE].cells[1].value[1] is None
        assert rows[ROW_TESTER_MODE].cells[1].differs
        assert rows[ROW_KIND].cells[1].differs

    def test_the_same_mode_is_not_marked(self):
        lamps = [lamp("EL84", socket="B"), lamp("6P18X", socket="B")]
        rec = _records(lamps=lamps)
        assert not _rows([rec["EL84"], rec["6P18X"]])[ROW_TESTER_MODE].cells[1].differs

    def test_a_mode_is_marked_by_any_of_its_voltages(self):
        lamps = [lamp("EL84", socket="B"), lamp("6P18X", socket="B", ug1=-9.0)]
        rec = _records(lamps=lamps)
        assert _rows([rec["EL84"], rec["6P18X"]])[ROW_TESTER_MODE].cells[1].differs

    def test_rows_that_tell_are_never_marked(self):
        # BIGDHT has no model and no records: both told rows differ from EL84's
        rec = _records()
        rows = _rows([rec["EL84"], rec["BIGDHT"]])
        assert TOLD_ROWS == {ROW_MODELS, ROW_MINE}
        for code in TOLD_ROWS:
            assert rows[code].cells[0].value != rows[code].cells[1].value
            assert not rows[code].cells[1].differs
        assert rows[ROW_MINE].cells[0].value == COUNTS["EL84"]
        assert rows[ROW_MODELS].cells[1].value == ((), None)

    def test_the_base_and_socket_differ_by_either(self):
        rec = _records()
        rows = _rows([rec["EL84"], rec["6P18X"], rec["ECC82"], rec["6SC7"]])
        base = rows[ROW_BASE].cells
        assert not base[1].differs                    # noval, B
        assert base[2].differs                        # noval, G
        assert base[3].differs                        # octal, J

    def test_a_tube_for_calculation_has_no_card_values(self):
        rec = _records()
        rows = _rows([rec["EL84"], rec["SMALLDHT"]])
        assert rows[ROW_TESTER_MODE].cells[1].value is None
        for code in NUMBER_ROWS:
            assert rows[code].cells[1].value is None
            assert not rows[code].cells[1].differs

    @pytest.mark.parametrize("value, base, expected", [
        (110.0, 100.0, 0.1), (90.0, 100.0, -0.1), (-11.0, -10.0, -0.1),
        (None, 1.0, None), (1.0, None, None), (1.0, 0.0, None)])
    def test_relative_change(self, value, base, expected):
        result = relative_change(value, base)
        assert result == (pytest.approx(expected) if expected is not None else None)


def _variant(**pins_of_el84) -> Dict[str, TubeRecord]:
    """The world with 6P18X on a basing of its own: EL84's pins with the
    pins given replaced."""
    data = copy.deepcopy(catalogue_dict())
    own = copy.deepcopy(data["basings"]["9CVX"])
    own["pins"].update({pin.lstrip("p"): value for pin, value in pins_of_el84.items()
                        if pin != "cap"})
    if "cap" in pins_of_el84:
        own["top_cap"] = pins_of_el84["cap"]
    data["basings"]["9OWN"] = own
    data["tubes"]["6P18X"]["basing"] = "9OWN"
    cat = parse_catalogue(data)
    assert not cat.problems, cat.problems
    return _records(cat=cat)


class TestComparePinout:
    def test_the_same_basing_is_the_same_pinout(self):
        rec = _records()
        result = compare_pinout(rec["EL84"], rec["6P18X"], panel())
        assert result.verdict == PINOUT_SAME_AS_BASE
        assert result.differences == () and result.same_socket and not result.renumbered

    # ECC82's 9AX read with its systems numbered the other way round, and
    # with the two grids crossed over to the other system's anode
    SWAPPED = {"1": [sec(A, SECTION_SECOND)], "2": [sec(G1, SECTION_SECOND)],
               "3": [sec(K, SECTION_SECOND)], "4": [H], "5": [H],
               "6": [sec(A, SECTION_FIRST)], "7": [sec(G1, SECTION_FIRST)],
               "8": [sec(K, SECTION_FIRST)], "9": [HCT]}
    CROSSED = {"1": [sec(A, SECTION_FIRST)], "2": [sec(G1, SECTION_SECOND)],
               "3": [sec(K, SECTION_FIRST)], "4": [H], "5": [H],
               "6": [sec(A, SECTION_SECOND)], "7": [sec(G1, SECTION_FIRST)],
               "8": [sec(K, SECTION_SECOND)], "9": [HCT]}

    def test_on_a_tie_the_sheets_own_numbering_is_kept(self):
        # 6SC7X's 8SX has an anode and a grid per system and a common
        # cathode: with its grids crossed over, both readings leave two
        # pins apart -- the pins are then named as the sheets number them
        data = catalogue_dict()
        crossed = dict(data["basings"]["8SX"]["pins"])
        crossed["3"], crossed["4"] = crossed["4"], crossed["3"]
        data["basings"]["8SY"] = {"base": BASE_OCTAL, "source": SOURCE, "pins": crossed}
        data["tubes"]["OTHER"] = {"kind": KIND_DUAL_TRIODE, "basing": "8SY",
                                  "heater": [{"uh": 6.3, "ih": 0.3, "between": [[7], [8]]}]}
        rec = _records(cat=parse_catalogue(data))
        result = compare_pinout(rec["6SC7"], rec["OTHER"], panel())
        assert [d.pin for d in result.differences] == [3, 4] and not result.renumbered

    @pytest.mark.parametrize("pins, verdict, renumbered, apart", [
        (SWAPPED, PINOUT_SAME_AS_BASE, True, []),
        (CROSSED, PINOUT_DIFFERS_FROM_BASE, False, [2, 7])])
    def test_systems_match_whichever_one_a_sheet_calls_first(self, pins, verdict,
                                                             renumbered, apart):
        data = catalogue_dict()
        data["basings"]["9AY"] = {"base": BASE_NOVAL, "source": SOURCE, "pins": pins}
        data["tubes"]["OTHER"] = {"kind": KIND_DUAL_TRIODE, "basing": "9AY",
                                  "heater": [{"uh": 12.6, "ih": 0.15, "between": [[4], [5]]}]}
        rec = _records(cat=parse_catalogue(data))
        result = compare_pinout(rec["ECC82"], rec["OTHER"], panel())
        assert result.verdict == verdict and result.renumbered == renumbered
        assert [d.pin for d in result.differences] == apart

    def test_pins_used_apart_are_named_with_what_the_socket_puts_there(self):
        rec = _records()
        result = compare_pinout(rec["EL84"], rec["ECC82"], panel())
        assert result.verdict == PINOUT_DIFFERS_FROM_BASE
        assert not result.same_socket
        socket = panel().sockets["B"]
        by_pin = {d.pin: d for d in result.differences}
        # EL84's anode pin 7 carries the grid of ECC82's second section
        assert {e.code for e in by_pin[7].base} == {A}
        assert {e.code for e in by_pin[7].other} == {G1}
        for difference in result.differences:
            assert difference.signal == socket.pins.get(difference.pin)
        # the heater pins 4 and 5 are used alike
        assert 4 not in by_pin and 5 not in by_pin

    def test_an_internal_connection_and_a_free_pin_are_alike(self):
        rec = _variant(p1=[NC], p6=[NC])
        assert compare_pinout(rec["EL84"], rec["6P18X"], panel()).verdict == PINOUT_SAME_AS_BASE

    def test_beam_plates_do_the_suppressors_job(self):
        rec = _variant(p3=[K, BP])
        assert compare_pinout(rec["EL84"], rec["6P18X"], panel()).verdict == PINOUT_SAME_AS_BASE

    def test_a_single_pin_apart_is_found(self):
        rec = _variant(p1=[A])
        result = compare_pinout(rec["EL84"], rec["6P18X"], panel())
        assert result.verdict == PINOUT_DIFFERS_FROM_BASE
        assert [d.pin for d in result.differences] == [1]

    def test_a_top_cap_of_one_of_the_two_is_a_difference(self):
        rec = _variant(cap=[A])
        result = compare_pinout(rec["EL84"], rec["6P18X"], panel())
        assert [d.pin for d in result.differences] == [CAP_PIN]

    def test_another_base_is_not_compared_pin_by_pin(self):
        rec = _records()
        result = compare_pinout(rec["EL84"], rec["6SC7"], panel())
        assert result.verdict == PINOUT_OTHER_BASE and result.differences == ()

    @pytest.mark.parametrize("base, other", [("EL84", "ECC83"), ("ECC83", "ECC82")])
    def test_a_pinout_the_reference_lacks_is_not_known(self, base, other):
        rec = _records()
        assert compare_pinout(rec[base], rec[other], panel()).verdict == PINOUT_NOT_KNOWN


class TestModes:
    def test_every_class_has_a_family(self):
        families = {mode_family(c) for c in MODE_CLASSES}
        assert families == {MODE_CLASS_A, MODE_CLASS_AB, MODE_CLASS_B}
        # the family is the class without its grid-current digit
        assert all(mode_family(c) == c.rstrip("12") for c in MODE_CLASSES)
        assert mode_family(MODE_CLASS_AB2) == MODE_CLASS_AB
        assert mode_family(None) is None

    def test_the_connection_comes_before_the_family(self):
        data = copy.deepcopy(catalogue_dict())
        data["tubes"]["EL84"]["modes"].append(
            {"class": MODE_CLASS_AB, "circuit": MODE_CIRCUIT_PUSH_PULL,
             "connection": TOPOLOGY_PENTODE, "ua": 300, "ug2": 300, "ug1": -11.6, "ia": 31,
             "ra": 8000, "pout": 11, "source": SOURCE})
        rec = _records(cat=parse_catalogue(data))
        assert mode_kinds([rec["EL84"]]) == [
            ModeKind(MODE_CLASS_A, MODE_CIRCUIT_SINGLE, CONNECTION_OWN),
            ModeKind(MODE_CLASS_AB, MODE_CIRCUIT_PUSH_PULL, CONNECTION_OWN),
            ModeKind(MODE_CLASS_A, MODE_CIRCUIT_SINGLE, TOPOLOGY_TRIODE_CONNECTED)]

    def test_the_ultra_linear_modes_stand_between_pentode_and_triode(self):
        data = copy.deepcopy(catalogue_dict())
        data["tubes"]["EL84"]["modes"].append(
            {"class": MODE_CLASS_AB, "circuit": MODE_CIRCUIT_PUSH_PULL,
             "connection": MODE_CONNECTION_ULTRALINEAR, "tap": 20, "ua": 300,
             "ia": 40, "ra": 8000, "pout": 15, "source": SOURCE})
        rec = _records(cat=parse_catalogue(data))
        assert [k.connection for k in mode_kinds([rec["EL84"]])] == [
            CONNECTION_OWN, MODE_CONNECTION_ULTRALINEAR, TOPOLOGY_TRIODE_CONNECTED]

    def test_the_kinds_of_all_tubes_in_order(self):
        rec = _records()
        kinds = mode_kinds([rec["EL84"], rec["SMALLDHT"]])
        # class A of a triode and of a pentode as a pentode: one row
        assert kinds == [ModeKind(MODE_CLASS_A, MODE_CIRCUIT_SINGLE, CONNECTION_OWN),
                         ModeKind(MODE_CLASS_A, MODE_CIRCUIT_SINGLE, TOPOLOGY_TRIODE_CONNECTED)]

    def test_a_cell_holds_the_tubes_modes_of_the_kind(self):
        rec = _records()
        kind = ModeKind(MODE_CLASS_A, MODE_CIRCUIT_SINGLE, CONNECTION_OWN)
        cell = mode_cell(rec["EL84"], kind)
        assert [m.values["ua"] for m in cell.modes] == [250.0] and cell.absence is None
        triode = mode_cell(rec["SMALLDHT"], kind)
        assert triode.modes and triode.absence is None

    def test_why_a_cell_is_empty(self):
        rec = _records()
        kind = ModeKind(MODE_CLASS_AB, MODE_CIRCUIT_PUSH_PULL, CONNECTION_OWN)
        assert mode_cell(rec["EL84"], kind).absence == MODES_NONE_OF_KIND
        assert mode_cell(rec["6P18X"], kind).absence == MODES_NONE_OF_KIND
        assert mode_cell(rec["ECC83"], kind).absence == MODES_NOT_IN_REFERENCE


class TestTheShippedTubes:
    """What the comparison tells of the tubes the program comes with."""

    @pytest.fixture(scope="class")
    def rows(self) -> Dict[str, TubeRecord]:
        return {r.key: r for r in build_records(load_lamps(), catalogue())}

    @pytest.mark.parametrize("picked", [
        ["KT88", "ECC83", "ECL82T"], ["EL84", "6S19P"], ["ECC832_1", "ECC832_2", "6P1P"]])
    def test_no_two_rows_are_called_alike(self, rows, picked):
        """A triode beside a pentode had the characteristic point of neither
        in the row of the other, and two rows of one name."""
        kinds = mode_kinds([rows[key] for key in picked])
        named = [(k.family, k.circuit, k.connection if k.connection != TOPOLOGY_TRIODE
                  else CONNECTION_OWN) for k in kinds]
        assert len(named) == len(set(named))
        assert all(k.connection not in (TOPOLOGY_TRIODE, TOPOLOGY_PENTODE) for k in kinds)

    def test_the_point_of_every_tube_stands_in_one_row(self, rows):
        point = ModeKind(None, MODE_CIRCUIT_SINGLE, CONNECTION_OWN)
        found = {key: mode_cell(rows[key], point).modes[0].values["ua"]
                 for key in ("KT88", "ECC83", "ECL82T")}
        assert found == {"KT88": 250.0, "ECC83": 100.0, "ECL82T": 100.0}

    @pytest.mark.parametrize("entry, system", [
        (f"{tube}{half}", half.lower()) for tube in ("ECL82", "ECL86", "PCL86") for half in "TP"]
        + [("ECC832_1", "2"), ("ECC832_2", "1")])
    def test_a_half_of_two_unlike_systems_has_its_own_modes(self, rows, entry, system):
        """An ECL82T was given the output stage of its pentode."""
        record = rows[entry]
        assert record.section == system
        assert own_modes(record) and len(own_modes(record)) < len(record.tube.modes)
        assert {mode.section for mode in own_modes(record)} == {system}
        # no row for a kind only the other system has
        assert all(mode_cell(record, kind).modes for kind in mode_kinds([record]))
        shown = [m for kind in mode_kinds([record]) for m in mode_cell(record, kind).modes]
        assert sorted(map(id, shown)) == sorted(map(id, own_modes(record)))
        sheet = [row for row in mode_rows(record) if row.kind == MODE_ROW_SHEET]
        assert [row.note for row in sheet] == [mode.note for mode in own_modes(record)]
        # none but a pentode gives watts at its own transformer here
        if record.lamp.is_triode:
            assert not any("pout" in mode.values for mode in own_modes(record))

    def test_the_first_mode_of_a_half_is_of_the_tube_of_its_card(self, rows):
        for entry in ("ECC832_1", "ECC832_2"):
            record = rows[entry]
            assert own_modes(record)[0].values["ia"] == pytest.approx(record.lamp.ia, rel=0.05)

    def test_two_systems_alike_share_their_modes(self, rows):
        for entry in ("ECC83", "6N2P", "GU-29", "GU-29_half"):
            assert own_modes(rows[entry]) == rows[entry].tube.modes

    def test_every_mode_of_unlike_systems_names_its_system(self):
        """By the models of the halves: different sets, different systems."""
        unlike = [tube for tube in catalogue().tubes.values()
                  if len({link.model for link in tube.tester.values()}) > 1]
        assert {tube.key for tube in unlike} == {"ECC832", "ECL82", "ECL86", "PCL86"}
        for tube in unlike:
            systems = {link.section for link in tube.tester.values()}
            assert {mode.section for mode in tube.modes} == systems, tube.key


class TestCommonLevels:
    def test_the_levels_span_the_biases_on_a_round_step(self):
        assert common_levels([-7.3, -12.5, -13.5]) == (-5.0, -10.0, -15.0)

    def test_one_bias_gets_two_steps_around_it(self):
        assert common_levels([-7.3]) == (-2.5, -5.0, -7.5, -10.0)

    def test_no_level_above_zero(self):
        # a bias near zero widened by a step each side would reach above it
        assert common_levels([-0.3]) == (0.0, -0.5, -1.0)
        levels = common_levels([-0.6])
        assert levels and max(levels) <= 0.0

    def test_a_wide_spread_takes_a_larger_step(self):
        levels = common_levels([-2.0, -45.0])
        assert len(levels) <= 6
        assert levels[0] >= -2.0 - 1e-9 or levels[0] == 0.0
        assert levels[-1] <= -45.0

    def test_nothing_to_span(self):
        assert common_levels([]) == ()

    def test_a_zero_bias_is_a_level(self):
        """The triode of an ECL82 is specified at 0 V: without that curve its
        point stood in the air, and alone it had no curves at all."""
        assert common_levels([0.0]) == (0.0, -0.5, -1.0)
        assert common_levels([0.0, -15.0]) == (0.0, -5.0, -10.0, -15.0)
        for other in (-1.5, -7.3, -45.0):
            assert common_levels([other, 0.0])[0] == 0.0
            assert common_levels([other, 0.0])[-1] <= other


class TestCurvePlan:
    def test_a_model_two_tubes_share_is_drawn_once(self):
        rec = _records()
        plan = curve_plan([rec["EL84"], rec["6P18X"]])
        states = {t.key: t for t in plan.tubes}
        assert states["EL84"].state == CURVES_DRAWN and states["EL84"].model == "EL84"
        assert states["6P18X"].state == CURVES_SAME_MODEL
        assert states["6P18X"].same_as == "EL84"

    def test_a_tube_without_a_model_is_said_so(self):
        rec = _records()
        plan = curve_plan([rec["SMALLDHT"], rec["BIGDHT"]])
        states = {t.key: t.state for t in plan.tubes}
        assert states == {"SMALLDHT": CURVES_DRAWN, "BIGDHT": CURVES_NO_MODEL}

    def test_the_screen_of_the_first_pentode_is_common(self):
        rec = _records()
        plan = curve_plan([rec["ECC82"], rec["6P18X"], rec["EL84"]])
        assert plan.screen == pytest.approx(170.0)
        screens = {t.key: t.screen for t in plan.tubes}
        assert screens == {"ECC82": 0.0, "6P18X": 170.0, "EL84": 170.0}

    def test_a_tester_point_off_the_common_screen_is_not_drawn(self):
        rec = _records()
        plan = curve_plan([rec["EL84"], rec["6P18X"], rec["ECC82"]])
        points = {t.key: t.point for t in plan.tubes}
        assert points["EL84"] == (250.0, 48.0)
        assert points["6P18X"] is None           # rated at 170 V on the screen
        assert points["ECC82"] == (250.0, 10.5)  # a triode has no screen to differ

    def test_the_plot_runs_past_the_highest_plate(self):
        rec = _records()
        plan = curve_plan([rec["EL84"], rec["6P18X"]])
        assert plan.ua_end == pytest.approx(250.0 * 1.6)
        assert plan.levels == common_levels([-7.3, -12.5])

    def test_a_tube_for_calculation_is_drawn_at_its_sheet_point(self):
        rec = _records()
        plan = curve_plan([rec["SMALLDHT"]])
        assert plan.screen is None and plan.tubes[0].point == (250.0, 60.0)
        assert plan.tubes[0].pa_max is None

    @staticmethod
    def _pentode_for_calculation(*modes: Dict[str, float]) -> Dict[str, TubeRecord]:
        data = catalogue_dict()
        data["tubes"]["PENREF"] = {
            "kind": KIND_PENTODE, "basing": "9CVX", "model": "EL34",
            "heater": [{"uh": 6.3, "ih": 1.5, "between": [[4], [5]]}],
            "modes": [{"class": None, "circuit": MODE_CIRCUIT_SINGLE,
                       "connection": TOPOLOGY_PENTODE, "source": SOURCE, **values}
                      for values in modes]}
        return _records(cat=parse_catalogue(data))

    def test_a_pentode_whose_sheet_gives_no_current_is_drawn_at_its_screen(self):
        # its only mode lacks Ia: no point to mark, but its screen is known
        rec = self._pentode_for_calculation({"ua": 250, "ug2": 250, "ug1": -14})
        plan = curve_plan([rec["PENREF"], rec["ECC82"]])
        pen = plan.tubes[0]
        assert plan.screen == pytest.approx(250.0) and pen.screen == pytest.approx(250.0)
        assert pen.state == CURVES_DRAWN and pen.point is None
        assert plan.levels == common_levels([-14.0, -8.5])

    def test_the_screen_of_a_mode_without_grid_voltage_still_counts(self):
        # the mode with the screen voltage is cathode-biased (no Ug1): it is
        # no point to draw around, yet it gives the screen the curves need
        rec = self._pentode_for_calculation({"ua": 250, "ug1": -14, "ia": 50},
                                            {"ua": 250, "ug2": 250, "rk": 135, "ia": 48})
        plan = curve_plan([rec["PENREF"], rec["ECC82"]])
        pen = plan.tubes[0]
        assert plan.screen == pytest.approx(250.0)
        assert pen.state == CURVES_DRAWN and pen.screen == pytest.approx(250.0)

    def test_a_screen_tube_with_no_screen_voltage_anywhere_is_not_drawn(self):
        rec = self._pentode_for_calculation({"ua": 250, "ug1": -14, "ia": 50})
        plan = curve_plan([rec["PENREF"], rec["ECC82"]])
        states = {t.key: t.state for t in plan.tubes}
        assert plan.screen is None
        assert states == {"PENREF": CURVES_NO_SCREEN, "ECC82": CURVES_DRAWN}


class TestRatedPoint:
    def test_the_card_gives_the_point(self):
        point = operating_point(_records()["EL84"])
        assert point == RatedPoint(250.0, -7.3, 250.0, 48.0, True)

    def test_a_sheet_point_with_current_and_screen_comes_first(self):
        rec = TestCurvePlan._pentode_for_calculation(
            {"ua": 250, "ug1": -20},                          # no current
            {"ua": 250, "ug1": -18, "ia": 70},                # no screen voltage
            {"ua": 300, "ug2": 270, "ug1": -15, "ia": 60})    # the whole mode
        assert operating_point(rec["PENREF"]) == RatedPoint(300.0, -15.0, 270.0, 60.0, False)

    def test_a_sheet_mode_without_current_still_anchors_the_curves(self):
        rec = TestCurvePlan._pentode_for_calculation({"ua": 250, "ug2": 250, "ug1": -14})
        assert operating_point(rec["PENREF"]) == RatedPoint(250.0, -14.0, 250.0, None, False)

    def test_no_mode_with_plate_and_grid_voltages_is_no_point(self):
        rec = TestCurvePlan._pentode_for_calculation({"ua": 250, "ia": 60})
        assert operating_point(rec["PENREF"]) is None


class TestAnalogsToMark:
    def test_the_row_first_then_its_linked_tubes(self):
        rec = _records()
        keys = analogs_to_mark(rec["EL84"], list(rec.values()))
        assert keys[0] == "EL84" and keys[1] == "6P18X"
        assert len(keys) <= COMPARE_MAX and len(set(keys)) == len(keys)

    def test_a_linked_tube_comes_before_the_nearest_by_values(self):
        # a triode linked to a pentode: no pentode's values bring it in
        data = catalogue_dict()
        data["tubes"]["EL84"]["related"] = [{"tube": "6SC7X", "relation": RELATION_SIMILAR}]
        rec = _records(cat=parse_catalogue(data))
        assert analogs_to_mark(rec["EL84"], list(rec.values()))[:2] == ["EL84", "6SC7"]

    def test_a_link_entered_on_the_other_tube_counts_too(self):
        # EL84 names no tube; 6P18X and the triode 6SC7X name EL84
        data = catalogue_dict()
        del data["tubes"]["EL84"]["related"]
        data["tubes"]["6SC7X"]["related"] = [{"tube": "EL84", "relation": RELATION_SIMILAR}]
        rec = _records(cat=parse_catalogue(data))
        assert analogs_to_mark(rec["EL84"], list(rec.values()))[:3] == ["EL84", "6P18X", "6SC7"]

    def test_at_most_the_limit(self):
        rec = _records()
        assert len(analogs_to_mark(rec["EL84"], list(rec.values()), limit=2)) == 2

    def test_another_entry_of_the_same_tube_is_an_analog(self):
        data = catalogue_dict()
        data["tubes"]["EL84"]["tester"] = {"EL84": None, "EL84X": None}
        lamps = world_lamps() + [lamp("EL84X", socket="B")]
        rec = _records(cat=parse_catalogue(data), lamps=lamps)
        assert analogs_to_mark(rec["EL84"], list(rec.values()))[1] == "EL84X"

    def test_another_section_of_the_same_tube_is_not(self):
        # the second section is far from the first by its values: only a
        # same-tube rule that ignores sections would put it second
        data = catalogue_dict()
        data["tubes"]["12AU7"]["tester"] = {"ECC82": SECTION_FIRST, "ECC82B": SECTION_SECOND}
        lamps = world_lamps() + [lamp("ECC82B", socket="G", topology=TOPOLOGY_TRIODE,
                                      uh=12.6, ug2=0.0, ig2=0.0)]
        rec = _records(cat=parse_catalogue(data), lamps=lamps)
        keys = analogs_to_mark(rec["ECC82"], list(rec.values()), limit=2)
        assert keys[0] == "ECC82" and keys[1] != "ECC82B"
