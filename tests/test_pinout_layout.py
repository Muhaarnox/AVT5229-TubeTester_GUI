"""The pinout drawing laid out as geometry, checked without pixels.

Every rule is checked on every basing of the shipped catalogue and on
synthetic basings of what the catalogue does not hold yet -- a directly
heated triode, a triode-pentode, beam plates on two cathode pins and on a
pin of their own, a shield between two systems, a top cap, a rimlock
base -- so a rule that holds only for the tubes entered so far fails here.
Expected numbers are worked out by hand from the base geometry, not taken
from the code under test.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence

import pytest

from lm19.pinout_layout import (
    CHEVRON_FORMS,
    FORM_ANODE,
    FORM_FILAMENT,
    FORM_HEATER,
    FORM_PLATE,
    LEGEND_ORDER,
    Lead,
    PinoutLayout,
    PinoutLayoutError,
    Pt,
    Shape,
    heater_turn,
    layout_pinout,
)
from lm19.tube_bases import (
    BASE_B7G,
    BASE_GEOMETRY,
    BASE_NOVAL,
    BASE_OCTAL,
    BASE_RIMLOCK,
    BASE_UX4,
    MARK_GAP,
    MARK_RIM_PIP,
    MARK_SPIGOT_KEY,
)
from lm19.tube_catalog import (
    ELECTRODE_ANODE as A,
    ELECTRODE_BEAM_PLATES as BP,
    ELECTRODE_CATHODE as K,
    ELECTRODE_FILAMENT as F,
    ELECTRODE_FREE as NC,
    ELECTRODE_GRID1 as G1,
    ELECTRODE_GRID2 as G2,
    ELECTRODE_GRID3 as G3,
    ELECTRODE_HEATER as H,
    ELECTRODE_HEATER_TAP as HCT,
    ELECTRODE_SHIELD as S,
    ELECTRODES,
    HEATER_TAPS,
    HEATING_ELECTRODES,
    SECTION_FIRST,
    SECTION_PENTODE,
    SECTION_SECOND,
    SECTION_SEPARATOR,
    SECTION_TRIODE,
    UNWIRED_ELECTRODES,
    CAP_PIN,
    Basing,
    LayoutHints,
    PinElectrode,
    Source,
    cap_pin,
    catalogue,
    is_cap,
    parse_electrode,
)

EPS = 1e-9
SOURCE = Source("https://example.invalid/sheet.pdf", 1, "sheet")


def _s(code: str, section: str) -> str:
    return f"{code}{SECTION_SEPARATOR}{section}"


def _basing(key: str, base: str, pins: Dict[int, Sequence[str]],
            top_cap: Sequence[str] = (), layout: LayoutHints = LayoutHints(),
            top_caps: Sequence[Sequence[str]] = ()) -> Basing:
    terminals = ([top_cap] if top_cap else []) + list(top_caps)
    return Basing(key=key, base=base,
                  pins={n: tuple(parse_electrode(tok, key) for tok in toks)
                        for n, toks in pins.items()},
                  top_caps=tuple(tuple(parse_electrode(tok, key) for tok in terminal)
                                 for terminal in terminals),
                  source=SOURCE, cross_check=None, layout=layout)


def _cap_electrodes(basing: Basing) -> List[PinElectrode]:
    return [e for cap in basing.top_caps for e in cap]


T, P = SECTION_TRIODE, SECTION_PENTODE
ONE, TWO = SECTION_FIRST, SECTION_SECOND
SYNTHETIC = [
    _basing("DHT", BASE_UX4, {1: [F], 2: [A], 3: [G1], 4: [F]}),
    _basing("TRIODE_PENTODE", BASE_NOVAL,
            {1: [_s(G1, T)], 2: [_s(K, P), _s(G3, P)], 3: [_s(G1, P)], 4: [H], 5: [H],
             6: [_s(A, P)], 7: [_s(G2, P)], 8: [_s(K, T)], 9: [_s(A, T)]}),
    _basing("BEAM_TWO_CATHODE_PINS", BASE_NOVAL,
            {1: [A], 2: [G2], 3: [K, BP], 4: [H], 5: [H], 6: [A], 7: [G1],
             8: [K, BP], 9: [G2]}),
    _basing("BEAM_OWN_PIN", BASE_OCTAL,
            {1: [BP], 2: [H], 3: [A], 4: [G2], 5: [G1], 6: [NC], 7: [H], 8: [K]}),
    _basing("SHIELDED_DUAL", BASE_NOVAL,
            {1: [_s(A, TWO)], 2: [_s(G1, TWO)], 3: [_s(K, TWO)], 4: [H], 5: [H],
             6: [_s(A, ONE)], 7: [_s(G1, ONE)], 8: [_s(K, ONE)], 9: [S]}),
    _basing("SHIELDED_DUAL_TAP", BASE_NOVAL,
            {1: [_s(A, ONE)], 2: [_s(G1, ONE)], 3: [_s(K, ONE)], 4: [H], 5: [H],
             6: [_s(A, TWO)], 7: [_s(G1, TWO)], 8: [_s(K, TWO), S], 9: [HCT]}),
    _basing("TOP_CAP", BASE_OCTAL,
            {1: [NC], 2: [H], 3: [G3], 4: [G2], 5: [G1], 6: [NC], 7: [H], 8: [K]},
            top_cap=[A]),
    _basing("RIMLOCK_DUAL", BASE_RIMLOCK,
            {1: [H], 2: [_s(A, ONE)], 3: [_s(G1, ONE)], 4: [_s(K, ONE)],
             5: [_s(K, TWO)], 6: [_s(G1, TWO)], 7: [_s(A, TWO)], 8: [H]}),
    # a dual beam tetrode with its anodes at the top of the bulb (as GU-29):
    # turned with its heater at the bottom, pin 4 stands between the anodes
    _basing("TWO_TOP_ANODES", BASE_B7G,
            {1: [H], 2: [_s(G1, TWO)], 3: [G2], 4: [K, BP], 5: [HCT], 6: [_s(G1, ONE)],
             7: [H]},
            top_caps=[[_s(A, ONE)], [_s(A, TWO)]]),
    # two anodes at the top with no pin between them (the noval gap is there)
    _basing("TWO_TOP_ANODES_CLEAR", BASE_NOVAL,
            {1: [_s(G1, ONE)], 2: [_s(K, ONE)], 3: [G2], 4: [H], 5: [H], 6: [_s(K, TWO)],
             7: [_s(G1, TWO)], 8: [NC], 9: [NC]},
            top_caps=[[_s(A, ONE)], [_s(A, TWO)]]),
]
ALL_BASINGS = list(catalogue().basings.values()) + SYNTHETIC
IDS = [b.key for b in ALL_BASINGS]
VIEWS = [False, True]


def _layouts() -> List[tuple]:
    return [(b, layout_pinout(b, from_above=above)) for b in ALL_BASINGS for above in VIEWS]


CASES = _layouts()
CASE_IDS = [f"{b.key}-{'above' if lay.from_above else 'below'}" for b, lay in CASES]
TWO_SYSTEM_CASES = [c for c in CASES
                    if len({e.section for els in c[0].pins.values() for e in els
                            if e.section}) == 2]
TWO_SYSTEM_IDS = [CASE_IDS[CASES.index(c)] for c in TWO_SYSTEM_CASES]


def _wired(electrodes: Sequence[PinElectrode]) -> List[PinElectrode]:
    return [e for e in electrodes if e.code not in UNWIRED_ELECTRODES]


def _on_segment(p: Pt, a: Pt, b: Pt) -> bool:
    ab = (b.x - a.x, b.y - a.y)
    ap = (p.x - a.x, p.y - a.y)
    length2 = ab[0] ** 2 + ab[1] ** 2
    if length2 < EPS:
        return math.dist(p, a) < 1e-6
    u = max(0.0, min(1.0, (ap[0] * ab[0] + ap[1] * ab[1]) / length2))
    return math.dist(p, Pt(a.x + u * ab[0], a.y + u * ab[1])) < 1e-6


def _on_polyline(p: Pt, points: Sequence[Pt]) -> bool:
    return any(_on_segment(p, a, b) for a, b in zip(points, points[1:]))


def _on_shape(p: Pt, shape: Shape) -> bool:
    if shape.form in CHEVRON_FORMS:
        return any(math.dist(p, q) < 1e-6 for q in shape.points)
    return _on_segment(p, shape.points[0], shape.points[-1])


def _shapes_of(layout: PinoutLayout, electrode: PinElectrode) -> List[Shape]:
    return [s for s in layout.shapes if s.electrode == electrode]


def _host_lead(layout: PinoutLayout, pin: int) -> Lead:
    (lead,) = [lead for lead in layout.leads if lead.pin == pin]
    return lead


class TestLeads:
    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_every_wired_pin_has_one_lead_and_it_ends_on_that_pin(self, basing, layout):
        for spot in layout.pins:
            leads = [lead for lead in layout.leads if lead.pin == spot.number]
            wired = _wired(spot.electrodes)
            assert len(leads) == (1 if wired else 0), spot.number
            if leads:
                assert leads[0].electrode in wired
                end = leads[0].points[-1]
                assert math.dist(end, spot.at) == pytest.approx(spot.radius, abs=1e-9)

    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_every_lead_starts_on_its_electrode(self, basing, layout):
        for lead in layout.leads:
            start = lead.points[0]
            if lead.electrode.code in HEATER_TAPS:
                chevrons = [s for s in layout.shapes if s.form in CHEVRON_FORMS]
                assert any(math.dist(start, s.points[1]) < 1e-6 for s in chevrons)
                continue
            shapes = _shapes_of(layout, lead.electrode)
            assert shapes, lead.electrode
            assert any(_on_shape(start, s) for s in shapes), lead

    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_nothing_is_wired_to_a_pin_the_tube_connects_inside_or_leaves_free(
            self, basing, layout):
        idle = {spot.number for spot in layout.pins if not _wired(spot.electrodes)}
        assert not any(lead.pin in idle for lead in layout.leads)
        for join in layout.joins:
            for point in join.points:
                assert not any(math.dist(point, layout.pin(n).at) < 1e-6 for n in idle)

    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_each_heater_foot_feeds_the_pin_on_its_own_side(self, basing, layout):
        for chevron in (s for s in layout.shapes if s.form in CHEVRON_FORMS):
            left, right = chevron.points[0], chevron.points[-1]
            fed = {lead.points[0]: layout.pin(lead.pin).at.x for lead in layout.leads
                   if lead.points[0] in (left, right)}
            assert set(fed) == {left, right}, basing.key
            assert fed[left] < fed[right]

    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_leads_leaving_one_side_of_a_system_turn_in_separate_channels(
            self, basing, layout):
        groups: Dict[tuple, List[float]] = {}
        for lead in layout.leads:
            if len(lead.points) != 3 or lead.electrode.code in HEATER_TAPS:
                continue
            start, corner = lead.points[0], lead.points[1]
            (shape,) = [s for s in _shapes_of(layout, lead.electrode)
                        if _on_shape(start, s)][:1]
            centre = (shape.points[0].x + shape.points[-1].x) / 2
            side = math.copysign(1, corner.x - start.x)
            groups.setdefault((round(centre, 9), side), []).append(round(corner.x, 9))
        for corners in groups.values():
            assert len(set(corners)) == len(corners), basing.key

    def test_an_electrode_on_two_pins_gets_two_leads(self):
        layout = layout_pinout(SYNTHETIC[2])          # anode on pins 1 and 6
        anode = [lead.pin for lead in layout.leads if lead.electrode.code == A]
        assert sorted(anode) == [1, 6]


class TestTurnAndView:
    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_the_heater_pins_sit_at_the_bottom_on_the_middle_line(self, basing, layout):
        heater = [spot.at for spot in layout.pins
                  if any(e.code in HEATING_ELECTRODES for e in spot.electrodes)]
        mean_x = sum(p.x for p in heater) / len(heater)
        mean_y = sum(p.y for p in heater) / len(heater)
        assert mean_x == pytest.approx(0.0, abs=1e-9)
        assert mean_y > 0.0

    @pytest.mark.parametrize("key, turn", [("9CV", 18.0), ("8BD", 225.0),
                                           ("7BZ", 22.5), ("8S", 225.0),
                                           ("GU-29_basing", 0.0)])
    def test_the_turn_of_the_pilot_basings(self, key, turn):
        # noval 4-5 at 144/180 deg -> 162 -> +18; octal 7-8 at 292.5/337.5 ->
        # 315 -> +225; B7G 3-4 at 135/180 -> 157.5 -> +22.5; septar 7-1 at
        # 154/206 -> 180 -> 0 (the centre tap is no heater pin)
        assert heater_turn(catalogue().basings[key]) == pytest.approx(turn)

    @pytest.mark.parametrize("above", [False, True])
    def test_a_septar_has_its_heavy_cathode_pin_on_top_and_unit_1_on_the_grid_side(
            self, above):
        # RCA 829 and 829B: in the bottom view with pin 4 on top, the plate
        # terminal of unit 1 stands on the right, over the grid of unit 1 (pin 6)
        basing = catalogue().basings["GU-29_basing"]
        layout = layout_pinout(basing, from_above=above)
        cathode = layout.pin(4)
        assert cathode.radius > max(s.radius for s in layout.pins if s.number in range(5, 8))
        assert cathode.at.x == pytest.approx(0.0, abs=1e-9) and cathode.at.y < -0.99
        side = -1.0 if above else 1.0
        (a1,) = [s for s in layout.pins if is_cap(s.number)
                 and PinElectrode(A, ONE) in s.electrodes]
        assert a1.at.x * side > 0.0
        assert layout.pin(basing.pins_of(G1, ONE)[0]).at.x * side > 0.0

    def test_a_four_pin_base_stays_as_it_is(self):
        assert heater_turn(SYNTHETIC[0]) == pytest.approx(0.0)

    @pytest.mark.parametrize("basing", ALL_BASINGS, ids=IDS)
    def test_the_view_from_above_is_the_mirror_of_the_view_from_below(self, basing):
        below, above = layout_pinout(basing), layout_pinout(basing, from_above=True)
        for spot in below.pins:
            mirrored = above.pin(spot.number).at
            assert mirrored.x == pytest.approx(-spot.at.x, abs=1e-9)
            assert mirrored.y == pytest.approx(spot.at.y, abs=1e-9)
        assert above.mark_angle == pytest.approx((360.0 - below.mark_angle) % 360.0)

    @pytest.mark.parametrize("basing", [b for b in ALL_BASINGS
                                        if BASE_GEOMETRY[b.base].mark in
                                        (MARK_GAP, MARK_SPIGOT_KEY, MARK_RIM_PIP)],
                             ids=lambda b: b.key)
    def test_the_mark_sits_between_the_last_pin_and_pin_one(self, basing):
        for above in VIEWS:
            layout = layout_pinout(basing, from_above=above)
            last = max(n for n in BASE_GEOMETRY[basing.base].pins)
            a, b = layout.pin(last).angle, layout.pin(1).angle
            middle = math.degrees(math.atan2(
                math.sin(math.radians(a)) + math.sin(math.radians(b)),
                math.cos(math.radians(a)) + math.cos(math.radians(b)))) % 360.0
            assert layout.mark_angle == pytest.approx(middle, abs=1e-6)

    def test_heavy_pins_are_drawn_larger(self):
        layout = layout_pinout(SYNTHETIC[0])
        assert layout.pin(1).radius > layout.pin(2).radius
        assert layout.pin(4).radius == layout.pin(1).radius


class TestSymbol:
    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_every_electrode_of_the_basing_has_its_shape(self, basing, layout):
        drawn = {e for e in [*(e for els in basing.pins.values() for e in els),
                             *_cap_electrodes(basing)]
                 if e.code not in UNWIRED_ELECTRODES and e.code not in HEATER_TAPS}
        for electrode in drawn:
            assert _shapes_of(layout, electrode), electrode

    @pytest.mark.parametrize("basing, layout", TWO_SYSTEM_CASES, ids=TWO_SYSTEM_IDS)
    def test_each_system_stands_next_to_its_own_pins(self, basing, layout):
        # the system whose pins lie further left is drawn on the left
        sections = {e.section for els in basing.pins.values() for e in els if e.section}

        def mean(values: List[float]) -> float:
            return sum(values) / len(values)

        pins_x, shapes_x = {}, {}
        for section in sections:
            pins_x[section] = mean([spot.at.x for spot in layout.pins
                                    if any(e.section == section for e in spot.electrodes)])
            shapes_x[section] = mean([(s.points[0].x + s.points[-1].x) / 2
                                      for s in layout.shapes
                                      if s.electrode.section == section])
        by_pins = sorted(sections, key=lambda sec: pins_x[sec])
        by_shapes = sorted(sections, key=lambda sec: shapes_x[sec])
        assert by_pins == by_shapes

    def test_a_common_cathode_spans_both_systems(self):
        layout = layout_pinout(catalogue().basings["8S"])
        anodes = sorted((s for s in layout.shapes if s.form == FORM_ANODE),
                        key=lambda s: s.points[0].x)
        (cathode,) = _shapes_of(layout, PinElectrode(K))
        assert cathode.points[0].x <= anodes[0].points[0].x + EPS
        assert cathode.points[-1].x >= anodes[-1].points[-1].x - EPS
        assert len(anodes) == 2

    def test_a_triode_beside_a_pentode_reaches_as_high(self):
        layout = layout_pinout(SYNTHETIC[1])
        tops = {s.electrode.section: s.points[0].y for s in layout.shapes
                if s.form == FORM_ANODE}
        assert tops[T] == pytest.approx(tops[P])

    def test_a_filament_takes_the_place_of_the_cathode(self):
        layout = layout_pinout(SYNTHETIC[0])
        forms = {s.form for s in layout.shapes}
        assert FORM_FILAMENT in forms and FORM_HEATER not in forms
        assert not _shapes_of(layout, PinElectrode(K))

    def test_the_top_cap_is_a_pin_above_the_base(self):
        layout = layout_pinout(SYNTHETIC[6])
        cap = layout.pin(CAP_PIN)
        assert cap.at.y < -1.0 and cap.electrodes == (PinElectrode(A),)
        lead = _host_lead(layout, CAP_PIN)
        (anode,) = _shapes_of(layout, PinElectrode(A))
        middle = (anode.points[0].x + anode.points[-1].x) / 2
        assert lead.points[0] == pytest.approx(Pt(middle, anode.points[0].y))
        assert cap.at.x == pytest.approx(0.0)

    @pytest.mark.parametrize("above", [False, True])
    def test_each_top_terminal_stands_above_its_own_system(self, above):
        basing = next(b for b in SYNTHETIC if b.key == "TWO_TOP_ANODES_CLEAR")
        layout = layout_pinout(basing, from_above=above)
        caps = {cap_pin(i): cap for i, cap in enumerate(basing.top_caps)}
        xs = []
        for number, electrodes in caps.items():
            spot = layout.pin(number)
            assert is_cap(number) and spot.electrodes == electrodes and spot.at.y < -1.0
            (anode,) = _shapes_of(layout, electrodes[0])
            middle = (anode.points[0].x + anode.points[-1].x) / 2
            assert spot.at.x == pytest.approx(middle)
            lead = _host_lead(layout, number)
            assert lead.points[0].x == pytest.approx(lead.points[-1].x)   # straight up
            xs.append(spot.at.x)
        assert xs[0] != pytest.approx(xs[1])
        # the system of the left grid pin stands on the left, mirrored from above
        g1_one = layout.pin(basing.pins_of(G1, ONE)[0]).at.x
        g1_two = layout.pin(basing.pins_of(G1, TWO)[0]).at.x
        assert (xs[0] < xs[1]) == (g1_one < g1_two)

    @pytest.mark.parametrize("key", ["TWO_TOP_ANODES", "GU-29_basing"])
    @pytest.mark.parametrize("above", [False, True])
    def test_terminals_with_a_pin_between_them_stand_out_on_their_own_side(
            self, key, above):
        # pin 4 of both stands at the top, right under the middle of the two
        # anodes: its label, drawn above it, needs the room the terminals took
        basing = next((b for b in SYNTHETIC if b.key == key), None) or \
            catalogue().basings[key]
        layout = layout_pinout(basing, from_above=above)
        between = layout.pin(4)
        assert between.at.x == pytest.approx(0.0, abs=1e-9) and between.at.y < -0.99
        caps = [s for s in layout.pins if is_cap(s.number)]
        assert len(caps) == 2
        for cap in caps:
            (anode,) = _shapes_of(layout, cap.electrodes[0])
            middle = (anode.points[0].x + anode.points[-1].x) / 2
            assert cap.at.x * middle > 0.0 and abs(cap.at.x) > abs(middle)
            assert abs(cap.at.x - between.at.x) > cap.radius + between.radius
            lead = _host_lead(layout, cap.number)
            assert lead.points[0] == pytest.approx(Pt(middle, anode.points[0].y))

    def test_more_than_two_systems_are_refused(self):
        three = _basing("THREE", BASE_NOVAL,
                        {1: [_s(A, ONE)], 2: [_s(G1, ONE)], 3: [_s(K, ONE)], 4: [H], 5: [H],
                         6: [_s(A, TWO)], 7: [_s(G1, TWO)], 8: [_s(K, TWO)], 9: [_s(A, T)]})
        with pytest.raises(PinoutLayoutError):
            layout_pinout(three)


class TestJoins:
    @pytest.mark.parametrize("basing, layout", CASES, ids=CASE_IDS)
    def test_electrodes_sharing_a_pin_are_tied_with_a_dot_on_the_host(self, basing, layout):
        for spot in layout.pins:
            wired = _wired(spot.electrodes)
            if len(wired) < 2:
                continue
            host = _host_lead(layout, spot.number)
            for tied in wired:
                if tied == host.electrode:
                    continue
                joins = [j for j in layout.joins
                         if j.electrode == tied and j.to == host.electrode]
                assert len(joins) == len(_shapes_of(layout, tied)), (spot.number, tied)
                for join in joins:
                    assert join.dot is not None
                    assert join.points[-1] == join.dot
                    assert any(_on_shape(join.points[0], s) for s in _shapes_of(layout, tied))
                    on_lead = any(_on_polyline(join.dot, lead.points)
                                  for lead in layout.leads if lead.electrode == host.electrode)
                    on_host = any(_on_shape(join.dot, s)
                                  for s in _shapes_of(layout, host.electrode))
                    assert on_lead or on_host

    def test_plates_with_a_pin_of_their_own_are_bridged(self):
        layout = layout_pinout(SYNTHETIC[3])
        plates = [s for s in layout.shapes if s.form == FORM_PLATE]
        (bridge,) = [j for j in layout.joins if j.dot is None]
        assert {bridge.points[0], bridge.points[-1]} == {p.points[0] for p in plates}
        lead = _host_lead(layout, 1)
        assert any(_on_shape(lead.points[0], p) for p in plates)

    def test_a_suppressor_tied_to_the_cathode_meets_the_cathode_lead(self):
        layout = layout_pinout(catalogue().basings["9CV"])      # pin 3: k + g3
        (join,) = layout.joins
        cathode = _host_lead(layout, 3)
        assert join.electrode.code == G3 and join.to.code == K
        assert join.dot == cathode.points[1]


class TestLegendAndHints:
    @pytest.mark.parametrize("basing", ALL_BASINGS, ids=IDS)
    def test_the_legend_lists_exactly_the_electrodes_of_the_basing(self, basing):
        codes = {e.code for els in basing.pins.values() for e in els}
        codes |= {e.code for e in _cap_electrodes(basing)}
        legend = layout_pinout(basing).legend
        assert set(legend) == codes and len(legend) == len(codes)
        assert [LEGEND_ORDER.index(c) for c in legend] == sorted(
            LEGEND_ORDER.index(c) for c in legend)

    def test_the_legend_order_names_every_electrode_once(self):
        assert set(LEGEND_ORDER) == ELECTRODES and len(LEGEND_ORDER) == len(ELECTRODES)

    def test_a_turn_hint_replaces_the_computed_turn(self):
        base = catalogue().basings["9CV"]
        hinted = Basing(base.key, base.base, base.pins, base.top_caps, base.source,
                        base.cross_check, LayoutHints(turn=90.0))
        layout = layout_pinout(hinted)
        assert layout.turn == pytest.approx(90.0)
        assert layout.pin(1).angle == pytest.approx(36.0 + 90.0)

    def test_a_section_hint_orders_the_systems_against_their_pins(self):
        base = catalogue().basings["8BD"]
        auto = layout_pinout(base)
        left_first = min({s.electrode.section for s in auto.shapes if s.electrode.section},
                         key=lambda sec: min(s.points[0].x for s in auto.shapes
                                             if s.electrode.section == sec))
        other = ONE if left_first == TWO else TWO
        hinted = Basing(base.key, base.base, base.pins, base.top_caps, base.source,
                        base.cross_check, LayoutHints(sections=(other, left_first)))
        layout = layout_pinout(hinted)
        xs = {s.electrode.section: s.points[0].x for s in layout.shapes
              if s.form == FORM_ANODE}
        assert xs[other] < xs[left_first]
        # the hint is for the view from below: from above it mirrors with the pins
        def middles(drawn) -> Dict[str, float]:
            return {s.electrode.section: (s.points[0].x + s.points[-1].x) / 2
                    for s in drawn.shapes if s.form == FORM_ANODE}

        below, above = middles(layout), middles(layout_pinout(hinted, from_above=True))
        assert above[other] > above[left_first]
        assert above == pytest.approx({section: -x for section, x in below.items()})
