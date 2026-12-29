"""The printed forms of a cathode feedback winding and their conversion.

Datasheet figures come from the "Output transformer datasheet" entries
of SOURCES_INDEX.md and from "Menno van der Veen — Special Coupling
Techniques Between the Valves and the Transformer (book chapter 3)",
see SOURCES_INDEX.md
"""

from __future__ import annotations

import math

import pytest

from lm19.amplifier.winding_forms import (
    CATHODE_FORM_ANODE_TURNS,
    CATHODE_FORM_IMPEDANCE,
    CATHODE_FORM_ORDER,
    CATHODE_FORM_TOTAL_TURNS,
    CATHODE_FORMS,
    MAX_TOTAL_SHARE_PCT,
    CathodeWinding,
    cathode_winding_at_load,
    resolve_cathode_winding,
)

# An asymmetric winding: no fraction of it is 1/2, 1 or 2, where two
# different conversions would give the same number.
GAMMA = 0.14
LOAD_ANODE_KOHM = 6.6


class TestRegistry:

    def test_order_lists_every_form_once(self) -> None:
        assert len(CATHODE_FORM_ORDER) == len(CATHODE_FORMS)
        assert set(CATHODE_FORM_ORDER) == CATHODE_FORMS

    def test_the_models_own_form_comes_first(self) -> None:
        assert CATHODE_FORM_ORDER[0] == CATHODE_FORM_ANODE_TURNS


class TestOneWindingInEveryForm:

    def test_values(self) -> None:
        winding = CathodeWinding(GAMMA, LOAD_ANODE_KOHM)
        assert winding.value_in(CATHODE_FORM_ANODE_TURNS) == pytest.approx(14.0)
        assert winding.value_in(CATHODE_FORM_TOTAL_TURNS) == pytest.approx(
            100.0 * 0.14 / 1.14)
        # impedances of windings on one core go as the turns squared
        assert winding.value_in(CATHODE_FORM_IMPEDANCE) == pytest.approx(
            0.14 ** 2 * 6600.0)
        assert winding.beta == pytest.approx(0.14 / 1.14)
        assert winding.load_tube_kohm == pytest.approx(6.6 * 1.14 ** 2)

    def test_only_the_share_of_the_total_changes_what_the_load_means(
        self,
    ) -> None:
        winding = CathodeWinding(GAMMA, LOAD_ANODE_KOHM)
        for form in CATHODE_FORM_ORDER:
            expected = (winding.load_tube_kohm
                        if form == CATHODE_FORM_TOTAL_TURNS
                        else LOAD_ANODE_KOHM)
            assert winding.load_in(form) == pytest.approx(expected), form

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    def test_round_trip(self, form: str) -> None:
        """What a form prints resolves back to the same winding."""
        winding = CathodeWinding(GAMMA, LOAD_ANODE_KOHM)
        back = resolve_cathode_winding(
            form, winding.value_in(form), winding.load_in(form))
        assert back.gamma == pytest.approx(GAMMA, rel=1e-12)
        assert back.load_anode_kohm == pytest.approx(
            LOAD_ANODE_KOHM, rel=1e-12)

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    def test_forms_disagree_on_the_same_number(self, form: str) -> None:
        """The same printed number means different windings in different
        forms — which is why the form has to be chosen."""
        value, load = 12.0, 5.0
        gammas = {f: resolve_cathode_winding(f, value, load).gamma
                  for f in CATHODE_FORM_ORDER}
        others = [g for f, g in gammas.items() if f != form]
        assert all(abs(gammas[form] - g) > 0.01 for g in others)


class TestPublishedTransformers:
    """Figures as the makers print them."""

    def test_percent_of_the_anode_winding(self) -> None:
        """Raa = 2 kOhm, "cfb = 10 %"."""
        winding = resolve_cathode_winding(CATHODE_FORM_ANODE_TURNS, 10.0, 2.0)
        assert winding.gamma == pytest.approx(0.1)
        assert winding.beta == pytest.approx(1.0 / 11.0)
        assert winding.load_anode_kohm == 2.0
        assert winding.load_tube_kohm == pytest.approx(2.42)

    def test_ohms_and_percent_of_one_datasheet_agree(self) -> None:
        """"3.4k ... with 16 ohms / 7 % CFB winding": the same winding
        stated twice — as an impedance and as a share of the primary."""
        winding = resolve_cathode_winding(CATHODE_FORM_IMPEDANCE, 16.0, 3.4)
        assert winding.anode_turns_pct == pytest.approx(7.0, abs=0.2)
        assert winding.gamma == pytest.approx(math.sqrt(16.0 / 3400.0))

    def test_two_separate_windings_in_ohms(self) -> None:
        """"cathode feedback winding 16 ohms X 2" on a 5 kOhm primary:
        two windings in series make four times the impedance."""
        winding = resolve_cathode_winding(
            CATHODE_FORM_IMPEDANCE, 4.0 * 16.0, 5.0)
        assert winding.gamma == pytest.approx(math.sqrt(64.0 / 5000.0))
        assert winding.anode_turns_pct == pytest.approx(11.3, abs=0.05)

    def test_share_of_the_whole_winding(self) -> None:
        """"25 % cathode feedback": anode 1.5 sections, cathode 0.5 —
        a third of the anode turns; the printed impedance is that of
        the whole winding."""
        whole = 6.0
        winding = resolve_cathode_winding(CATHODE_FORM_TOTAL_TURNS, 25.0, whole)
        assert winding.gamma == pytest.approx(0.5 / 1.5)
        assert winding.beta == pytest.approx(0.25)
        assert winding.load_tube_kohm == pytest.approx(whole)
        assert winding.load_anode_kohm == pytest.approx(whole * 0.75 ** 2)

    def test_unity_coupling(self) -> None:
        """Zaa = Zkk = 1 kOhm, "cfb = 100 %", 4 kOhm in all."""
        by_turns = resolve_cathode_winding(
            CATHODE_FORM_ANODE_TURNS, 100.0, 1.0)
        by_ohms = resolve_cathode_winding(
            CATHODE_FORM_IMPEDANCE, 1000.0, 1.0)
        by_share = resolve_cathode_winding(
            CATHODE_FORM_TOTAL_TURNS, 50.0, 4.0)
        for winding in (by_turns, by_ohms, by_share):
            assert winding.gamma == pytest.approx(1.0)
            assert winding.beta == pytest.approx(0.5)
            assert winding.load_anode_kohm == pytest.approx(1.0)
            assert winding.load_tube_kohm == pytest.approx(4.0)


class TestSameTurnsAtAnotherLoad:
    """A winding moved to another load keeps its turns; what a form
    prints for it may change."""

    NEW_LOAD_KOHM = 4.3

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    def test_turns_are_kept(self, form: str) -> None:
        moved = cathode_winding_at_load(GAMMA, form, self.NEW_LOAD_KOHM)
        assert moved.gamma == GAMMA
        # the load is the one the form prints
        assert moved.load_in(form) == pytest.approx(self.NEW_LOAD_KOHM)
        # and the figures read back to the same winding
        back = resolve_cathode_winding(
            form, moved.value_in(form), self.NEW_LOAD_KOHM)
        assert back.gamma == pytest.approx(GAMMA, rel=1e-12)

    def test_only_the_ohmic_figure_moves_with_the_load(self) -> None:
        before = CathodeWinding(GAMMA, LOAD_ANODE_KOHM)
        for form in CATHODE_FORM_ORDER:
            moved = cathode_winding_at_load(
                GAMMA, form, before.load_in(form) * 0.5)
            ratio = moved.value_in(form) / before.value_in(form)
            expected = 0.5 if form == CATHODE_FORM_IMPEDANCE else 1.0
            assert ratio == pytest.approx(expected), form

    def test_the_share_of_the_whole_takes_the_whole_winding(self) -> None:
        moved = cathode_winding_at_load(
            GAMMA, CATHODE_FORM_TOTAL_TURNS, self.NEW_LOAD_KOHM)
        assert moved.load_tube_kohm == pytest.approx(self.NEW_LOAD_KOHM)
        assert moved.load_anode_kohm == pytest.approx(
            self.NEW_LOAD_KOHM / (1.0 + GAMMA) ** 2)

    @pytest.mark.parametrize("load", (0.0, -1.0))
    def test_load_must_be_positive(self, load: float) -> None:
        with pytest.raises(ValueError, match="load must be positive"):
            cathode_winding_at_load(GAMMA, CATHODE_FORM_ANODE_TURNS, load)


class TestEdges:

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    @pytest.mark.parametrize("value", (0.0, -3.0))
    def test_no_winding(self, form: str, value: float) -> None:
        winding = resolve_cathode_winding(form, value, LOAD_ANODE_KOHM)
        assert winding.gamma == 0.0
        assert winding.load_anode_kohm == LOAD_ANODE_KOHM
        assert winding.load_tube_kohm == LOAD_ANODE_KOHM
        assert winding.value_in(form) == 0.0

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    @pytest.mark.parametrize("load", (0.0, -1.0))
    def test_load_must_be_positive(self, form: str, load: float) -> None:
        with pytest.raises(ValueError, match="load must be positive"):
            resolve_cathode_winding(form, 10.0, load)

    def test_share_of_the_total_has_a_ceiling(self) -> None:
        at_limit = resolve_cathode_winding(
            CATHODE_FORM_TOTAL_TURNS, MAX_TOTAL_SHARE_PCT, 5.0)
        assert at_limit.total_turns_pct == pytest.approx(MAX_TOTAL_SHARE_PCT)
        with pytest.raises(ValueError, match="whole winding"):
            resolve_cathode_winding(
                CATHODE_FORM_TOTAL_TURNS, MAX_TOTAL_SHARE_PCT + 0.5, 5.0)

    def test_unknown_form_is_refused_everywhere(self) -> None:
        unknown = CATHODE_FORM_ANODE_TURNS + "_x"
        assert unknown not in CATHODE_FORMS
        winding = CathodeWinding(GAMMA, LOAD_ANODE_KOHM)
        with pytest.raises(ValueError, match="unknown"):
            cathode_winding_at_load(GAMMA, unknown, 5.0)
        with pytest.raises(ValueError, match="unknown"):
            resolve_cathode_winding(unknown, 10.0, 5.0)
        with pytest.raises(ValueError, match="unknown"):
            winding.value_in(unknown)
        with pytest.raises(ValueError, match="unknown"):
            winding.load_in(unknown)
