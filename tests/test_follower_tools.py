"""The load sweep of the amplifier panel, a cathode follower and a pair.

"Optimize Ra" sweeps the anode load of one tube. A follower has none:
its load is the cathode resistor and what hangs on it. The load of a
push-pull pair is another field, and one tube on a resistive load is
another stage. A sweep there would be the sweep of another stage, so
the tool is not offered for either and says why.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List
from unittest.mock import MagicMock

import pytest


from app.amp_control_panel import (
    _OPT_RA_MAX_FLOOR_KOHM,
    _OPT_RA_MIN_KOHM,
    _OPT_RA_SPAN_FACTOR,
    OPT_RA_UNAVAILABLE_TIPS,
    AmpControlPanel,
)
from app.amplifier_controller import AmplifierController
from i18n_setup import available_locales, t, translator_for
from lm19.app_config import AppConfig
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE_XFMR, CIRCUITS
from lm19.tube_sim import quick_triode
from tests._main_window import window_of_tools

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]

TIP = "amp.opt_ra_tip"
PERCENT = 100.0
TIP_FOLLOWER = "amp.opt_ra_tip_follower"
TIP_PAIR = "amp.opt_ra_tip_pair"
NOT_SWEPT = sorted(OPT_RA_UNAVAILABLE_TIPS)
SWEPT = sorted(CIRCUITS - set(OPT_RA_UNAVAILABLE_TIPS))
AMPLITUDE_PLOT = "amp.thd_vs_amplitude"


def _sweep_tip(config: AppConfig) -> str:
    """The tooltip of the tool where it is offered: the span of the
    sweep as the config has it."""
    return t(TIP,
             low=f"{config.amp_opt_ra_min_factor * PERCENT:g}",
             high=f"{config.amp_opt_ra_max_factor * PERCENT:g}",
             min=f"{config.amp_opt_ra_min_abs_kohm:g}",
             max=f"{config.amp_opt_ra_max_abs_kohm:g}")


@pytest.fixture()
def panel():
    widget = AmpControlPanel()
    yield widget
    widget.close()


def _select(panel: AmpControlPanel, circuit: str) -> None:
    panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))


class TestTheButton:

    def test_the_stages_it_has_no_sweep_for(self) -> None:
        assert OPT_RA_UNAVAILABLE_TIPS == {
            CIRCUIT_CF: TIP_FOLLOWER, CIRCUIT_PP: TIP_PAIR}
        assert SWEPT and set(NOT_SWEPT) < CIRCUITS

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_offered_where_there_is_an_anode_load_of_one_tube(
        self, panel, circuit: str,
    ) -> None:
        _select(panel, circuit)
        reason = OPT_RA_UNAVAILABLE_TIPS.get(circuit)
        assert panel.opt_ra_btn.isEnabled() is (reason is None)
        assert panel.opt_ra_btn.toolTip() == (
            t(reason) if reason else _sweep_tip(AppConfig()))
        assert panel.opt_ra_btn.toolTip() not in (reason, TIP)
        assert "%{" not in panel.opt_ra_btn.toolTip()

    @pytest.mark.parametrize("not_swept", NOT_SWEPT)
    def test_it_comes_back_with_the_circuit(
            self, panel, not_swept: str) -> None:
        for circuit in SWEPT:
            _select(panel, not_swept)
            assert not panel.opt_ra_btn.isEnabled()
            _select(panel, circuit)
            assert panel.opt_ra_btn.isEnabled()
            assert panel.opt_ra_btn.toolTip() == _sweep_tip(AppConfig())

    def test_the_tooltip_quotes_the_span_the_sweep_reads(self) -> None:
        """Both ends of the span and both bounds, each from its own
        field of the config."""
        config = replace(
            AppConfig(), amp_opt_ra_min_factor=0.25,
            amp_opt_ra_max_factor=4.0, amp_opt_ra_min_abs_kohm=1.5,
            amp_opt_ra_max_abs_kohm=60.0)
        widget = AmpControlPanel(app_config=config)
        try:
            for circuit in SWEPT:
                # at the start and after the circuit came back
                tip = widget.opt_ra_btn.toolTip()
                assert tip == _sweep_tip(config)
                assert tip != _sweep_tip(AppConfig())
                for figure in ("25 %", "400 %", "1.5", "60 "):
                    assert figure in tip, figure
                _select(widget, NOT_SWEPT[0])
                _select(widget, circuit)
        finally:
            widget.close()

    def test_the_other_tool_stays(self, panel) -> None:
        """Auto Q walks the bias of a follower along its cathode line."""
        _select(panel, CIRCUIT_CF)
        assert panel.auto_q_btn.isEnabled()

    @pytest.mark.parametrize("locale", available_locales())
    def test_every_language_says_why(self, locale: str) -> None:
        text = translator_for(locale)(TIP_FOLLOWER)
        assert text and text != TIP_FOLLOWER and "%{" not in text
        assert text != translator_for(locale)(TIP)
        # it points at the two loads a follower does have ...
        assert "Rk" in text and "Rl" in text
        # ... and at the plot to watch instead, by the name it has there
        assert translator_for(locale)(AMPLITUDE_PLOT) in text

    @pytest.mark.parametrize("locale", available_locales())
    def test_every_language_says_why_for_a_pair(self, locale: str) -> None:
        say = translator_for(locale)
        text = say(TIP_PAIR)
        assert text and text != TIP_PAIR and "%{" not in text
        assert text not in (say(TIP), say(TIP_FOLLOWER))
        # it names the field the load of a pair is set in ...
        assert say("amp.ra_aa").rstrip(":") in text
        # ... and the tool to use instead, by the name of its section
        assert say("amp.section_optimizer").lower() in text.lower()
        assert locale == "en" or text != translator_for("en")(TIP_PAIR)


class TestTheLoadOfAFollower:
    """The load a tool finds for a follower is the one hanging on its
    cathode: it goes into that field, and the range the optimizer
    sweeps is counted from it."""

    def test_a_found_load_goes_into_the_load_field(self, panel) -> None:
        _select(panel, CIRCUIT_CF)
        panel.ra_spin.setValue(5.0)
        panel.cf_rl_spin.setValue(10.0)
        panel.set_stage_load(7.25)
        assert panel.cf_rl_spin.value() == pytest.approx(7.25)
        assert panel.ra_spin.value() == pytest.approx(5.0)

    def test_the_swept_range_is_counted_from_it(self, panel) -> None:
        _select(panel, CIRCUIT_CF)
        panel.ra_spin.setValue(1.0)
        panel.cf_rl_spin.setValue(30.0)
        low, high = panel.optimizer_constraints().ra_range
        assert low == _OPT_RA_MIN_KOHM
        assert high == pytest.approx(30.0 * _OPT_RA_SPAN_FACTOR)
        assert high > _OPT_RA_MAX_FLOOR_KOHM

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_a_found_load_keeps_the_precision_of_its_field(
        self, panel, circuit: str,
    ) -> None:
        """Rounded coarser than the field holds, a load found on an
        edge gives another stage."""
        _select(panel, circuit)
        panel.windings.cathode_winding_spin.setValue(0.0)
        panel.set_stage_load(4.37)
        assert panel.windings.load_field.value() == pytest.approx(4.37)


class TestTheHandler:
    """A request that arrives anyway does nothing to the panel."""

    @staticmethod
    def _host(circuit: str) -> AmplifierController:
        model, points = quick_triode("12AU7")
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None,
                        is_triode=True, series_models={0: model})
        host = window_of_tools(engine, AmpParams(
            ub=250.0, ra=20.0, ug1_bias=-6.0, half_swing=3.0,
            circuit=circuit, cf_rk=10.0, cf_rl=22.0, pp_raa=20.0,
            series_id=0))
        host.update = MagicMock()
        return host

    @pytest.mark.parametrize("circuit", NOT_SWEPT)
    def test_a_stage_without_such_a_load_is_not_swept(
            self, monkeypatch, circuit: str) -> None:
        from lm19 import amp_engine

        monkeypatch.setattr(
            amp_engine, "sweep_ra",
            lambda *args, **kwargs: pytest.fail("no anode load to sweep"))
        host = self._host(circuit)
        host.optimize_ra()
        panel = host.panel
        panel.ra_spin.setValue.assert_not_called()
        panel.set_stage_load.assert_not_called()
        host.update.assert_not_called()

    @pytest.mark.parametrize("circuit", SWEPT)
    def test_the_other_stages_are(self, monkeypatch, circuit: str) -> None:
        from lm19 import amp_engine

        swept: List[Dict] = []

        def sweep(points, ub, **kwargs):
            swept.append(kwargs)
            return [{"ra": 12.5, "thd": 1.0}]

        # the button takes the load sweep of the engine
        monkeypatch.setattr(amp_engine, "sweep_ra", sweep)
        host = self._host(circuit)
        host.optimize_ra()
        assert len(swept) == 1
        # (the field of the load has the stage analysed)
        set_by = host.panel.set_stage_load if circuit == CIRCUIT_SE_XFMR else host.panel.ra_spin.setValue
        set_by.assert_called_once_with(12.5)
