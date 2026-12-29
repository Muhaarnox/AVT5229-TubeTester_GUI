"""The plots of the amplifier tab follow the keys of the configuration
that set their sweeps.

The keys ``amp_sweep_*`` of ``config/app.json`` — the points of the swing
sweep, the range and the points of the load sweep — were loaded and read
by nothing once the analysis moved into the engine: the engine took
stage defaults of its own, equal to the shipped keys, and an edit of a
key changed nothing without a word. The snapshot of the panel carries
them to the stage, and the window hands its configuration to the panel.
"""
from __future__ import annotations

import dataclasses

import pytest


from app.amp_control_panel import AmpControlPanel
from lm19.amp_engine import AmplifierEngine
from lm19.app_config import AppConfig, load_app_config
from tests._main_window import main_window

# ── module local constants ──
SWEEP_PREFIX = "amp_sweep_"
# the key of the configuration → the field of the stage it sets; said
# here, not read off the panel
SWEEP_FIELDS = {
    "amp_sweep_amplitude_steps": "amp_steps",
    "amp_sweep_ra_steps": "ra_steps",
    "amp_sweep_ra_min_factor": "ra_min_factor",
    "amp_sweep_ra_max_factor": "ra_max_factor",
    "amp_sweep_ra_min_abs_kohm": "ra_min_abs",
    "amp_sweep_ra_max_abs_kohm": "ra_max_abs",
}
# a value of a key other than every shipped one: the shipped value
# tripled, and moved off the multiples of the others
OTHER_SCALE, OTHER_SHIFT = 3, 0.7
# a load sweep of few points over a narrow range of the load of the panel
FEW_STEPS = 7
NARROW_MIN, NARROW_MAX = 0.5, 2.0


def _another(value: object) -> object:
    if isinstance(value, int):
        return value * OTHER_SCALE + 1
    return value * OTHER_SCALE + OTHER_SHIFT


class TestTheKeysReachTheStage:

    def test_every_key_of_the_sweeps_is_one_here(self) -> None:
        """The keys are those of the configuration itself: a key added
        there without a field of the stage to set fails here."""
        assert set(SWEEP_FIELDS) == {
            item.name for item in dataclasses.fields(AppConfig)
            if item.name.startswith(SWEEP_PREFIX)}

    @pytest.mark.parametrize("key", sorted(SWEEP_FIELDS))
    def test_a_key_sets_its_field_alone(self, qapp, key: str) -> None:
        shipped = AppConfig()
        value = _another(getattr(shipped, key))
        panel = AmpControlPanel(
            app_config=dataclasses.replace(shipped, **{key: value}))
        try:
            params = panel.params_snapshot()
        finally:
            panel.deleteLater()
        for other, field in SWEEP_FIELDS.items():
            expected = value if other == key else getattr(shipped, other)
            assert getattr(params, field) == expected, field


class TestThePlotsFollowThem:

    def test_the_load_plot_spans_the_loads_of_the_keys(self, qapp) -> None:
        config = dataclasses.replace(
            AppConfig(), amp_sweep_ra_steps=FEW_STEPS,
            amp_sweep_ra_min_factor=NARROW_MIN,
            amp_sweep_ra_max_factor=NARROW_MAX)
        panel = AmpControlPanel(app_config=config)
        try:
            params = panel.params_snapshot()
        finally:
            panel.deleteLater()
        loads = AmplifierEngine().load_plot_loads(params)
        assert loads[0] == pytest.approx(params.ra * NARROW_MIN)
        assert loads[-1] == pytest.approx(params.ra * NARROW_MAX)
        # the even loads, and the load of the panel among them
        assert len(loads) in (FEW_STEPS, FEW_STEPS + 1)
        assert params.ra in loads

    def test_the_window_hands_its_configuration_to_the_panel(
            self, qapp, monkeypatch) -> None:
        config = dataclasses.replace(load_app_config(),
                                     amp_sweep_ra_steps=FEW_STEPS,
                                     amp_sweep_amplitude_steps=FEW_STEPS)
        monkeypatch.setattr("app.main_window.load_app_config", lambda: config)
        with main_window() as window:
            params = window.amplifier.stage.as_analysed()
            assert params.ra_steps == FEW_STEPS
            assert params.amp_steps == FEW_STEPS
