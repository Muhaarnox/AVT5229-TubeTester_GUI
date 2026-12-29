"""The Health test against the virtual instrument, end to end.

What makes these scenarios worth having is that they use the application's
own configuration and its own lamp catalogue — not a stand-in with the
waits zeroed — and still cost no wall time, because the instrument and the
application share one simulated clock. Every phase therefore runs as it
would on the bench: the operating point is ramped, the bias servo walks,
the heater sweep steps down and the protection arithmetic is the real one.

The heater is turned on here before the test starts, because that is how
the application does it — the Health flow measures a tube that preheat has
already brought up, and it never commands the heater itself.

Figures are compared against each other rather than against absolute
thresholds wherever the model's own calibration enters: a published model
is a fit to datasheet curves and need not agree with the catalogue's
nominal current, so a nominal specimen does not read 100 %. What must hold
is the ordering — a worn cathode below a fresh one — and the physics.
"""
from __future__ import annotations

import time

import pytest

from lm19.app_config import load_app_config
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.constants import SIMULATED_PORT
from lm19.health import BIAS_SERVO_OK, EMISSION_MODE_SWEEP, run_health_test
from lm19.protocol import PARAM_IH, PARAM_UH, WIRE_STEP, LM19Serial, encode_ih, encode_uh, reads_as_told
from lm19.simulator import constants as sim
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import (
    SPECIMEN_NOMINAL,
    SPECIMEN_WEAK,
    SPECIMEN_WORN,
    SpecimenSpec,
)

PENTODE = "EL84"
HEATED_BY_CURRENT = "PCC84"
REFERENCE_MODE_TYPE = "type"

# Long enough for the heater to be up and the cathode to have followed it
# before the test starts, as preheat leaves them. Simulated seconds, so it is
# free.
PREHEAT_S = 90.0

OP = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "uh": 6.3, "ih": 0.0}
SRK = {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 1}


def _plan(**overrides):
    plan = {"op": dict(OP), "srk": dict(SRK)}
    plan.update(overrides)
    return plan


def _op_point(measurement):
    """The operating point as it was actually measured."""
    for point in measurement["measurement_points"]:
        if point.get("step") == "op":
            return point
    raise AssertionError("no operating point in the measurement")


@pytest.fixture(scope="module")
def lamps():
    return load_lamps()


@pytest.fixture(scope="module")
def config():
    """The application's own configuration, not a stand-in.

    The waits it asks for are what the simulated clock makes free, so there
    is no reason to test against anything else.
    """
    return load_app_config()


@pytest.fixture(scope="module")
def reference(lamps):
    """A type reference equal to the catalogue's nominal figures.

    Built here rather than read from the instrument's reference files: a
    scenario must not depend on what somebody curated into those, and the
    catalogue is what "nominal for this type" means anyway.
    """
    lamp = find_lamp(lamps, PENTODE)
    return {"reference": {"ia": lamp.ia, "s": lamp.s, "r": lamp.r,
                          "k": lamp.k}}


@pytest.fixture
def bench(lamps, config, reference):
    """A simulated instrument with the application's link to it."""
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own) as clock:
        def run(specimen, *, plan=None, ref=None, emission=False,
                limits=None, tube_type=PENTODE):
            own.set_limits(limits)
            own.insert(tube_type, specimen)
            link = LM19Serial(SIMULATED_PORT)
            link.ser = own.open_port()
            lamp = find_lamp(lamps, tube_type)

            # Preheat, the way the application does before a Health run.
            link.set_param("Uh", encode_uh(lamp.uh))
            link.set_param("Ih", encode_ih(lamp.ih))
            time.sleep(PREHEAT_S)

            identity = (specimen if isinstance(specimen, str)
                        else specimen.specimen_id)
            return run_health_test(
                client=link, lamp=lamp, cfg=config,
                calibration=CalibrationData(), lamp_id=identity,
                name=f"sim {identity}", reference_mode=REFERENCE_MODE_TYPE,
                reference=ref if ref is not None else reference,
                emission_enabled=emission, warmup_s=0,
                measurement_plan=plan or _plan())

        run.session = own
        run.clock = clock
        yield run


class TestAFreshTubeMeasuresWell:
    def test_the_measurement_is_physically_sane(self, bench):
        measurement = bench(SPECIMEN_NOMINAL)
        raw = measurement["health"]["raw"]
        srk = measurement["srk"]

        # Orders of magnitude, not just "not None": an EL84 at 250 V with
        # a few volts of bias passes tens of milliamps, its
        # transconductance is in the units of mA/V and its plate
        # resistance in the tens of kilohms.
        assert 10.0 < raw["ia_op"] < 100.0, raw
        assert 2.0 < srk["s"] < 25.0, srk
        assert 5.0 < srk["r"] < 200.0, srk
        assert srk["k"] > 0.0, srk
        assert measurement["measurement_points"], "no points recorded"

    def test_the_uncertainty_is_reported(self, bench):
        """A figure without its uncertainty is a figure that cannot be used."""
        srk = bench(SPECIMEN_NOMINAL)["srk"]
        assert 0.0 < srk["uncertainty"]["s_rel"] < 1.0, srk["uncertainty"]

    def test_the_verdict_and_its_metrics_are_there(self, bench):
        health = bench(SPECIMEN_NOMINAL)["health"]
        assert health["verdict"]
        assert health["index"] is not None
        assert health["metrics"]["ia_pct"] > 0.0

    def test_the_operating_point_is_the_one_asked_for(self, bench):
        point = _op_point(bench(SPECIMEN_NOMINAL))
        assert point["ua"] == pytest.approx(OP["ua"], abs=3.0)
        assert point["ug1"] == pytest.approx(OP["ug1"], abs=0.3)
        assert point["ug2"] == pytest.approx(OP["ug2"], abs=3.0)
        assert point["uh"] == pytest.approx(OP["uh"], abs=0.2)

    def test_it_costs_no_wall_time(self, bench):
        """The whole reason these scenarios can be in the suite at all."""
        started = time.perf_counter()
        bench(SPECIMEN_NOMINAL)
        assert time.perf_counter() - started < 10.0
        assert bench.clock.now > 10.0, "the instrument skipped its own time"


class TestWearShowsUp:
    """A spent cathode and a weak one are different findings.

    Transconductance down with an intact cathode is not wear, and the two
    must not come out the same — which is why the specimens keep them
    apart and why these pins compare specimens against each other rather
    than against a threshold.
    """

    def test_a_weak_tube_passes_less_current_than_a_fresh_one(self, bench):
        fresh = bench(SPECIMEN_NOMINAL)["health"]["raw"]["ia_op"]
        weak = bench(SPECIMEN_WEAK)["health"]["raw"]["ia_op"]
        assert weak < fresh
        assert weak / fresh == pytest.approx(sim.SPECIMEN_WEAK_GM_SCALE,
                                             rel=0.3)

    def test_a_weak_tube_scores_lower(self, bench):
        fresh = bench(SPECIMEN_NOMINAL)["health"]
        weak = bench(SPECIMEN_WEAK)["health"]
        assert weak["index"] < fresh["index"]

    def test_a_weak_tube_has_less_transconductance(self, bench):
        """The measured quantity, not just the score."""
        assert bench(SPECIMEN_WEAK)["srk"]["s"] < \
            bench(SPECIMEN_NOMINAL)["srk"]["s"]


class TestTheEmissionSweep:
    def test_a_worn_cathode_has_less_reserve_than_a_fresh_one(self, bench):
        sweep_plan = _plan(emission={"mode": EMISSION_MODE_SWEEP})
        fresh = bench(SPECIMEN_NOMINAL, emission=True, plan=sweep_plan)
        worn = bench(SPECIMEN_WORN, emission=True, plan=sweep_plan)

        fresh_ratio = fresh["health"]["metrics"]["emission_ratio"]
        worn_ratio = worn["health"]["metrics"]["emission_ratio"]
        assert fresh_ratio is not None and worn_ratio is not None
        assert worn_ratio < fresh_ratio, (fresh_ratio, worn_ratio)

    def test_the_knee_is_looked_for_and_its_confidence_reported(self, bench):
        measurement = bench(SPECIMEN_WORN, emission=True,
                            plan=_plan(emission={"mode": EMISSION_MODE_SWEEP}))
        sweep = measurement["health"]["emission_sweep"]
        assert sweep["mode"] == EMISSION_MODE_SWEEP
        assert sweep["curve"], "the sweep collected nothing"
        # Every outcome of the knee detector is labelled, never implied.
        assert sweep["knee_confidence"] is not None
        assert measurement["health"]["metrics"][
            "emission_knee_confidence"] == sweep["knee_confidence"]

    def test_the_sweep_stays_above_the_absolute_heater_floor(self, bench,
                                                             config):
        """Below the floor a cathode has no space charge to shield it at all,
        so deep starvation is not something the test may do to a tube."""
        measurement = bench(SPECIMEN_WORN, emission=True,
                            plan=_plan(emission={"mode": EMISSION_MODE_SWEEP}))
        sweep = measurement["health"]["emission_sweep"]
        ratios = [point["ratio"] for point in sweep["curve"]]
        assert min(ratios) < 1.0, "the heater was never lowered"
        assert min(ratios) >= config.health_emission_uh_sweep_abs_min_ratio, min(ratios)
        # And the heater really went where the ratio says it did.
        for point in sweep["curve"]:
            assert point["uh"] == pytest.approx(OP["uh"] * point["ratio"],
                                                abs=0.15), point

    @pytest.mark.parametrize("tube_type, heater", [(PENTODE, PARAM_UH), (HEATED_BY_CURRENT, PARAM_IH)])
    def test_no_step_is_read_with_the_heater_on_its_way(self, bench, lamps, caplog, tube_type, heater):
        """The supply of the heater takes a second and a half to a volt. A step
        cut short is read at a heater it had left behind already; so many
        volts lie behind an ampere that a current is reached later still."""
        lamp = find_lamp(lamps, tube_type)
        op = {"ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2, "uh": lamp.uh, "ih": lamp.ih}
        measurement = bench(SPECIMEN_WORN, emission=True, tube_type=tube_type,
                            plan=_plan(op=op, emission={"mode": EMISSION_MODE_SWEEP}))
        key = heater.lower()
        told = [step["ratio"] * op[key] for step in measurement["health"]["emission_sweep"]["curve"][1:]]
        read = [point[key] for point in measurement["measurement_points"] if point["step"] == "emission_80"]
        assert len(read) == len(told) >= 4
        assert [pair for pair in zip(told, read) if not reads_as_told(heater, *pair, WIRE_STEP[heater])] == []
        assert "failed to settle" not in caplog.text

    def test_the_heater_comes_back_to_nominal(self, bench):
        """Whatever the sweep does, the tube must not be left starved."""
        bench(SPECIMEN_WORN, emission=True,
              plan=_plan(emission={"mode": EMISSION_MODE_SWEEP}))
        state = bench.session.state()
        assert state.setpoint["Uh"] == pytest.approx(OP["uh"], abs=0.2)


class TestTheBiasServo:
    """The servo exists because transconductance depends on current.

    Its own pins live on the reference implementation; what these add is
    that the whole chain works against an instrument that has to be walked
    there step by step, and that the wear figure survives it.
    """

    def _with_reference_above(self, bench, specimen, factor):
        fixed = bench(specimen)
        target_ia = fixed["health"]["raw"]["ia_op"] * factor
        reference = {"reference": {"ia": target_ia, "s": 11.0, "r": 40.0,
                                   "k": 19.0}}
        servo = bench(specimen, ref=reference,
                      plan=_plan(bias_servo={"enabled": True}))
        return fixed, servo, target_ia

    def test_it_walks_the_bias_to_the_reference_current(self, bench):
        fixed, servo, target_ia = self._with_reference_above(
            bench, SPECIMEN_WEAK, 1.2)
        state = servo["health"]["bias_servo"]
        assert state["status"] == BIAS_SERVO_OK, state
        # Toward more current: a less negative grid.
        assert state["ug1"] > OP["ug1"]
        # The tube itself stands a sixth below the reference.
        assert servo["health"]["raw"]["ia_op"] == pytest.approx(target_ia,
                                                                rel=0.02)
        assert servo["health"]["raw"]["ia_op"] > \
            fixed["health"]["raw"]["ia_op"]

    def test_the_shift_is_reported_as_a_diagnostic(self, bench):
        _fixed, servo, _target = self._with_reference_above(
            bench, SPECIMEN_WEAK, 1.2)
        shift = servo["health"]["metrics"]["bias_shift_v"]
        assert shift is not None and shift > 0.0

    def test_the_wear_figure_survives_the_servo(self, bench):
        """With the servo on, Ia% is ~100 by construction — the wear number
        has to be kept separately or it is lost."""
        _fixed, servo, _target = self._with_reference_above(
            bench, SPECIMEN_WEAK, 1.2)
        metrics = servo["health"]["metrics"]
        assert metrics["ia_plan_pct"] is not None
        assert metrics["ia_plan_pct"] < metrics["ia_pct"]

    def test_the_conditions_keep_the_planned_bias(self, bench):
        """Matching groups by conditions, so they must describe the plan,
        not where this particular tube's servo ended up."""
        _fixed, servo, _target = self._with_reference_above(
            bench, SPECIMEN_WEAK, 1.2)
        conditions = servo["conditions"]
        assert conditions["ug1"] == pytest.approx(OP["ug1"], abs=0.01)
        assert conditions["bias_servo"] is True

    def test_every_probe_is_recorded(self, bench):
        _fixed, servo, _target = self._with_reference_above(
            bench, SPECIMEN_WEAK, 1.2)
        steps = [str(point.get("step", ""))
                 for point in servo["measurement_points"]]
        assert any("bias" in step for step in steps), steps


class TestProtectionDuringAHealthTest:
    """Both protections, because they are different mechanisms.

    The instrument's own register is hardware; the dissipation ceiling is
    the application's arithmetic. Each must stop the test and say why —
    neither may leave a partial result looking like a measurement.
    """

    def test_the_hardware_register_stops_the_test_and_names_the_flag(
            self, bench):
        from lm19.simulator.device import DeviceLimits

        with pytest.raises(RuntimeError) as excinfo:
            bench(SPECIMEN_NOMINAL,
                  limits=DeviceLimits(ia_max_ma=2.0, ig2_max_ma=1.0,
                                      ih_max_a=2.5))
        assert "Ia" in str(excinfo.value), str(excinfo.value)

    def test_the_dissipation_ceiling_is_a_typed_failure_with_a_payload(
            self, bench, lamps, config, reference):
        """The application's own check, with a limit no EL84 can respect."""
        import dataclasses

        from lm19.scan.exceptions import HealthProtectionError

        lamp = dataclasses.replace(find_lamp(lamps, PENTODE), pa_max=0.5)
        own = bench.session
        own.insert(PENTODE, SPECIMEN_NOMINAL)
        link = LM19Serial(SIMULATED_PORT)
        link.ser = own.open_port()
        link.set_param("Uh", encode_uh(lamp.uh))
        link.set_param("Ih", encode_ih(lamp.ih))
        time.sleep(PREHEAT_S)

        with pytest.raises(HealthProtectionError) as excinfo:
            run_health_test(
                client=link, lamp=lamp, cfg=config,
                calibration=CalibrationData(), lamp_id="pa", name="pa",
                reference_mode=REFERENCE_MODE_TYPE, reference=reference,
                emission_enabled=False, warmup_s=0, measurement_plan=_plan())
        assert str(excinfo.value), "the error carries no diagnosis"


class TestAPopulationCanBeMatched:
    """What a population of identities is for: a pair out of a box of four.

    With one identity per preset this could not be written at all, which is
    why the panel takes an identity of its own.
    """

    SPREAD = {"T-1": 1.00, "T-2": 0.99, "T-3": 0.90, "T-4": 0.70}

    def _box(self, bench):
        return [bench(SpecimenSpec(identity, gm_scale=scale))
                for identity, scale in self.SPREAD.items()]

    def test_the_box_measures_four_different_tubes(self, bench):
        entries = self._box(bench)
        currents = [entry["health"]["raw"]["ia_op"] for entry in entries]
        assert len(set(round(value, 3) for value in currents)) == 4, currents
        assert currents == sorted(currents, reverse=True), currents

    def test_the_closest_two_are_paired(self, bench):
        from lm19.tube_matching import match_tubes

        result = match_tubes(self._box(bench), group_size=2)
        assert result.groups, f"no pair was formed: {result.unmatched}"
        closest = {"T-1", "T-2"}
        formed = [{record.lamp_id for record in group.records}
                  for group in result.groups]
        assert closest in formed, formed

    def test_a_quad_takes_all_four(self, bench):
        from lm19.tube_matching import match_tubes

        result = match_tubes(self._box(bench), group_size=4)
        assert result.groups, f"no quad was formed: {result.unmatched}"
        assert ({record.lamp_id for record in result.groups[0].records}
                == set(self.SPREAD))
