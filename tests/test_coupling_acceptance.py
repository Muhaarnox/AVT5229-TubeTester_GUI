"""Acceptance of the winding-coupling stage model against published tables.

The stage is computed on the valve equation the source itself used for
its tables, with that source's parameters, so what is compared is the
coupling model and not a valve fit.

What is compared and how tightly:

* maximum power, at the drive where the conducting valve's grid just
  reaches its cathode: within 5 % of the CALCULATED row. The stage model
  is lossless while the source states a 3 % insertion loss for its row;
  the band is wide enough for either reading and for two-digit rounding;
* drive range of the grid against ground: within 0.5 V;
* resistance of the pair seen from the anode winding: within 10 %, on a
  linear valve with the small-signal parameters the source measured
  (the source computed that column from them, not from its equation).

Tables 3.2.1 and 3.12.2, figure 3.10.2 and section 3.13 of "Special
Coupling Techniques Between the Valves and the Transformer",
see SOURCES_INDEX.md
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pytest

from lm19.amplifier import (
    PushPullLoadLine,
    StageCoupling,
    build_stage_load_line,
    compute_distortion_dft_pp,
    grid_cathode_voltage,
    model_gm_ra,
    pp_joint_trajectory,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import CIRCUIT_PP
from lm19.tube_catalog import MODE_CONNECTION_ULTRALINEAR
from tests._coupling_stubs import (
    SOURCE_BIAS_V,
    SOURCE_IDLE_MA,
    SOURCE_SUPPLY_V,
    SOURCE_VALVE_DG2,
    LinearValve,
    SourceEquationValve,
)

# ── acceptance bands ──
POWER_TOLERANCE = 0.05
DRIVE_TOLERANCE_V = 0.5
RESISTANCE_TOLERANCE = 0.10
IDLE_TOLERANCE_MA = 0.1
# The stage solver never lets the winding resistance fall below one ohm,
# and the windings hand that DC drop on to grid and screen like any other
# anode voltage change: with half of it on the grid (unity coupling) the
# idle current moves by 0.2 mA.
IDLE_SHIFT_TOLERANCE_MA = 0.5

# ── the source's test amplifier ──
ZAA_KOHM = 3.296                # anode-to-anode impedance of the anode winding
UNITY_COUPLED_ZAA_KOHM = 1.0    # the same for the unity-coupled transformer
# Small-signal data the source measured at its operating point.
MEASURED_S_MA_V = 4.53          # per valve
MEASURED_RI_EFF_OHM = 15700.0   # pair of pentodes, i.e. two valves in parallel
# Bias of the unity-coupled example that idles at about 5 mA per valve.
LOW_IDLE_BIAS_V = -42.5

# ── units and numerics ──
MW_PER_W = 1000.0
OHM_PER_KOHM = 1000.0
BISECTION_STEPS = 50
TRAJECTORY_POINTS = 5           # rest point in the middle, peaks at the ends
SANE_THD_MAX_PCT = 70.0


@dataclass(frozen=True)
class SourceRow:
    """One circuit of the source: its windings and the calculated row."""

    name: str
    screen_tap: float           # screen winding / anode winding
    cathode_winding: float      # cathode winding / anode winding
    zaa_kohm: float
    pmax_w: float
    ri_eff_ohm: Optional[float]     # None: an input of the source, not a result

    @property
    def coupling(self) -> StageCoupling:
        return StageCoupling(screen_tap=self.screen_tap,
                             cathode_winding=self.cathode_winding)


ROWS: Tuple[SourceRow, ...] = (
    SourceRow("plain_pentode", 0.0, 0.0, ZAA_KOHM, 74.0, None),
    SourceRow(MODE_CONNECTION_ULTRALINEAR, 0.33, 0.0, ZAA_KOHM, 55.0, 2541.0),
    SourceRow("triode_connection", 1.0, 0.0, ZAA_KOHM, 27.0, 844.0),
    SourceRow("super_pentode", -0.33, 0.1, ZAA_KOHM, 78.0, 1239.0),
    SourceRow("cathode_winding", 0.0, 0.1, ZAA_KOHM, 72.0, 842.0),
    SourceRow("cathode_winding_ultralinear", 0.33, 0.1, ZAA_KOHM, 53.0, 622.0),
    SourceRow("cathode_winding_triode", 1.0, 0.1, ZAA_KOHM, 26.0, 387.0),
    SourceRow("unity_coupled", -1.0, 1.0, UNITY_COUPLED_ZAA_KOHM, 74.0, 55.0),
)
ROWS_BY_NAME: Dict[str, SourceRow] = {row.name: row for row in ROWS}
ROWS_WITH_RESISTANCE: Tuple[SourceRow, ...] = tuple(
    row for row in ROWS if row.ri_eff_ohm is not None)


def _row_id(row: SourceRow) -> str:
    return row.name


def _stage(row: SourceRow, valve: object) -> Tuple[object, PushPullLoadLine]:
    """(model, load line) of the push-pull stage of ``row`` around
    ``valve``, screens fed from the anode supply as in the source."""
    load_line = build_stage_load_line(
        CIRCUIT_PP, SOURCE_SUPPLY_V, row.zaa_kohm, ra_dc=0.0,
        coupling=row.coupling)
    assert isinstance(load_line, PushPullLoadLine)
    model = wrap_model_for_stage(
        valve, row.coupling, ub=SOURCE_SUPPLY_V, ug2_supply=SOURCE_SUPPLY_V)
    return model, load_line


def _trajectory(
    model: object, load_line: PushPullLoadLine, bias: float, half_swing: float,
) -> List[Dict]:
    traj = pp_joint_trajectory(
        model, load_line, bias, half_swing, SOURCE_SUPPLY_V,
        n_points=TRAJECTORY_POINTS)
    assert traj is not None
    return traj["points"]


def _clip_half_swing(
    row: SourceRow, model: object, load_line: PushPullLoadLine, bias: float,
) -> float:
    """Drive half-swing at which the conducting valve's grid reaches its
    cathode at the peak — the source's definition of full drive.

    The root is bracketed by the circuit itself. At the peak the grid is
    at ``bias + half_swing + beta * d`` against the cathode, with ``d``
    the anode-to-cathode voltage minus the supply, and the anode can
    fall by no more than the supply: ``-supply <= d <= 0``.
    """
    lo = -bias
    hi = -bias + row.coupling.beta * SOURCE_SUPPLY_V
    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        peak = _trajectory(model, load_line, bias, mid)[-1]
        if grid_cathode_voltage(peak) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _full_drive(row: SourceRow, bias: float) -> Tuple[float, object, PushPullLoadLine]:
    model, load_line = _stage(row, SourceEquationValve())
    return _clip_half_swing(row, model, load_line, bias), model, load_line


class TestTheValveOfTheSource:
    """Everything below is meaningless if the valve equation is misread."""

    def test_idle_current_of_the_test_amplifier(self) -> None:
        valve = SourceEquationValve()
        assert valve.ia(SOURCE_SUPPLY_V, SOURCE_BIAS_V, SOURCE_SUPPLY_V) == (
            pytest.approx(SOURCE_IDLE_MA, abs=IDLE_TOLERANCE_MA))

    def test_low_idle_bias_of_the_unity_coupled_example(self) -> None:
        valve = SourceEquationValve()
        idle = valve.ia(SOURCE_SUPPLY_V, LOW_IDLE_BIAS_V, SOURCE_SUPPLY_V)
        assert idle == pytest.approx(5.0, abs=0.5)


class TestMaximumPower:
    """Power at full drive, circuit by circuit."""

    @pytest.mark.parametrize("row", ROWS, ids=_row_id)
    def test_power_matches_the_calculated_row(self, row: SourceRow) -> None:
        half_swing, model, load_line = _full_drive(row, SOURCE_BIAS_V)
        dist = compute_distortion_dft_pp(
            model, load_line, SOURCE_BIAS_V, half_swing, SOURCE_SUPPLY_V)
        assert dist is not None
        assert dist["n_not_converged"] == 0
        assert dist["pout_mw"] / MW_PER_W == pytest.approx(
            row.pmax_w, rel=POWER_TOLERANCE)
        assert 0.0 < dist["thd"] < SANE_THD_MAX_PCT

    @pytest.mark.parametrize("row", ROWS, ids=_row_id)
    def test_reported_power_is_the_power_in_the_anode_winding_load(
        self, row: SourceRow,
    ) -> None:
        """The source reads the power off the anode swing against GROUND:
        P = 2 * dVa^2 / Zaa. The stage model works anode-to-cathode, where
        the swing is (1 + gamma) times larger and the load (1 + gamma)^2
        times larger — its power must come out the same."""
        half_swing, model, load_line = _full_drive(row, SOURCE_BIAS_V)
        points = _trajectory(model, load_line, SOURCE_BIAS_V, half_swing)
        rest, peak = points[len(points) // 2], points[-1]
        swing_anode_to_ground = (
            (rest["ua"] - peak["ua"]) / (1.0 + row.cathode_winding))
        source_power_w = (2.0 * swing_anode_to_ground ** 2
                          / (row.zaa_kohm * OHM_PER_KOHM))
        dist = compute_distortion_dft_pp(
            model, load_line, SOURCE_BIAS_V, half_swing, SOURCE_SUPPLY_V)
        assert dist is not None
        assert dist["pout_mw"] / MW_PER_W == pytest.approx(
            source_power_w, rel=1e-3)
        assert source_power_w == pytest.approx(row.pmax_w, rel=POWER_TOLERANCE)

    @pytest.mark.parametrize("row", ROWS, ids=_row_id)
    def test_windings_leave_the_idle_point_alone(self, row: SourceRow) -> None:
        """At rest the windings carry no signal voltage: every circuit
        idles at the current of the plain pentode."""
        half_swing, model, load_line = _full_drive(row, SOURCE_BIAS_V)
        dist = compute_distortion_dft_pp(
            model, load_line, SOURCE_BIAS_V, half_swing, SOURCE_SUPPLY_V)
        assert dist is not None
        assert dist["iq_per_tube"] == pytest.approx(
            SOURCE_IDLE_MA, abs=IDLE_SHIFT_TOLERANCE_MA)

    def test_full_drive_lets_the_grid_just_reach_the_cathode(self) -> None:
        """Self-check of the full-drive search on a circuit where the
        drive voltage and the grid-to-cathode voltage differ."""
        row = ROWS_BY_NAME["cathode_winding"]
        half_swing, model, load_line = _full_drive(row, SOURCE_BIAS_V)
        points = _trajectory(model, load_line, SOURCE_BIAS_V, half_swing)
        assert grid_cathode_voltage(points[-1]) == pytest.approx(0.0, abs=1e-6)
        assert points[-1]["ug1"] > 1.0      # the drive itself is far above it


class TestDriveRange:
    """Grid voltage against ground at full drive."""

    @pytest.mark.parametrize("name,bias,v_max,v_min", [
        # no cathode winding: the grid swings between 0 and twice the bias
        ("plain_pentode", SOURCE_BIAS_V, 0.0, -72.4),
        (MODE_CONNECTION_ULTRALINEAR, SOURCE_BIAS_V, 0.0, -72.4),
        ("triode_connection", SOURCE_BIAS_V, 0.0, -72.4),
        # cathode winding of a tenth of the anode winding:
        # Vg1 = 34.18 - i * 14.07 V, i = 0..10
        ("cathode_winding", SOURCE_BIAS_V, 34.18, 34.18 - 10 * 14.07),
        # unity coupled, low idle current
        ("unity_coupled", LOW_IDLE_BIAS_V, 192.9, -278.0),
    ])
    def test_drive_range_matches_the_source(
        self, name: str, bias: float, v_max: float, v_min: float,
    ) -> None:
        half_swing, _model, _load_line = _full_drive(ROWS_BY_NAME[name], bias)
        assert bias + half_swing == pytest.approx(v_max, abs=DRIVE_TOLERANCE_V)
        assert bias - half_swing == pytest.approx(v_min, abs=DRIVE_TOLERANCE_V)

    def test_cathode_winding_multiplies_the_drive(self) -> None:
        """The price of the cathode winding is drive voltage: about twice
        the pentode's for a tenth of the turns, several times for unity
        coupling."""
        plain, _m, _l = _full_drive(ROWS_BY_NAME["plain_pentode"], SOURCE_BIAS_V)
        tenth, _m, _l = _full_drive(
            ROWS_BY_NAME["cathode_winding"], SOURCE_BIAS_V)
        unity, _m, _l = _full_drive(
            ROWS_BY_NAME["unity_coupled"], SOURCE_BIAS_V)
        assert 1.5 * plain < tenth < 2.5 * plain
        assert unity > 5.0 * plain


class TestOutputResistance:
    """Resistance of the pair seen from the anode winding."""

    @staticmethod
    def _measured_valve() -> LinearValve:
        """Linear valve with the source's measured small-signal data and
        the screen-current share its equation gives at the idle point."""
        equation = SourceEquationValve()
        point = (SOURCE_SUPPLY_V, SOURCE_BIAS_V, SOURCE_SUPPLY_V)
        sigma = equation.ig2(*point) / equation.ia(*point)
        ri_valve_kohm = 2.0 * MEASURED_RI_EFF_OHM / OHM_PER_KOHM
        return LinearValve(
            MEASURED_S_MA_V, ri_valve_kohm, 1.0 / SOURCE_VALVE_DG2,
            sigma=sigma)

    def _pair_resistance_ohm(self, row: SourceRow) -> float:
        model, _load_line = _stage(row, self._measured_valve())
        params = model_gm_ra(
            model, SOURCE_SUPPLY_V, SOURCE_BIAS_V, SOURCE_SUPPLY_V)
        assert params is not None
        # anode-to-cathode resistance of one valve -> resistance against
        # the anode winding alone -> two valves in parallel
        per_valve = (params["ra"] * OHM_PER_KOHM
                     / (1.0 + row.cathode_winding) ** 2)
        return per_valve / 2.0

    @pytest.mark.parametrize("row", ROWS_WITH_RESISTANCE, ids=_row_id)
    def test_resistance_matches_the_calculated_row(
        self, row: SourceRow,
    ) -> None:
        assert self._pair_resistance_ohm(row) == pytest.approx(
            row.ri_eff_ohm, rel=RESISTANCE_TOLERANCE)

    def test_the_pentode_row_is_the_measured_input(self) -> None:
        row = ROWS_BY_NAME["plain_pentode"]
        assert row.ri_eff_ohm is None
        assert self._pair_resistance_ohm(row) == pytest.approx(
            MEASURED_RI_EFF_OHM, rel=1e-9)

    def test_circuits_rank_as_in_the_source(self) -> None:
        """Local feedback lowers the resistance in the same order of
        circuits as in the source's table."""
        by_source = sorted(ROWS_WITH_RESISTANCE,
                           key=lambda row: row.ri_eff_ohm or 0.0)
        by_model = sorted(ROWS_WITH_RESISTANCE, key=self._pair_resistance_ohm)
        assert [r.name for r in by_model] == [r.name for r in by_source]
