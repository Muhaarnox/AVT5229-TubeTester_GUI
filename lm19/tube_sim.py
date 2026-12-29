"""The Koren model of a tube (:class:`TubeModel`): of the reference
(:func:`load_model`), fitted to a measurement (:func:`fit_koren`), and the
measurement points it would give. The equations are those of ``lm19.koren``,
the reference sets — of tube_params.json.

No Qt dependencies. Used by tests and (optionally) by the app for demo mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from lm19.koren import (
    _fit_koren_scipy,
    _fit_pentode_scipy,
    _koren_ia,
    _koren_ia_pentode,
    _koren_ig2_pentode,
)
from lm19.tube_params import KorenParams, lookup_tube, list_tubes
from lm19.tube_model_base import (
    MODEL_TYPE_KOREN,
    ModelFitResult,
    ScanGrid as ScanGrid,
    Volts,
    build_fit_result,
    extract_arrays,
    register_model,
    same_shape,
    scan_of,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    MA_PER_A,
)


@dataclass
class TubeModel:
    """Simulated tube with Koren model parameters.

    Can generate measurement points in the standard LM19 format.
    Satisfies TubeModelProtocol.
    """
    name: str
    topology: str
    koren: KorenParams
    uh: float = 6.3
    ih: float = 0.3
    pa_max: float = 12.5
    model_type: str = MODEL_TYPE_KOREN
    # what is wrong with the fit it came of (``tube_model_base.fit_warnings_of``)
    fit_warnings: Tuple[Dict, ...] = field(default=(), repr=False, compare=False)

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        """Compute Ia (mA) at a single operating point."""
        k = self.koren
        if self.topology == TOPOLOGY_TRIODE:
            ia_amps = _koren_ia(
                np.float64(ua), np.float64(ug1),
                k.mu, k.ex, k.kg1, k.kp, k.kvb,
            )
        else:
            ia_amps = _koren_ia_pentode(
                np.float64(ua), np.float64(ug1), np.float64(ug2),
                k.mu, k.ex, k.kg1, k.kp, k.kvb,
            )
        return float(ia_amps) * MA_PER_A

    def ia_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        """Vectorized Ia (mA) over broadcastable arrays — same Koren math
        as scalar ``ia()``, evaluated element-wise (optimizer hot path)."""
        k = self.koren
        ua_a = np.asarray(ua, dtype=float)
        ug1_a = np.asarray(ug1, dtype=float)
        if self.topology == TOPOLOGY_TRIODE:
            ia_amps = _koren_ia(ua_a, ug1_a, k.mu, k.ex, k.kg1, k.kp, k.kvb)
        else:
            ia_amps = _koren_ia_pentode(
                ua_a, ug1_a, np.asarray(ug2, dtype=float),
                k.mu, k.ex, k.kg1, k.kp, k.kvb,
            )
        return np.asarray(ia_amps, dtype=float) * MA_PER_A

    def ig2(self, ua: float, ug1: float, ug2: float) -> float:
        """Compute Ig2 (mA) for pentodes. Returns 0 for triodes.

        ua is accepted for TubeModelProtocol compatibility (Dempwolf needs it)
        but ignored by the Koren model.
        """
        if self.topology == TOPOLOGY_TRIODE or self.koren.kg2 is None:
            return 0.0
        k = self.koren
        ig2_amps = _koren_ig2_pentode(
            np.float64(ug1), np.float64(ug2),
            k.mu, k.ex, k.kg2,
        )
        return float(ig2_amps) * MA_PER_A

    def ig2_array(self, ua: Volts, ug1: Volts, ug2: Volts = 0.0) -> np.ndarray:
        """Vectorized Ig2 (mA) over broadcastable arrays — same Koren math
        as scalar ``ig2()``, element-wise. ``ua`` only sets the shape: the
        Koren screen current does not depend on the anode voltage."""
        ua_a, ug1_a, ug2_a = same_shape(ua, ug1, ug2)
        if self.topology == TOPOLOGY_TRIODE or self.koren.kg2 is None:
            return np.zeros(ua_a.shape, dtype=float)
        k = self.koren
        ig2_amps = _koren_ig2_pentode(ug1_a, ug2_a, k.mu, k.ex, k.kg2)
        return np.asarray(ig2_amps, dtype=float) * MA_PER_A

    def params_dict(self) -> Dict:
        """Return Koren parameters as a plain dict."""
        d = {
            "mu": self.koren.mu,
            "ex": self.koren.ex,
            "kg1": self.koren.kg1,
            "kp": self.koren.kp,
            "kvb": self.koren.kvb,
        }
        if self.koren.kg2 is not None:
            d["kg2"] = self.koren.kg2
        return d

    def generate_scan(self, grid: ScanGrid) -> List[Dict]:
        """Generate measurement points matching LM19 scan format."""
        return scan_of(self, grid)


def load_model(tube_name: str) -> Optional[TubeModel]:
    """Load a tube model from tube_params.json by name or alias.

    Returns TubeModel or None if tube not found in database.
    """
    ref = lookup_tube(tube_name)
    if ref is None or ref.koren is None:
        return None
    return TubeModel(
        name=ref.name,
        topology=ref.topology,
        koren=ref.koren,
    )


TRIODE_PRESETS: Dict[str, ScanGrid] = {
    "12AX7": ScanGrid(
        ua=(0, 300, 10), ug1=(-4, 0, 0.5), uh=12.6, ih=0.15,
    ),
    "12AU7": ScanGrid(
        ua=(0, 300, 10), ug1=(-20, 0, 2), uh=12.6, ih=0.15,
    ),
    "6SN7": ScanGrid(
        ua=(0, 300, 10), ug1=(-12, 0, 1), uh=6.3, ih=0.6,
    ),
}

PENTODE_PRESETS: Dict[str, ScanGrid] = {
    "EL34": ScanGrid(
        ua=(0, 400, 10), ug1=(-30, 0, 3),
        ug2=(250, 250, 1), uh=6.3, ih=1.5,
    ),
    "EL84": ScanGrid(
        ua=(0, 300, 10), ug1=(-15, 0, 1.5),
        ug2=(250, 250, 1), uh=6.3, ih=0.76,
    ),
    "KT88": ScanGrid(
        ua=(0, 500, 10), ug1=(-40, 0, 4),
        ug2=(250, 250, 1), uh=6.3, ih=1.6,
    ),
    "6L6": ScanGrid(
        ua=(0, 400, 10), ug1=(-25, 0, 2.5),
        ug2=(250, 250, 1), uh=6.3, ih=0.9,
    ),
    "EL34_triode_connected": ScanGrid(
        ua=(0, 400, 10), ug1=(-30, 0, 3),
        ug2_track_ua=True, ug2_offset=0, uh=6.3, ih=1.5,
    ),
    "EL84_multi_ug2": ScanGrid(
        ua=(0, 300, 10), ug1=(-15, 0, 3),
        ug2=(150, 300, 50), uh=6.3, ih=0.76,
    ),
}


def quick_triode(name: str = "12AX7") -> Tuple[TubeModel, List[Dict]]:
    """Load model + generate scan in one call. For tests."""
    model = load_model(name)
    if model is None:
        raise ValueError(f"Unknown triode: {name}")
    grid = TRIODE_PRESETS.get(name, TRIODE_PRESETS["12AX7"])
    return model, model.generate_scan(grid)


def quick_pentode(name: str = "EL84") -> Tuple[TubeModel, List[Dict]]:
    """Load model + generate scan in one call. For tests."""
    model = load_model(name)
    if model is None:
        raise ValueError(f"Unknown pentode: {name}")
    grid = PENTODE_PRESETS.get(name, PENTODE_PRESETS["EL84"])
    return model, model.generate_scan(grid)


# ==========================================================================
# fit_koren — fit-only (no file write), returns ModelFitResult
# ==========================================================================

def fit_koren(points: List[Dict], topology: str,
              ref_koren: Optional[KorenParams] = None) -> ModelFitResult:
    """Fit Koren model to measured data (no file I/O).

    Args:
        points: measurement dicts with ua, ug1, ug2, ia, ig2 keys.
        topology: "triode", "pentode", or "triode_connected" (a pentode
            in it is fitted as a triode).
        ref_koren: the set of the tube in the reference, for the fit to
            set out from as well.

    Returns:
        ModelFitResult with fitted TubeModel ready for evaluation.

    Raises:
        ModelFitError: if not enough valid data points.
    """
    if topology != TOPOLOGY_PENTODE:
        topology = TOPOLOGY_TRIODE
    data = extract_arrays(points, topology=topology)

    fit_warnings: List[Dict] = []
    ig2_pred: Optional[np.ndarray] = None
    if topology == TOPOLOGY_TRIODE:
        numbers, _, converged = _fit_koren_scipy(
            data.ua, data.ug1, data.ia, ref_koren, warnings_out=fit_warnings)
        ia_pred = _koren_ia(data.ua, data.ug1, *numbers)
    else:
        # (without Ig2 data the residual carries no kg2 gradient — kg2 stays at
        # the initial guess, yet model.ig2() will happily fabricate a screen
        # current from it: MODEL_WARN_NO_IG2)
        numbers, _, converged = _fit_pentode_scipy(
            data.ua, data.ug1, data.ug2, data.ia, data.ig2, ref_koren, warnings_out=fit_warnings)
        mu, ex, _kg1, _kp, _kvb, kg2 = numbers
        ia_pred = _koren_ia_pentode(data.ua, data.ug1, data.ug2, *numbers[:5])
        if data.has_ig2:
            ig2_pred = _koren_ig2_pentode(data.ug1, data.ug2, mu, ex, kg2)

    return build_fit_result(
        model_type=MODEL_TYPE_KOREN,
        topology=topology,
        model=TubeModel(name="fit", topology=topology,
                        koren=KorenParams(*(float(number) for number in numbers))),
        ua=data.ua,
        ug1=data.ug1,
        ia_pred_A=ia_pred,
        ia_meas_A=data.ia,
        n_points=data.n_points,
        ig2_pred_A=ig2_pred,
        ig2_meas_A=data.ig2,
        converged=converged,
        warnings=fit_warnings,
    )


# ==========================================================================
# Register Koren in MODEL_REGISTRY
# ==========================================================================

register_model(
    model_type=MODEL_TYPE_KOREN,
    label="Koren",
    loader=load_model,
    fitter=fit_koren,
    list_tubes=list_tubes,
)
