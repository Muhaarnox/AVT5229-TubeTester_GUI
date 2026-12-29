"""Hardware-safety: the refinement of a tied screen keeps Ua >= Ug2.

A conducting pentode whose Ua falls below Ug2 draws a screen-grid current spike
that can destroy the screen grid. A curve is refined from its top down, and
each step of that goes by its direction: the screen comes down before the
anode does. (The order of the sweeps themselves, a new level of the screen and
the way back after a trip among them: ``test_electrode_order.py``.)

The test records the ordered (param, value) settle calls and replays the
Ua/Ug2 state.
"""
from unittest.mock import patch

from lm19.scan.refine import _refine_curve_inline
from lm19.scan.settings import ScanRange, ScanSettings


def _refine_settings(**kw):
    d = dict(
        ua=ScanRange(0, 100, 20), ug1=ScanRange(-2, -2, 0),
        ug2=ScanRange(0, 0, 0), uh=6.3, ih=0.0,
        is_triode=False, ug2_track_ua=True, ug2_offset=0.0,
        refine_enabled=True, refine_max_depth=1,
        refine_min_step_ua=3.0, refine_onset_ma=0.5,
        refine_curvature_thr=0.15, refine_gradient_ratio=3.0,
        refine_ig2_delta_min=0.5, refine_delta_ia_thr=0.25,
    )
    d.update(kw)
    return ScanSettings(**d)


class TestTrackRefineOrdering:
    """Ug2-track refine never leaves Ua below Ug2."""

    @patch("time.sleep")
    def test_track_refine_keeps_ua_at_or_above_ug2(self, _):
        s = _refine_settings()
        ua_vals = [0, 20, 40, 60, 80, 100]
        # Onset at Ua~40 → refine produces midpoints; the first is a big drop
        # from the coarse top (Ua=100) where the old order spiked.
        pts = [
            {"ua": 0, "ug1": -2.0, "ug2": 0.0, "ia": 0.0, "ig2": 0.0},
            {"ua": 20, "ug1": -2.0, "ug2": 20.0, "ia": 0.0, "ig2": 0.0},
            {"ua": 40, "ug1": -2.0, "ug2": 40.0, "ia": 50.0, "ig2": 0.0},
            {"ua": 60, "ug1": -2.0, "ug2": 60.0, "ia": 55.0, "ig2": 0.0},
            {"ua": 80, "ug1": -2.0, "ug2": 80.0, "ia": 57.0, "ig2": 0.0},
            {"ua": 100, "ug1": -2.0, "ug2": 100.0, "ia": 58.0, "ig2": 0.0},
        ]
        ops = []
        st = {"ua": 0.0, "ug2": 0.0}

        def settle_ua(ua):
            ops.append(("ua", ua)); st["ua"] = ua; return ua

        def settle_ug2(ug2):
            ops.append(("ug2", ug2)); st["ug2"] = ug2; return ug2

        def read_point():
            ia = {10: 0.0, 30: 25.0, 50: 52.0}.get(st["ua"], 1.0)
            return {"ua": st["ua"], "ug1": -2.0, "ug2": st["ug2"], "ia": ia,
                    "ig2": 0.0, "uh": 6.3, "ih": 0.3}

        result = _refine_curve_inline(
            pts, ua_vals, s, settle_ua, settle_ug2, read_point,
            None, None, 0.0, 0.0, ig2_limit=0.0)
        assert result, "refine should produce points for this curve"
        assert any(o == "ug2" for o, _ in ops), "track refine should set Ug2"
        # Replay: the tube must never see Ua below Ug2 (offset 0 → Ug2 == Ua).
        cur_ua = float(pts[-1]["ua"])
        cur_ug2 = float(pts[-1]["ua"])
        for op, val in ops:
            if op == "ua":
                cur_ua = val
            else:
                cur_ug2 = val
            assert cur_ug2 <= cur_ua + 1e-6, (
                f"Ig2 spike: Ug2={cur_ug2} > Ua={cur_ua} after {op}={val}\n{ops}")
