"""Five ordinates, Chebyshev and the DFT reading one stage.

The current of the stage is a curve of a known bend, so its harmonics and
its output are known by arithmetic: every method is held to them, and
through them to the other two."""


import pytest

from lm19.amplifier import (
    compute_distortion,
    compute_distortion_chebyshev,
    compute_distortion_dft,
    ResistiveLoadLine,
)
from lm19.amplifier.constants import (
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from tests.test_distortion_dft import SimpleModel

# A stage from 250 V through 5 kOhm: 20 mA at rest at -6 V and 2 mA more
# per volt of the grid. The scan runs from -10 to -1 V, a curve every half
# a volt: the ordinates of the swings below stand on its curves.
UB_V, RA_KOHM = 250.0, 5.0
BIAS_V, REST_MA, SLOPE_MA_V = -6.0, 20.0, 2.0
GRID_LEVELS_V = [-10.0 + 0.5 * i for i in range(19)]


def _harmonics_of(a1, a2, a3, swing):
    """HD2 and HD3, %, of Ia = a0 + a1*x + a2*x^2 + a3*x^3 driven by a sine of
    ``swing``: the powers of a sine, written by its multiples."""
    fundamental = a1 * swing + 0.75 * a3 * swing ** 3
    return (100.0 * a2 * swing ** 2 / 2.0 / fundamental,
            100.0 * a3 * swing ** 3 / 4.0 / fundamental)


def _crossings(ia):
    """Where the load line meets the curves of the scan."""
    return [{"ug1": ug1, "ua": UB_V - RA_KOHM * ia(ug1), "ia": ia(ug1)}
            for ug1 in GRID_LEVELS_V]


_READ_BY = {
    HD_METHOD_5POINT: lambda ia, swing: compute_distortion(
        _crossings(ia), ug1_bias=BIAS_V, half_swing=swing),
    HD_METHOD_CHEBYSHEV: lambda ia, swing: compute_distortion_chebyshev(
        _crossings(ia), ug1_bias=BIAS_V, half_swing=swing),
    HD_METHOD_DFT: lambda ia, swing: compute_distortion_dft(
        SimpleModel(ia), ResistiveLoadLine(UB_V, RA_KOHM),
        ug1_bias=BIAS_V, half_swing=swing),
}


class TestThreeWay:

    @pytest.mark.parametrize("swing", [1.0, 2.0, 3.0, 4.0])
    @pytest.mark.parametrize("a2, a3", [
        (0.0, 0.0), (0.2, 0.0), (0.0, 0.05), (0.2, 0.05)],
        ids=["straight", "of the second power", "of the third", "of both"])
    @pytest.mark.parametrize("method", sorted(_READ_BY))
    def test_the_harmonics_of_a_known_curve(self, method, a2, a3, swing):
        """The harmonics of its bend, in percent of the fundamental, and no
        others; the output is that of the peaks of its current in the load."""
        def ia(ug1):
            x = ug1 - BIAS_V
            return REST_MA + SLOPE_MA_V * x + a2 * x ** 2 + a3 * x ** 3

        r = _READ_BY[method](ia, swing)
        hd2, hd3 = _harmonics_of(SLOPE_MA_V, a2, a3, swing)
        assert r["hd2"] == pytest.approx(hd2, abs=1e-3)
        assert r["hd3"] == pytest.approx(hd3, abs=1e-3)
        assert r["thd"] == pytest.approx((hd2 ** 2 + hd3 ** 2) ** 0.5, abs=1e-3)
        assert [n for n in range(4, 10) if r.get(f"hd{n}", 0.0) > 1e-3] == []
        peak_to_peak = 2.0 * (SLOPE_MA_V * swing + a3 * swing ** 3)
        assert r["pout_mw"] == pytest.approx(
            peak_to_peak ** 2 * RA_KOHM / 8.0, rel=1e-6)
