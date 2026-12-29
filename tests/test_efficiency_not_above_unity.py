"""The results panel of the analysis shows no efficiency above 100 %.

No stage delivers more than it draws. Where the output power comes out
above the DC input, the analysis has left what the data cover (an
operating point at cut-off on a screen level too low gave "η = 142 %"
next to a "class A" label): the figure is not shown, and the line says
why — next to the DC input, which stays.
"""

from __future__ import annotations

from typing import Dict, Optional

import pytest

from app.amplifier_report import (
    dissipation_text,
    ETA_PHYSICAL_LIMIT_PCT,
    efficiency_line,
    format_source_results,
)
from i18n_setup import t
from lm19.amp_engine import SourceResult

REASON_KEY = "amp.eta_not_physical_line"
SHOWN_KEY = "amp.eta_pdc_line"
PA_MAX_W = 12.0
# the stage of the finding: 96 mW out of 67 mW of DC input
POUT_MW = 96.0
PDC_MW = 67.0
# a screen input that brings the same stage under 100 %
PG2_MW = 40.0


def _reason(pdc_mw: float) -> str:
    return t(REASON_KEY, pdc=f"{pdc_mw:.0f}")


def _shown(pdc_mw: float, eta_pct: float) -> str:
    return t(SHOWN_KEY, pdc=f"{pdc_mw:.0f}", eta=f"{eta_pct:.1f}")


def _dist(pout_mw: float = POUT_MW, **more: float) -> Dict:
    dist = {"ua_0": 250.0, "ia_0": 0.27, "ug1_0": -7.3, "thd": 61.0,
            "pout_mw": pout_mw}
    dist.update(more)
    return dist


def _by_the_cycle(pg2_mw: Optional[float] = None) -> SourceResult:
    """A result whose DC input was read over the signal cycle."""
    return SourceResult(dist=_dist(), pg2_mw=pg2_mw,
                        pa_avg={"pdc_avg_mw": PDC_MW, "pa_avg_mw": 5.0})


def _by_the_rest_point(pg2_mw: Optional[float] = None) -> SourceResult:
    """A result whose DC input is that of the quiescent point."""
    return SourceResult(
        dist=_dist(pdc_mw=PDC_MW, eta_pct=POUT_MW / PDC_MW * 100.0),
        pg2_mw=pg2_mw)


def _panel(result: SourceResult) -> str:
    return format_source_results(result, PA_MAX_W)


class TestTheLine:

    def test_an_efficiency_a_stage_can_have_is_shown(self) -> None:
        assert efficiency_line(1840.0, 43.21) == _shown(1840.0, 43.21)
        assert "43.2" in efficiency_line(1840.0, 43.21)

    def test_one_above_the_limit_is_not(self) -> None:
        line = efficiency_line(PDC_MW, 142.0)
        assert line == _reason(PDC_MW)
        assert "142" not in line
        assert f"{PDC_MW:.0f}" in line

    def test_the_limit_itself_is_still_a_figure(self) -> None:
        at_limit = efficiency_line(500.0, ETA_PHYSICAL_LIMIT_PCT)
        assert at_limit == _shown(500.0, ETA_PHYSICAL_LIMIT_PCT)
        just_over = efficiency_line(500.0, ETA_PHYSICAL_LIMIT_PCT + 0.01)
        assert just_over == _reason(500.0)

    def test_the_limit_is_the_power_drawn(self) -> None:
        assert ETA_PHYSICAL_LIMIT_PCT == 100.0

    def test_the_two_lines_read_differently(self) -> None:
        assert _reason(PDC_MW) != _shown(PDC_MW, 142.0)
        assert "⚠" in _reason(PDC_MW)


class TestThePanel:
    """Both ways the panel comes by the DC input go through the line."""

    def test_the_input_over_the_cycle(self) -> None:
        html = _panel(_by_the_cycle())
        assert _reason(PDC_MW) in html
        assert "η=" not in html

    def test_the_input_of_the_rest_point(self) -> None:
        html = _panel(_by_the_rest_point())
        assert _reason(PDC_MW) in html
        assert "η=" not in html

    @pytest.mark.parametrize("result_of", [_by_the_cycle, _by_the_rest_point])
    def test_the_screen_input_counts_before_the_verdict(
        self, result_of,
    ) -> None:
        """The efficiency judged is the one shown — with the screen
        input in the DC input."""
        html = _panel(result_of(pg2_mw=PG2_MW))
        total = PDC_MW + PG2_MW
        assert _shown(total, POUT_MW / total * 100.0) in html
        assert _reason(total) not in html and _reason(PDC_MW) not in html

    def test_a_stage_within_the_limit_keeps_its_figure(self) -> None:
        result = SourceResult(
            dist=_dist(pout_mw=900.0, pdc_mw=3000.0, eta_pct=30.0))
        html = _panel(result)
        assert _shown(3000.0, 30.0) in html
        assert t(REASON_KEY, pdc="3000") not in html

    def test_a_result_without_a_dc_input_has_no_such_line(self) -> None:
        html = _panel(SourceResult(dist=_dist()))
        assert "Pdc" not in html


def test_the_panel_gives_the_dissipation_under_signal_beside_that_at_rest() -> None:
    """At rest 250 V and 8 mA; over the cycle 1.25 W."""
    html = _panel(SourceResult(dist=_dist(pout_mw=750.0, ia_0=8.0),
                               pa_avg={"pdc_avg_mw": 2000.0, "pa_avg_mw": 1250.0}))
    assert f"{dissipation_text(2.0)} {t('amp.pa_avg_note', pa=dissipation_text(1.25))}" \
        in html
