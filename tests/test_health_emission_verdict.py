"""Pins for the standalone emission verdict and the reference-based
emission score.

Two distinct things are pinned here because they can fail independently:

* ``emission_score`` — the *relative* metric that feeds the weighted
  index. It must normalize against the active reference's own
  ``emission_ratio`` and fall back to the config nominal only when the
  reference carries none.
* ``emission_verdict`` — the *absolute* cathode-reserve scale. It must
  never be divided by a reference, otherwise a reference taken from a
  worn tube would declare the next worn tube healthy. It holds the verdict
  of the tube down by itself.

Both are told by a scale made for one share of the heater: a ratio told at
another one is a figure, and neither.
"""

import dataclasses
import json
from pathlib import Path

import pytest

from app.health_columns import health_verdict_text
from app.health_history import COL_INDEX, cell_notes
from tests._health_panel import result_panel
from i18n_setup import available_locales, t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.constants import (
    TOPOLOGY_TRIODE, VERDICT_GOOD, VERDICT_NA, VERDICT_REPLACE, VERDICT_STRONG, VERDICT_WEAK)
from lm19.health import (
    EMISSION_VERDICT_EXHAUSTED,
    EMISSION_VERDICT_NA,
    EMISSION_VERDICT_NORMAL,
    EMISSION_VERDICT_WEAKENED,
    _compute_scores,
    _extract_refs,
    run_health_test,
)
from lm19.health_config import EMISSION_SCALE_HEATER
from lm19.health_index import EMISSION_VERDICTS, Measured, _emission_verdict, _verdict
from lm19.health_records import cathode_verdict_of, emission_told_elsewhere, index_as_counted_now, verdict_of
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET, build_reference_from_measurement
from tests._health_rig import FakeClient, health_config, health_lamp

pytestmark = pytest.mark.usefixtures("qapp", "no_waiting")


LOCALES_DIR = Path(__file__).parent.parent / "locales"

# Deliberately NOT the shipped 0.90/0.70/0.50 triple: a pin fed the
# shipped values cannot tell "reads config" from "hardcodes the shipped
# number".
CFG_NOMINAL = 0.86
CFG_GOOD_MIN = 0.66
CFG_WEAK_MIN = 0.44


def _cfg(**over):
    return dataclasses.replace(AppConfig(), **{
        "health_emission_ratio_nominal": CFG_NOMINAL,
        "health_emission_ratio_good_min": CFG_GOOD_MIN,
        "health_emission_ratio_weak_min": CFG_WEAK_MIN, **over})


def _scores(refs, *, ia80, ia100, emission_enabled=True, cfg=None, heater=EMISSION_SCALE_HEATER):
    found = Measured(ia_op=48.0, s=11.0, r=40.0, k=19.0,
                     point_op={"ia": 48.0, "ig2": 5.5, "uh": 6.3, "ih": 0.0}, ia80=ia80, ia100=ia100,
                     emission_heater=heater)
    return _compute_scores(found, refs, health_lamp(), cfg or _cfg(), emission_enabled=emission_enabled)


def _base_refs(**over):
    return _extract_refs({"reference": {"ia": 48.0, "s": 11.0, "r": 40.0, "k": 19.0,
                                        "screen_ratio": 5.5 / 48.0, **over}}, health_lamp())


def _translating_locale(code, key):
    """A locale that actually renders *code* differently.

    Hardcoding a locale would be wrong (a locale may be added or fall
    back to en); running only under the session locale makes the pin
    degenerate whenever that locale renders the code verbatim.
    """
    from i18n_setup import translator_for
    for loc in available_locales():
        if translator_for(loc)(key) != code:
            return loc
    return None


class TestEmissionVerdictScale:
    """Absolute scale, both ends of both boundaries."""

    @pytest.mark.parametrize("ratio, verdict", [
        (CFG_GOOD_MIN + 0.05, EMISSION_VERDICT_NORMAL),
        (CFG_GOOD_MIN, EMISSION_VERDICT_NORMAL),
        (CFG_GOOD_MIN - 0.01, EMISSION_VERDICT_WEAKENED),
        (CFG_WEAK_MIN, EMISSION_VERDICT_WEAKENED),
        (CFG_WEAK_MIN - 0.01, EMISSION_VERDICT_EXHAUSTED),
        (None, EMISSION_VERDICT_NA),
    ], ids=["over the good", "at the good", "under it", "at the weak",
            "under that", "not measured"])
    def test_a_ratio_at_an_edge_takes_the_better_verdict(self, ratio, verdict):
        assert _emission_verdict(ratio, _cfg()) == verdict

    def test_thresholds_come_from_cfg_not_constants(self):
        # A ratio that is "weakened" under the shipped 0.70/0.50 config
        # must be "normal" under a config whose good_min is lower.
        loose = _cfg(health_emission_ratio_good_min=0.30,
                     health_emission_ratio_weak_min=0.20)
        assert _emission_verdict(0.55, _cfg()) == EMISSION_VERDICT_WEAKENED
        assert _emission_verdict(0.55, loose) == EMISSION_VERDICT_NORMAL

    def test_every_code_is_registered(self):
        produced = {
            _emission_verdict(None, _cfg()),
            _emission_verdict(0.95, _cfg()),
            _emission_verdict(CFG_GOOD_MIN - 0.01, _cfg()),
            _emission_verdict(0.0, _cfg()),
        }
        assert produced == set(EMISSION_VERDICTS)


class TestEmissionScoreReference:
    """emission_score must honour the reference's own ratio."""

    def test_uses_reference_ratio_when_present(self):
        # ref 0.70 and cfg nominal 0.86 give clearly different scores —
        # ignoring refs (the pre-fix behaviour) fails this.
        scores = _scores(_base_refs(emission_ratio=0.70), ia80=7.0, ia100=10.0)
        assert scores.emission_ratio == pytest.approx(0.70)
        assert scores.emission_score == pytest.approx(100.0)
        assert scores.emission_ratio_ref == pytest.approx(0.70)

    def test_falls_back_to_cfg_nominal_without_reference(self):
        scores = _scores(_base_refs(), ia80=7.0, ia100=10.0)
        assert scores.emission_ratio_ref == pytest.approx(CFG_NOMINAL)
        assert scores.emission_score == pytest.approx(100.0 * 0.70 / CFG_NOMINAL)

    def test_real_extract_refs_path_datasheet_reference(self):
        # The datasheet reference carries no emission_ratio, so the whole
        # _extract_refs -> _compute_scores chain must land on the nominal.
        refs = _extract_refs({"reference": {"ia": 48.0, "s": 11.0}}, health_lamp())
        scores = _scores(refs, ia80=8.0, ia100=10.0)
        assert scores.emission_ratio_ref == pytest.approx(CFG_NOMINAL)

    def test_real_extract_refs_path_personal_baseline(self):
        refs = _extract_refs(
            {"reference": {"ia": 48.0, "s": 11.0, "emission_ratio": 0.80}}, health_lamp())
        scores = _scores(refs, ia80=8.0, ia100=10.0)
        assert scores.emission_ratio_ref == pytest.approx(0.80)
        assert scores.emission_score == pytest.approx(100.0)

    @pytest.mark.parametrize("bad", [0.0, -0.5, None, "0.8"])
    def test_unusable_reference_ratio_falls_back(self, bad):
        # Zero would divide by ~EPS and produce a nonsense score; a
        # string would raise. Both must degrade to the config nominal.
        scores = _scores(_base_refs(emission_ratio=bad), ia80=8.0, ia100=10.0)
        assert scores.emission_ratio_ref == pytest.approx(CFG_NOMINAL)
        assert scores.emission_score == pytest.approx(100.0 * 0.80 / CFG_NOMINAL)

    def test_verdict_is_not_scaled_by_reference(self):
        # A worn reference (0.55) must not turn a worn tube into "normal".
        scores = _scores(_base_refs(emission_ratio=0.55), ia80=5.5, ia100=10.0)
        assert scores.emission_score == pytest.approx(100.0)
        assert scores.emission_verdict == EMISSION_VERDICT_WEAKENED

    def test_disabled_emission_yields_na_verdict(self):
        scores = _scores(_base_refs(), ia80=9.0, ia100=10.0, emission_enabled=False)
        assert scores.emission_verdict == EMISSION_VERDICT_NA

    def test_disabled_emission_excluded_from_index(self):
        on = _scores(_base_refs(), ia80=3.0, ia100=10.0, emission_enabled=True)
        off = _scores(_base_refs(), ia80=3.0, ia100=10.0, emission_enabled=False)
        assert on.index < off.index

    def test_missing_ia100_yields_na(self):
        scores = _scores(_base_refs(), ia80=None, ia100=None)
        assert scores.emission_ratio is None
        assert scores.emission_score is None
        assert scores.emission_verdict == EMISSION_VERDICT_NA


class TestAWornCathodeHoldsTheVerdict:
    """The emission is a seventh of the index: an ECC82 at a ratio of 0.54 had
    91.5, and was "Strong"."""

    INDEX = {VERDICT_STRONG: 95.0, VERDICT_GOOD: 80.0, VERDICT_WEAK: 60.0, VERDICT_REPLACE: 10.0}

    @pytest.mark.parametrize("cathode, words", [
        (EMISSION_VERDICT_NORMAL, (VERDICT_STRONG, VERDICT_GOOD, VERDICT_WEAK, VERDICT_REPLACE)),
        (EMISSION_VERDICT_NA, (VERDICT_STRONG, VERDICT_GOOD, VERDICT_WEAK, VERDICT_REPLACE)),
        (EMISSION_VERDICT_WEAKENED, (VERDICT_GOOD, VERDICT_GOOD, VERDICT_WEAK, VERDICT_REPLACE)),
        (EMISSION_VERDICT_EXHAUSTED, (VERDICT_WEAK, VERDICT_WEAK, VERDICT_WEAK, VERDICT_REPLACE))])
    def test_and_never_lifts_it(self, cathode, words):
        assert tuple(_verdict(index, _cfg(), cathode) for index in self.INDEX.values()) == words
        assert _verdict(None, _cfg(), cathode) == VERDICT_NA

    @pytest.mark.parametrize("ratio, word", [
        (0.90, VERDICT_STRONG), (0.60, VERDICT_GOOD), (0.40, VERDICT_WEAK)])
    def test_of_a_test_and_leaves_its_index(self, ratio, word):
        scores = _scores(_base_refs(), ia80=10.0 * ratio, ia100=10.0)
        assert scores.verdict == word
        assert scores.index >= _cfg().health_verdict_strong_min

    @pytest.mark.parametrize("ratio, word", [(0.90, VERDICT_STRONG), (0.60, VERDICT_GOOD), (0.20, VERDICT_WEAK)])
    def test_of_a_record_without_a_word_for_its_cathode(self, ratio, word):
        """The first tests kept the ratio alone."""
        record = {"health": {"index": 95.0, "verdict": VERDICT_STRONG, "metrics": {"emission_ratio": ratio}}}
        assert verdict_of(record, _cfg()) == word
        assert record["health"]["verdict"] == VERDICT_STRONG        # (the file stays as it is)

    def test_a_record_without_an_index_has_none(self):
        assert verdict_of({"health": {"index": None, "metrics": {"emission_ratio": 0.9}}}, _cfg()) is None


class TestARatioToldAtAnotherHeater:
    """At half its heater a new EL84 gives half its current: "cathode exhausted",
    and an index of 80 for 89."""

    @pytest.mark.parametrize("heater, rated", [
        (0.80, True), (0.77, True), (0.83, True), (0.76, False), (0.84, False), (0.50, False), (1.0, False)])
    def test_is_a_figure_and_no_word_of_the_cathode(self, heater, rated):
        scores = _scores(_base_refs(), ia80=5.0, ia100=10.0, heater=heater)
        without = _scores(_base_refs(), ia80=None, ia100=None, emission_enabled=False)
        assert scores.emission_ratio == pytest.approx(0.5)
        assert (scores.emission_verdict == EMISSION_VERDICT_NA) is not rated
        assert (scores.emission_score is None) is not rated
        assert (scores.index == pytest.approx(without.index)) is not rated
        assert (scores.verdict == VERDICT_STRONG) is not rated

    def test_nor_is_its_weight_lost_where_the_weights_are_not_shared_out(self):
        whole = _cfg(health_renormalize_weights_if_metric_missing=False)
        scores = _scores(_base_refs(), ia80=5.0, ia100=10.0, heater=0.5, cfg=whole)
        assert scores.index == pytest.approx(_scores(_base_refs(), ia80=None, ia100=None, emission_enabled=False, cfg=whole).index)

    @staticmethod
    def _record(heater, ratio=0.5, score=55.0, index=88.0):
        """A test of before, that counted the ratio whatever its heater."""
        return {"timestamp": "2026-08-01T10:00:00", "tube_type": "EL84", "lamp_id": "L1",
                "measurement_plan": {"emission": {"uh_ratio": heater}},
                "health": {"index": index, "verdict": VERDICT_GOOD, "metrics": {
                    "ia_pct": 100.0, "s_pct": 100.0, "screen_score": 100.0, "emission_ratio": ratio,
                    "emission_score": score, "emission_verdict": EMISSION_VERDICT_EXHAUSTED}}}

    def test_of_a_record_is_read_so_too(self):
        cfg = AppConfig()
        weights = cfg.health_weight_ia + cfg.health_weight_s + cfg.health_weight_screen
        counted = (100.0 * weights + 55.0 * cfg.health_weight_emission) / (weights + cfg.health_weight_emission)
        of_another, of_its_own = (self._record(heater, index=counted) for heater in (0.5, EMISSION_SCALE_HEATER))
        assert emission_told_elsewhere(of_another) == 0.5 and emission_told_elsewhere(of_its_own) is None
        assert cathode_verdict_of(of_another, cfg) == EMISSION_VERDICT_NA
        assert cathode_verdict_of(of_its_own, cfg) == EMISSION_VERDICT_WEAKENED
        now = index_as_counted_now(of_another, cfg)
        assert now.index == pytest.approx(100.0) and now.emission_heater == 0.5
        assert index_as_counted_now(of_its_own, cfg) is None

    def test_the_index_of_now_is_told_with_the_word_of_the_cathode(self):
        """A test led by the servo, counted now by the current of its plan: its
        cathode is as worn by either count."""
        cfg = AppConfig()
        weights = cfg.health_weight_ia + cfg.health_weight_s + cfg.health_weight_screen
        counted = (100.0 * weights + 80.0 * cfg.health_weight_emission) / (weights + cfg.health_weight_emission)
        record = self._record(EMISSION_SCALE_HEATER, ratio=0.6, score=80.0, index=counted)
        record["health"]["metrics"].update(ia_plan_pct=90.0)
        now = index_as_counted_now(record, cfg)
        assert now.by_the_servo and cfg.health_verdict_strong_min < now.index < counted
        _mark, said = cell_notes(record, None, cfg)[COL_INDEX]
        assert t("health.Index_by_the_servo", index=f"{now.index:.0f}", verdict=health_verdict_text(VERDICT_GOOD)) in said

    @pytest.mark.parametrize("heater, ratio", [(0.5, None), (0.81, 0.5), (None, 0.5)])
    def test_a_reference_made_of_it_has_no_ratio(self, heater, ratio):
        """A share of it says nothing of a tube tested on another heater."""
        assert build_reference_from_measurement(self._record(heater))["emission_ratio"] == ratio

    @pytest.mark.parametrize("heater", [0.5, 0.8])
    def test_goes_by_the_plan_of_the_test(self, heater, monkeypatch):
        """The share is asked for in the plan, and the scoring hears of it."""
        from lm19 import health

        heard = []
        scoring = health._compute_scores
        monkeypatch.setattr(health, "_compute_scores",
                            lambda found, *rest, **more: heard.append(found.emission_heater) or scoring(found, *rest, **more))
        run_health_test(
            client=FakeClient(), lamp=health_lamp(TOPOLOGY_TRIODE), cfg=health_config(), calibration=CalibrationData(),
            lamp_id="L-em", name="a share", reference_mode=REFERENCE_SOURCE_DATASHEET, emission_enabled=False, warmup_s=60,
            measurement_plan={"emission": {"uh_ratio": heater}})
        assert heard == [heater]


class TestExtractRefsEmissionRatio:
    def test_passthrough_from_reference_block(self):
        refs = _extract_refs({"reference": {"ia": 40.0, "emission_ratio": 0.77}}, health_lamp())
        assert refs.emission_ratio == pytest.approx(0.77)

    def test_passthrough_from_flat_dict(self):
        refs = _extract_refs({"ia": 40.0, "emission_ratio": 0.77}, health_lamp())
        assert refs.emission_ratio == pytest.approx(0.77)

    def test_absent_is_none(self):
        assert _extract_refs({"reference": {"ia": 40.0}}, health_lamp()).emission_ratio is None

    def test_non_numeric_is_none(self):
        refs = _extract_refs({"reference": {"emission_ratio": "high"}}, health_lamp())
        assert refs.emission_ratio is None


class TestResultContract:
    """The persisted ``metrics`` block is the contract seen by history,
    CSV export and the reference builder — a scores-level pin does not
    prove the orchestrator copies the keys across."""

    def test_scores_expose_both_keys(self):
        scores = _scores(_base_refs(emission_ratio=0.70), ia80=7.0, ia100=10.0)
        assert {"emission_ratio_ref", "emission_verdict"} <= set(vars(scores))

    def test_measurement_metrics_carry_both_keys(self):
        m = run_health_test(
            client=FakeClient(), lamp=health_lamp(TOPOLOGY_TRIODE), cfg=health_config(),
            calibration=CalibrationData(), lamp_id="L-em", name="contract",
            reference_mode=REFERENCE_SOURCE_DATASHEET, emission_enabled=False, warmup_s=60,
        )
        metrics = m["health"]["metrics"]
        assert "emission_ratio_ref" in metrics
        assert metrics["emission_verdict"] == EMISSION_VERDICT_NA


class TestEmissionVerdictI18n:
    """Registry <-> locales bijection, read from the files directly.

    ``translator_for`` silently falls back to en, which would hide a key
    missing from another locale.
    """

    @pytest.fixture(params=[f"{loc}.json" for loc in available_locales()])
    def locale_data(self, request):
        with open(LOCALES_DIR / request.param, encoding="utf-8") as f:
            return json.load(f), request.param

    def test_every_code_has_a_key(self):
        from app.health_columns import EMISSION_VERDICT_KEYS
        assert set(EMISSION_VERDICT_KEYS) == set(EMISSION_VERDICTS)

    def test_result_line_key_present_in_every_locale(self, locale_data):
        data, name = locale_data
        line = data.get("health", {}).get("Result_em_line")
        assert line, f"Missing health.Result_em_line in {name}"
        assert "%{emission}" in line and "%{verdict}" in line, name
        # format_label("emission") already carries the "Em:" prefix — a
        # prefix in the template doubles it on screen (user-reported).
        assert "Em" not in line, f"Duplicated Em prefix in {name}"

    def test_codes_render_distinctly(self):
        from app.health_columns import emission_verdict_text
        rendered = {emission_verdict_text(c) for c in EMISSION_VERDICTS}
        assert len(rendered) == len(EMISSION_VERDICTS)

    def test_unknown_code_degrades_to_na(self):
        from app.health_columns import EMISSION_VERDICT_KEYS, emission_verdict_text
        assert emission_verdict_text("bogus") == t(EMISSION_VERDICT_KEYS[EMISSION_VERDICT_NA])

    def test_a_record_older_than_the_verdict_has_none(self, caplog):
        """Every look at one wrote into the log of an unknown code."""
        from app.health_columns import EMISSION_VERDICT_KEYS, emission_verdict_text
        assert emission_verdict_text(None) == t(EMISSION_VERDICT_KEYS[EMISSION_VERDICT_NA])
        assert not caplog.records
        emission_verdict_text("bogus")
        assert caplog.records


class TestResultPanelCallSite:
    """Call-site spy: the panel must render the *translated* verdict.

    A unit pin on ``emission_verdict_text`` does not prove the panel
    calls it — the pre-fix panel printed the ratio alone.
    """

    def _stub(self):
        return result_panel()

    def _measurement(self, verdict=EMISSION_VERDICT_WEAKENED, ratio=0.62):
        return {
            "health": {
                "index": 78.0, "verdict": VERDICT_GOOD,
                "metrics": {"ia_pct": 73.0, "s_pct": 90.0, "r_pct": 95.0,
                            "k_pct": 92.0, "emission_ratio": ratio,
                            "emission_verdict": verdict},
                "raw": {"ia_op": 35.0},
            },
            "srk": {"s": 9.9, "r": 41.0, "k": 19.0, "sg2": None,
                    "mu_g1g2": None, "uncertainty": {}},
        }

    def test_panel_shows_translated_verdict(self):
        from app.health_columns import EMISSION_VERDICT_KEYS
        stub = self._stub()
        stub.show_test(self._measurement())
        text = stub.emission.text()
        assert t(EMISSION_VERDICT_KEYS[EMISSION_VERDICT_WEAKENED]) in text
        assert "0.62" in text
        # Substring pins missed a doubled prefix once (user-reported
        # "Em: Em: 0.620"): pin the exact shape of the whole line.
        name = t("health.col_Emission")
        assert text.count(name) == 1
        assert text.startswith(f"{name}: 0.620")

    def test_panel_distinguishes_verdicts(self):
        # (by the ratio and the scale in force, whatever word the record has)
        from app.health_columns import emission_verdict_text
        for ratio, word in ((0.90, EMISSION_VERDICT_NORMAL), (0.62, EMISSION_VERDICT_WEAKENED),
                            (0.30, EMISSION_VERDICT_EXHAUSTED)):
            stub = self._stub()
            stub.show_test(self._measurement(EMISSION_VERDICT_NA, ratio))
            assert emission_verdict_text(word) in stub.emission.text()

    def test_and_the_verdict_with_it(self):
        from app.health_columns import health_verdict_text
        stub = self._stub()
        record = self._measurement(ratio=0.30)
        record["health"].update(index=101.0, verdict=VERDICT_STRONG)
        stub.show_test(record)
        assert stub.verdict.text() == t("health.Result_verdict_line", verdict=health_verdict_text(VERDICT_WEAK))

    def test_panel_falls_back_when_ratio_missing(self):
        stub = self._stub()
        m = self._measurement()
        m["health"]["metrics"]["emission_ratio"] = None
        stub.show_test(m)
        assert stub.emission.text() == t("health.Emission_none")


class TestCompositeVerdictLocalization:
    """The composite verdict is a persisted contract code; only its
    rendering is localized. Before this, the panel printed the raw code
    while the emission line next to it was translated."""

    def test_verdict_codes_come_from_the_registry(self):
        from lm19.health import HEALTH_VERDICTS, _verdict
        produced = {
            _verdict(None, _cfg()),
            _verdict(95.0, _cfg()),
            _verdict(80.0, _cfg()),
            _verdict(60.0, _cfg()),
            _verdict(10.0, _cfg()),
        }
        assert produced == set(HEALTH_VERDICTS)

    def test_key_map_is_a_bijection(self):
        from app.health_columns import HEALTH_VERDICT_KEYS
        from lm19.health import HEALTH_VERDICTS
        assert set(HEALTH_VERDICT_KEYS) == set(HEALTH_VERDICTS)

    def test_codes_render_distinctly(self):
        from app.health_columns import health_verdict_text
        from lm19.health import HEALTH_VERDICTS
        rendered = {health_verdict_text(c) for c in HEALTH_VERDICTS}
        assert len(rendered) == len(HEALTH_VERDICTS)

    def test_unknown_code_degrades_to_na(self):
        from app.health_columns import HEALTH_VERDICT_KEYS, health_verdict_text
        from lm19.health import HEALTH_VERDICT_NA
        assert health_verdict_text("Superb") == t(HEALTH_VERDICT_KEYS[HEALTH_VERDICT_NA])

    def test_panel_verdict_is_localized_not_raw(self):
        # Under a locale that renders the code differently, so that "print
        # the raw code" fails.
        from i18n_setup import locale_override
        from app.health_columns import HEALTH_VERDICT_KEYS
        from lm19.health import HEALTH_VERDICT_GOOD

        loc = _translating_locale(HEALTH_VERDICT_GOOD,
                                       HEALTH_VERDICT_KEYS[HEALTH_VERDICT_GOOD])
        if loc is None:
            pytest.fail("no locale translates the verdict away from its code")

        stub = result_panel()
        with locale_override(loc):
            stub.show_test({
                "health": {"index": 78.0, "verdict": HEALTH_VERDICT_GOOD,
                           "metrics": {"emission_ratio": None},
                           "raw": {"ia_op": 35.0}},
                "srk": {"s": 9.9, "r": 41.0, "k": 19.0, "sg2": None,
                        "mu_g1g2": None, "uncertainty": {}},
            })
            expected = t(HEALTH_VERDICT_KEYS[HEALTH_VERDICT_GOOD])
        text = stub.verdict.text()
        assert expected in text
        assert HEALTH_VERDICT_GOOD not in text

    def test_history_filter_uses_the_same_codes(self):
        # The filter recomputes the verdict from the index; a drift
        # between its literals and the registry silently hides rows.
        from app.health_history import entry_matches_filter
        from lm19.health import (HEALTH_VERDICT_GOOD, HEALTH_VERDICT_STRONG,
                                 HEALTH_VERDICT_WEAK)
        cfg = AppConfig(health_verdict_strong_min=85, health_verdict_good_min=65, health_verdict_weak_min=40)
        entry = {"health": {"index": 70.0}}
        assert entry_matches_filter(entry, verdict_filter=HEALTH_VERDICT_GOOD,
                                    cfg=cfg) is True
        assert entry_matches_filter(entry, verdict_filter=HEALTH_VERDICT_STRONG,
                                    cfg=cfg) is False
        assert entry_matches_filter({"health": {"index": 50.0}},
                                    verdict_filter=HEALTH_VERDICT_WEAK,
                                    cfg=cfg) is True


class TestBiasServoPlanDefault:
    """A plan silent about the servo must fall back to the config, the
    same way the emission mode does."""

    def test_config_default_applies_when_plan_omits_the_key(self):
        from lm19.health import _parse_health_targets
        lamp = health_lamp()
        plan = {"op": {"ua": 250.0, "ug1": -7.0}}
        on = _parse_health_targets(plan, lamp,
                                   health_config(health_bias_servo_enabled_default=True))
        off = _parse_health_targets(plan, lamp,
                                    health_config(health_bias_servo_enabled_default=False))
        assert on.bias_servo_enabled is True
        assert off.bias_servo_enabled is False

    def test_explicit_plan_value_wins_over_config(self):
        from lm19.health import _parse_health_targets
        targets = _parse_health_targets(
            {"bias_servo": {"enabled": False}}, health_lamp(),
            health_config(health_bias_servo_enabled_default=True))
        assert targets.bias_servo_enabled is False

    def test_no_cfg_defaults_to_off(self):
        from lm19.health import _parse_health_targets
        assert _parse_health_targets({}, health_lamp()).bias_servo_enabled is False


class TestVerdictFilterCombo:
    """The filter combo is the only place the codes meet the user as a
    choice: labels must be translated, data must stay raw codes, and the
    list must cover the whole registry."""

    def _combo(self):
        from PySide6.QtWidgets import QComboBox
        from app.health_history_table import populate_verdict_filter_combo
        combo = QComboBox()
        populate_verdict_filter_combo(combo)
        return combo

    def test_covers_every_verdict_plus_all(self):
        from app.health_history import FILTER_ALL
        from lm19.health import HEALTH_VERDICT_ORDER
        combo = self._combo()
        data = [combo.itemData(i) for i in range(combo.count())]
        assert data[0] == FILTER_ALL
        assert set(data[1:]) == set(HEALTH_VERDICT_ORDER)

    def test_data_is_the_raw_code(self):
        from lm19.health import HEALTH_VERDICT_STRONG
        combo = self._combo()
        idx = combo.findData(HEALTH_VERDICT_STRONG)
        assert idx >= 0, "filter cannot select Strong by its code"

    def test_labels_are_localized(self):
        from i18n_setup import locale_override, translator_for
        from app.health_columns import HEALTH_VERDICT_KEYS
        from lm19.health import HEALTH_VERDICT_STRONG
        key = HEALTH_VERDICT_KEYS[HEALTH_VERDICT_STRONG]
        loc = next((l for l in available_locales()
                    if translator_for(l)(key) != HEALTH_VERDICT_STRONG), None)
        if loc is None:
            pytest.fail("no locale translates the verdict away from its code")
        with locale_override(loc):
            combo = self._combo()
            expected = translator_for(loc)(key)
        idx = combo.findData(HEALTH_VERDICT_STRONG)
        assert combo.itemText(idx) == expected

    def test_order_is_best_first(self):
        from lm19.health import HEALTH_VERDICT_ORDER
        combo = self._combo()
        data = [combo.itemData(i) for i in range(1, combo.count())]
        assert data == list(reversed(HEALTH_VERDICT_ORDER))
