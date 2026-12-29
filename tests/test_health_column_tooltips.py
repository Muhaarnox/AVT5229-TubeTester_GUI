"""Health tab column headers: every column says what it means.

What is pinned, and why each pin discriminates:

* the built tab carries a usable tooltip on EVERY header — the column set
  is read from the widgets, not listed here;
* the composed explanations (index, verdict scale, emission ratio) are
  built from the configuration the tab was given — the test config differs
  from every default, so a text built from defaults or typed into a
  translation fails;
* the index explanation and the index computation read the same
  ``index_weights`` — a spy proves the computation calls it;
* the header spec describes the data ``extract_row_values`` fills — every
  field carries a distinct value, so two swapped columns fail;
* every locale renders every explanation without a raw key or an unfilled
  placeholder, and no table repeats a header label in any locale.
"""
from __future__ import annotations

import dataclasses

import pytest

from i18n_setup import available_locales, locale_override, t, translator_for
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.health import INDEX_COMPONENTS
from lm19.health_events import STEP_OP, STEP_OP_END
from lm19.health_hold import drift_of
from tests._health_rig import make_health_tab

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
# A config that differs from AppConfig defaults and from config/health.json
# in every value an explanation quotes. Weights are pairwise distinct, so a
# weight printed next to the wrong component changes the text.
_WEIGHTS = dict(health_weight_ia=0.21, health_weight_s=0.44,
                health_weight_rh=0.07, health_weight_screen=0.12,
                health_weight_emission=0.16)
_THRESHOLDS = dict(health_verdict_strong_min=91.0,
                   health_verdict_good_min=76.0,
                   health_verdict_weak_min=56.0)
_EMISSION = dict(health_emission_ratio_good_min=0.66,
                 health_emission_ratio_weak_min=0.44)
_SWEEP_BUDGET_S = 480.0  # quoted in minutes; the shipped budget is 600 s
# Numbers other tooltips quote; each differs from its shipped default.
_QUOTED = dict(health_delta_pct=12, health_delta_ug2_pct=7,
               health_emission_uh_sweep_abs_min_ratio=0.55)
_RAW_KEY_PREFIXES = ("tip.", "health.", "common.", "quality.")


def _cfg(**overrides):
    from lm19.app_config import AppConfig
    values = {**_WEIGHTS, **_THRESHOLDS, **_EMISSION, **_QUOTED,
              "health_emission_sweep_max_total_s": _SWEEP_BUDGET_S}
    values.update(overrides)
    return dataclasses.replace(AppConfig(), **values)


def _header_complaints(table):
    """Every header of *table* without a usable tooltip."""
    out = []
    for col in range(table.columnCount()):
        item = table.horizontalHeaderItem(col)
        label = item.text() if item else f"#{col}"
        tip = item.toolTip().strip() if item else ""
        if not tip:
            out.append(f"{label}: no tooltip")
        elif tip.startswith(_RAW_KEY_PREFIXES) or "%{" in tip:
            out.append(f"{label}: raw {tip[:40]!r}")
    return out


def _col_of(tip_key):
    from app.health_columns import HISTORY_COLUMNS
    hits = [i for i, c in enumerate(HISTORY_COLUMNS) if c.tip_key == tip_key]
    assert len(hits) == 1, tip_key
    return hits[0]


def _row_entry():
    """A history entry whose every displayed field is distinct."""
    return {
        "timestamp": "2026-03-04T05:06:07",
        "lamp_id": "L-7",
        "name": "probe-run",
        "mfg_date": "1961-08",
        "conditions": {"an": 2, "ug2_mode": TOPOLOGY_PENTODE,
                       "ua": 251.0, "ug1": -7.3, "ug2": 249.0},
        "health": {
            "index": 83.5,
            "reference_mode": "personal",
            "metrics": {"bias_shift_v": 0.42, "ia_pct": 91.0,
                        "s_pct": 87.0, "r_pct": 104.0, "k_pct": 96.0,
                        "emission_ratio": 0.934,
                        "emission_reserve_pct": 37.0},
            "raw": {"ia_op": 43.7},
        },
        "srk": {"s": 9.6, "r": 41.5, "k": 398.4, "mu_g1g2": 19.2},
        "measurement_points": [{"step": STEP_OP, "ua": 251.0, "ug1": -7.3, "ug2": 249.0, "ia": 43.7},
                               {"step": STEP_OP_END, "ua": 251.0, "ug1": -7.3, "ug2": 249.0, "ia": 42.6}],
    }


# What every data column shows, stated independently of the spec order.
_SHOWS = {
    "health.col_Timestamp": lambda e: e["timestamp"],
    "health.col_Lamp_ID": lambda e: e["lamp_id"],
    "health.col_Name": lambda e: e["name"],
    "common.col_Mfg": lambda e: e["mfg_date"],
    "health.col_An": lambda e: e["conditions"]["an"],
    "health.col_Mode": lambda e: t("health.Mode_short_pentode"),
    "common.Ua": lambda e: e["conditions"]["ua"],
    "common.Ug1": lambda e: e["conditions"]["ug1"],
    "common.Ug2": lambda e: e["conditions"]["ug2"],
    "health.col_Dbias": lambda e: e["health"]["metrics"]["bias_shift_v"],
    "health.col_Index": lambda e: e["health"]["index"],
    "health.Pct_Ia": lambda e: e["health"]["metrics"]["ia_pct"],
    "health.Pct_S": lambda e: e["health"]["metrics"]["s_pct"],
    "health.Pct_R": lambda e: e["health"]["metrics"]["r_pct"],
    "health.Pct_K": lambda e: e["health"]["metrics"]["k_pct"],
    "common.Ia": lambda e: e["health"]["raw"]["ia_op"],
    # (what a test read of its point first and last: ``test_how_far_the_current_went``)
    "health.col_Drift": lambda e: drift_of(e).pct,          # (-2.5 %)
    "health.S_short": lambda e: e["srk"]["s"],
    "health.R_short": lambda e: e["srk"]["r"],
    "health.K_short": lambda e: e["srk"]["k"],
    "health.col_Mu_g2": lambda e: e["srk"]["mu_g1g2"],
    "health.col_Emission": lambda e: e["health"]["metrics"]["emission_ratio"],
    "health.col_Reserve":
        lambda e: e["health"]["metrics"]["emission_reserve_pct"],
    "health.col_Ref": lambda e: t(f"health.RefMode_{e['health']['reference_mode']}"),
    # the distance from the other section of the tube takes the
    # other measurements of the history: one entry has none
    "common.col_Section_spread": lambda e: None,
}


class TestHeadersOnTheBuiltTab:
    """Call sites: the tab hangs the explanations on its real headers."""

    @pytest.fixture(scope="class")
    def built(self):
        cfg = _cfg()
        tab = make_health_tab(cfg)
        yield tab, cfg
        tab.deleteLater()

    def test_every_history_column_has_a_tooltip(self, built):
        tab, _ = built
        assert tab.table.columnCount() > 0
        assert _header_complaints(tab.table) == []

    def test_every_steps_column_has_a_tooltip(self, built):
        tab, _ = built
        assert tab.steps.table.columnCount() > 0
        assert _header_complaints(tab.steps.table) == []

    def test_history_header_is_the_spec_with_the_tab_config(self, built):
        from app.health_columns import HISTORY_COLUMNS, history_header_tooltips
        tab, cfg = built
        expected = history_header_tooltips(cfg)
        assert tab.table.columnCount() == len(HISTORY_COLUMNS)
        for col, spec in enumerate(HISTORY_COLUMNS):
            item = tab.table.horizontalHeaderItem(col)
            assert item.text() == t(spec.label_key)
            assert item.toolTip() == expected[col]

    def test_steps_header_is_the_spec(self, built):
        from app.health_columns import STEPS_COLUMNS, steps_header_tooltips
        tab, _ = built
        expected = steps_header_tooltips()
        assert tab.steps.table.columnCount() == len(STEPS_COLUMNS)
        for col, spec in enumerate(STEPS_COLUMNS):
            item = tab.steps.table.horizontalHeaderItem(col)
            assert item.text() == t(spec.label_key)
            assert item.toolTip() == expected[col]

    def test_index_header_quotes_the_tab_config(self, built):
        from app.health_columns import TIP_INDEX
        tab, cfg = built
        tip = tab.table.horizontalHeaderItem(_col_of(TIP_INDEX)).toolTip()
        for value in _WEIGHTS.values():
            assert f"{value:.2f}" in tip
        for value in _THRESHOLDS.values():
            assert f"{value:g}" in tip
        # The shipped weights must not leak in from anywhere.
        assert "0.35" not in tip and "0.40" not in tip

    def test_emission_header_quotes_the_tab_config(self, built):
        from app.health_columns import TIP_EMISSION
        tab, _ = built
        tip = tab.table.horizontalHeaderItem(_col_of(TIP_EMISSION)).toolTip()
        for value in _EMISSION.values():
            assert f"{value:.2f}" in tip
        assert "0.70" not in tip

    def test_result_panel_explains_index_and_verdict_from_config(self, built):
        from app.health_columns import (health_index_tooltip,
                                        health_verdict_tooltip)
        tab, cfg = built
        assert tab.result.index.toolTip() == health_index_tooltip(cfg)
        assert tab.result.verdict.toolTip() == health_verdict_tooltip(cfg)
        assert "0.21" in tab.result.index.toolTip()
        assert "91" in tab.result.verdict.toolTip()

    def test_reserve_header_says_what_the_reserve_cells_say(self, built):
        from app.health_columns import reserve_tooltip
        from app.health_history import COL_RESERVE
        tab, cfg = built
        expected = reserve_tooltip(cfg)
        assert tab.table.horizontalHeaderItem(COL_RESERVE).toolTip() == expected
        # The tab's own fill path (cached entries, no disk read).
        tab.history.entries = [_row_entry()]
        tab.history.fill()
        assert tab.table.item(0, COL_RESERVE).toolTip() == expected


class TestQuotedNumbersComeFromTheirSource:
    """Numbers a tooltip quotes are passed in from where they are defined
    (configuration, instrument resolution) — the config here differs from
    every shipped default, so a number typed into a translation, or taken
    from the wrong source, shows up as a different text."""

    @pytest.fixture(scope="class")
    def built(self):
        cfg = _cfg()
        tab = make_health_tab(cfg)
        yield tab, cfg
        tab.deleteLater()

    def test_plan_deltas_quote_the_config_share_and_the_resolution(self, built):
        from lm19.protocol import (UA_RESOLUTION_V, UG1_RESOLUTION_V,
                                   UG2_RESOLUTION_V)
        tab, cfg = built
        # ("5 % of |Ug1|" was not so for 40 cards of 57: 0.5 V is the least)
        for field, pct, step, least, most in (
                ("delta_ua", "12", UA_RESOLUTION_V, cfg.health_delta_ua_min_v, cfg.health_delta_ua_max_v),
                ("delta_ug1", "12", UG1_RESOLUTION_V, cfg.health_delta_ug1_min_v, cfg.health_delta_ug1_max_v),
                ("delta_ug2", "7", UG2_RESOLUTION_V, cfg.health_delta_ug2_min_v, cfg.health_delta_ug2_max_v)):
            said = getattr(tab.plan, field).toolTip()
            assert said == t(f"tip.Health_plan_{field}", pct=pct, step=f"{step:g}", least=f"{least:g}", most=f"{most:g}")
            assert f"{least:g}" in said and f"{most:g}" in said

    def test_reserve_quotes_the_configured_sweep_floor(self):
        from app.health_columns import TIP_RESERVE, reserve_tooltip
        text = reserve_tooltip(_cfg())
        # floor 55 %, so the deepest reserve a sweep can find is 45 %.
        assert text == t(TIP_RESERVE, floor="55", reserve_max="45")
        assert text != t(TIP_RESERVE, floor="50", reserve_max="50")
        # Both numbers really arrive: a translation with the floor typed in
        # renders the same text for any config.
        assert "55%" in text and "–45%" in text

    def test_result_panel_explains_the_reserve_from_config(self, built):
        from app.health_columns import reserve_tooltip
        from lm19.health import EMISSION_VERDICT_NORMAL, HEALTH_VERDICT_GOOD
        tab, cfg = built
        tab.result.show_test({
            "health": {"index": 80.0, "verdict": HEALTH_VERDICT_GOOD,
                       "metrics": {"emission_ratio": 0.93,
                                   "emission_verdict": EMISSION_VERDICT_NORMAL,
                                   "emission_reserve_pct": 37.0},
                       "raw": {"ia_op": 40.0},
                       "emission_sweep": {"knee_below_range": False}},
            "srk": {"s": 9.9, "r": 41.0, "k": 19.0, "sg2": None,
                    "mu_g1g2": None, "uncertainty": {}},
        })
        # (the line itself comes first: with two marks in it, it was cut)
        assert tab.result.emission.toolTip() == f"{tab.result.emission.text()}\n\n{reserve_tooltip(cfg)}"
        # ... and they go with that record
        tab.result.show_test({"health": {"index": 80.0, "verdict": HEALTH_VERDICT_GOOD, "metrics": {},
                                         "raw": {"ia_op": 40.0}}, "srk": {}})
        assert tab.result.emission.toolTip() == t("tip.Health_result_emission")


class TestColumnSpec:
    """The spec describes the data the rows actually carry."""

    def test_each_header_names_the_field_below_it(self):
        from app.health_columns import HISTORY_COLUMNS
        from app.health_history import extract_row_values
        entry = _row_entry()
        row = extract_row_values(entry)
        data_cols = HISTORY_COLUMNS[:len(row)]
        assert {c.label_key for c in data_cols} == set(_SHOWS)
        for col, spec in enumerate(data_cols):
            assert row[col] == _SHOWS[spec.label_key](entry), spec.label_key
        assert [c.label_key for c in HISTORY_COLUMNS[len(row):]] == [
            "health.match_col_Sel", "health.match_col_Grp"]

    def test_named_indices_point_at_their_columns(self):
        from app.health_columns import HISTORY_COLUMNS
        from app.health_history import COL_DBIAS, COL_GRP, COL_RESERVE, COL_SEL
        from app.health_columns import CONDITION_COLUMNS, HIGHLIGHTED_COLUMNS
        keys = [c.label_key for c in HISTORY_COLUMNS]
        assert keys[COL_DBIAS] == "health.col_Dbias"
        assert keys[COL_RESERVE] == "health.col_Reserve"
        assert keys[COL_SEL] == "health.match_col_Sel"
        assert keys[COL_GRP] == "health.match_col_Grp"
        assert [keys[c] for c in CONDITION_COLUMNS] == [
            "common.Ua", "common.Ug1", "common.Ug2"]
        assert [keys[c] for c in HIGHLIGHTED_COLUMNS] == [
            "health.col_Index", "common.Ia"]

    @pytest.mark.parametrize("delta", [-1, 1])
    def test_apply_header_refuses_a_count_mismatch(self, delta):
        from PySide6.QtWidgets import QTableWidget

        from app.health_columns import STEPS_COLUMNS, apply_header
        table = QTableWidget(0, len(STEPS_COLUMNS))
        tips = ["x"] * (len(STEPS_COLUMNS) + delta)
        with pytest.raises(ValueError):
            apply_header(table, STEPS_COLUMNS, tips)
        table.setColumnCount(len(STEPS_COLUMNS) + delta)
        with pytest.raises(ValueError):
            apply_header(table, STEPS_COLUMNS, ["x"] * len(STEPS_COLUMNS))


class TestIndexExplanation:
    """The index text follows the configured formula, line by line."""

    @staticmethod
    def _lines(cfg):
        from app.health_columns import health_index_tooltip
        return health_index_tooltip(cfg).split("\n")

    @staticmethod
    def _part(component, weight):
        from app.health_columns import INDEX_PART_KEYS
        return t(INDEX_PART_KEYS[component], w=f"{weight:.2f}")

    def test_every_weighted_component_is_listed_in_formula_order(self):
        from lm19.health import index_weights
        cfg = _cfg()
        weights = index_weights(cfg, is_triode=False, emission_enabled=True)
        lines = self._lines(cfg)
        positions = [lines.index(self._part(c, weights[c]))
                     for c in INDEX_COMPONENTS]
        assert positions == sorted(positions)

    @pytest.mark.parametrize("dropped", INDEX_COMPONENTS)
    def test_a_zero_weight_component_is_left_out(self, dropped):
        from lm19.health import index_weights
        # The config field of a component is named after it; an unknown
        # field makes dataclasses.replace raise, so a new component that
        # breaks the naming fails here loudly.
        cfg = _cfg(**{f"health_weight_{dropped}": 0.0})
        weights = index_weights(cfg, is_triode=False, emission_enabled=True)
        lines = self._lines(cfg)
        for component in INDEX_COMPONENTS:
            present = self._part(component, weights[component]) in lines
            assert present == (component != dropped), component

    def test_renormalisation_sentence_follows_the_flag(self):
        on = self._lines(_cfg(health_renormalize_weights_if_metric_missing=True))
        off = self._lines(_cfg(health_renormalize_weights_if_metric_missing=False))
        assert t("tip.Health_index_renorm") in on
        assert t("tip.Health_index_no_renorm") not in on
        assert t("tip.Health_index_no_renorm") in off
        assert t("tip.Health_index_renorm") not in off

    def test_scale_names_each_band_with_its_own_threshold(self):
        from app.health_columns import emission_verdict_text, health_verdict_text, verdict_scale_text
        from lm19.health import (EMISSION_VERDICT_EXHAUSTED, EMISSION_VERDICT_WEAKENED,
                                 HEALTH_VERDICT_GOOD, HEALTH_VERDICT_REPLACE,
                                 HEALTH_VERDICT_STRONG, HEALTH_VERDICT_WEAK)
        cfg = _cfg()
        by_the_index = t("tip.Health_index_scale", strong="91", good="76",
                     weak="56",
                     v_strong=health_verdict_text(HEALTH_VERDICT_STRONG),
                     v_good=health_verdict_text(HEALTH_VERDICT_GOOD),
                     v_weak=health_verdict_text(HEALTH_VERDICT_WEAK),
                     v_replace=health_verdict_text(HEALTH_VERDICT_REPLACE))
        # ... and what a worn cathode makes of it
        by_the_cathode = t("tip.Health_verdict_cathode",
                           weakened=emission_verdict_text(EMISSION_VERDICT_WEAKENED),
                           good=health_verdict_text(HEALTH_VERDICT_GOOD),
                           exhausted=emission_verdict_text(EMISSION_VERDICT_EXHAUSTED),
                           weak=health_verdict_text(HEALTH_VERDICT_WEAK))
        assert verdict_scale_text(cfg) == f"{by_the_index}\n{by_the_cathode}"
        assert {by_the_index, by_the_cathode} <= set(self._lines(cfg))

    def test_says_r_and_k_are_outside_the_index(self):
        from lm19.health import INDEX_COMPONENTS
        assert t("tip.Health_index_not_counted") in self._lines(_cfg())
        # ...and the formula agrees with the sentence.
        assert not {"r", "k"} & set(INDEX_COMPONENTS)

    def test_clamp_limit_comes_from_the_scoring_constant(self, monkeypatch):
        import app.health_columns as columns
        monkeypatch.setattr(columns, "SCORE_CLAMP_MAX_PCT", 125.0)
        cfg = _cfg()
        intro = columns.health_index_tooltip(cfg)
        assert "125" in intro and "130" not in intro
        ia_pct = columns.history_header_tooltips(cfg)[
            _col_of("tip.Health_col_ia_pct")]
        assert "125" in ia_pct and "130" not in ia_pct


class TestIndexWeightsSingleSource:
    """One function decides the formula; computation and text both read it."""

    def test_every_component_has_an_explanation_line(self):
        from app.health_columns import INDEX_PART_KEYS
        from lm19.health import INDEX_COMPONENTS
        assert set(INDEX_PART_KEYS) == set(INDEX_COMPONENTS)
        assert len(INDEX_COMPONENTS) == len(set(INDEX_COMPONENTS))

    @pytest.mark.parametrize("is_triode", [False, True])
    @pytest.mark.parametrize("emission", [False, True])
    def test_weights_cover_every_component(self, is_triode, emission):
        from lm19.health import (INDEX_COMPONENT_EMISSION, INDEX_COMPONENTS,
                                 INDEX_COMPONENT_SCREEN, index_weights)
        cfg = _cfg()
        w = index_weights(cfg, is_triode=is_triode, emission_enabled=emission)
        assert list(w) == list(INDEX_COMPONENTS)
        assert w[INDEX_COMPONENT_SCREEN] == (0.0 if is_triode else 0.12)
        assert w[INDEX_COMPONENT_EMISSION] == (0.16 if emission else 0.0)

    @pytest.mark.parametrize("topology", [TOPOLOGY_PENTODE, TOPOLOGY_TRIODE])
    @pytest.mark.parametrize("emission", [False, True])
    def test_compute_scores_takes_its_weights_from_index_weights(
            self, monkeypatch, topology, emission):
        import lm19.health_index as health
        from lm19.config import LampConfig, LampRange
        calls = []

        def spy(cfg, *, is_triode, emission_enabled):
            calls.append((is_triode, emission_enabled))
            return {c: (1.0 if c == health.INDEX_COMPONENT_IA else 0.0)
                    for c in health.INDEX_COMPONENTS}

        monkeypatch.setattr(health, "index_weights", spy)
        pentode = topology == TOPOLOGY_PENTODE
        lamp = LampConfig(
            tube_type="EL84", socket="B", anodes=1, warmup_s=120,
            topology=topology, uh=6.3, ih=0.76, ug1=-7.3, ua=250.0, ia=48.0,
            ug2=250.0 if pentode else 0.0, ig2=5.5 if pentode else 0.0,
            s=11.0, r=40.0, k=19.0,
            ranges={"ua": LampRange(0, 250, 10), "ug1": LampRange(-20, 0, 1),
                    "ug2": LampRange(0, 250, 10)},
            limits={})
        refs = health.ReferenceValues(ia=48.0, s=11.0, r=40.0, k=19.0, rh=6.3 / 0.76, screen_ratio=5.5 / 48.0)
        found = health.Measured(
            ia_op=38.4, s=9.9, r=43.0, k=17.0,
            point_op={"ia": 38.4, "ig2": 4.0, "uh": 6.3, "ih": 0.80},
            ia80=34.0 if emission else None, ia100=38.4 if emission else None)
        scores = health._compute_scores(found, refs, lamp, _cfg(), emission_enabled=emission)
        assert calls == [(lamp.is_triode, emission)]
        # Only Ia% weighs: the index IS Ia% — the S% of 90 would move it.
        assert scores.ia_pct == pytest.approx(80.0)
        assert scores.index == pytest.approx(scores.ia_pct)


class TestEmissionExplanation:

    def test_scale_uses_the_configured_thresholds(self):
        from app.health_columns import (TIP_EMISSION, emission_ratio_tooltip,
                                        emission_verdict_text)
        from lm19.health import (EMISSION_VERDICT_EXHAUSTED,
                                 EMISSION_VERDICT_NORMAL,
                                 EMISSION_VERDICT_WEAKENED)
        text = emission_ratio_tooltip(_cfg())
        assert text == "\n".join((
            t(TIP_EMISSION),
            t("tip.Health_emission_scale", heater="80", good="0.66", weak="0.44",
              v_normal=emission_verdict_text(EMISSION_VERDICT_NORMAL),
              v_weakened=emission_verdict_text(EMISSION_VERDICT_WEAKENED),
              v_exhausted=emission_verdict_text(EMISSION_VERDICT_EXHAUSTED)),
        ))


class TestEmissionModeTooltips:
    """The emission-mode list says what each mode does, what it is for and
    how to read it, quoting the configuration the tab was built with."""

    @pytest.fixture(scope="class")
    def built(self):
        cfg = _cfg()
        tab = make_health_tab(cfg)
        yield tab, cfg
        tab.deleteLater()

    @staticmethod
    def _item_tip(combo, code):
        from PySide6.QtCore import Qt
        index = combo.findData(code)
        assert index >= 0, code
        return combo.itemData(index, Qt.ItemDataRole.ToolTipRole)

    def test_every_mode_has_its_tooltip_key(self):
        from app.health_plan import EMISSION_MODE_TIP_KEYS
        from lm19.health import EMISSION_MODES
        assert set(EMISSION_MODE_TIP_KEYS) == set(EMISSION_MODES)

    def test_every_list_item_carries_its_tooltip(self, built):
        from app.health_plan import emission_mode_item_tooltip
        from lm19.health import EMISSION_MODES
        tab, cfg = built
        combo = tab.plan.emission_mode
        assert {combo.itemData(i) for i in range(combo.count())} == set(EMISSION_MODES)
        for code in EMISSION_MODES:
            tip = self._item_tip(combo, code)
            assert tip == emission_mode_item_tooltip(code, cfg)
            assert tip.strip() and "%{" not in tip

    def test_single_point_is_read_by_the_configured_scale(self, built):
        from app.health_columns import emission_scale_text
        from app.health_plan import EMISSION_MODE_TIP_KEYS
        from lm19.health import EMISSION_MODE_SINGLE
        tab, cfg = built
        tip = self._item_tip(tab.plan.emission_mode, EMISSION_MODE_SINGLE)
        assert tip == "\n".join((t(EMISSION_MODE_TIP_KEYS[EMISSION_MODE_SINGLE]),
                                 emission_scale_text(cfg)))
        assert "0.66" in tip and "0.70" not in tip

    def test_sweep_quotes_the_configured_time_budget(self, built):
        from app.health_plan import EMISSION_MODE_TIP_KEYS
        from lm19.health import EMISSION_MODE_SWEEP
        tab, _ = built
        tip = self._item_tip(tab.plan.emission_mode, EMISSION_MODE_SWEEP)
        key = EMISSION_MODE_TIP_KEYS[EMISSION_MODE_SWEEP]
        minutes = f"{_SWEEP_BUDGET_S / 60:g}"
        assert tip == t(key, budget=minutes)
        assert tip != t(key, budget="10")

    def test_the_choice_itself_is_explained(self, built):
        tab, _ = built
        tip = tab.plan.emission_mode.toolTip()
        assert tip == t("tip.Health_plan_emission_mode")
        assert tip.strip() and not tip.startswith(_RAW_KEY_PREFIXES)


class TestEveryLocale:
    """All locales: keys present, texts complete, headers unambiguous."""

    @pytest.mark.parametrize("locale", available_locales())
    def test_every_explanation_renders_completely(self, locale):
        from app.health_columns import (health_index_tooltip,
                                        health_verdict_tooltip,
                                        history_header_tooltips,
                                        steps_header_tooltips)
        from app.health_columns import reserve_tooltip
        from app.health_plan import emission_mode_item_tooltip, plan_delta_tooltip
        from lm19.health import EMISSION_MODES
        cfg = _cfg()
        with locale_override(locale):
            texts = (history_header_tooltips(cfg) + steps_header_tooltips()
                     + [health_index_tooltip(cfg), health_verdict_tooltip(cfg),
                        t("tip.Health_plan_emission_mode"),
                        reserve_tooltip(cfg)]
                     + [emission_mode_item_tooltip(code, cfg)
                        for code in sorted(EMISSION_MODES)]
                     + [plan_delta_tooltip(key, 10, 1.0, 5.0, 50.0) for key in (
                         "tip.Health_plan_delta_ua", "tip.Health_plan_delta_ug1",
                         "tip.Health_plan_delta_ug2")])
        bad = [x[:50] for x in texts
               if not x.strip() or "%{" in x or x.startswith(_RAW_KEY_PREFIXES)]
        assert bad == [], f"{locale}: {bad}"

    @pytest.mark.parametrize("locale", available_locales())
    def test_no_health_table_repeats_a_header(self, locale):
        from app.health_columns import HISTORY_COLUMNS, STEPS_COLUMNS
        tr = translator_for(locale)
        for columns in (HISTORY_COLUMNS, STEPS_COLUMNS):
            labels = [tr(c.label_key) for c in columns]
            assert len(labels) == len(set(labels)), (locale, labels)

    @pytest.mark.parametrize("locale", available_locales())
    def test_compare_table_repeats_no_header(self, locale):
        # The manufacturing-date label key is shared with Compare, whose
        # table also has a timestamp column: the two must read differently.

        from app.compare_tab import CompareTab
        with locale_override(locale):
            tab = CompareTab()
        try:
            labels = [tab.table.horizontalHeaderItem(c).text()
                      for c in range(tab.table.columnCount())]
        finally:
            tab.deleteLater()
        assert len(labels) == len(set(labels)), (locale, labels)
