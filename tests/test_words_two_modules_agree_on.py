"""Words one module writes and another compares: each has one home, and what
must hold of it there.

``test_conventions_guards.py::TestContractVocabularies`` keeps the words out of
the code. Here: the words that stand in saved files and configurations keep
their spelling, a list of the window offers its whole registry, a map from a
word to a colour or a text knows every word, and a word nobody knows is an
error instead of another branch.
"""
from __future__ import annotations

import json
from operator import attrgetter
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PySide6.QtWidgets import QComboBox, QPushButton

from app import ui_theme
from app.amp_control_panel import AmpControlPanel
from app.amplifier_report import _format_method_tag, analysis_error_html
from app.compare_tab import CompareTab
from app.export_manager import SPICE_MODEL_CHOICES
from app.health_history import FILTER_ALL
from app.import_dialog import ImportMetaDialog
from app.live_panel import LIVE_LAYOUTS, LivePanel
from app.match_panel import MATCH_SOURCES, MatchPanel
from app.model_dialog import _QUALITY_COLORS
from app.plotting.curve_families import _SCREEN_Y_PARAMS, Y_LABELS, read_values
from i18n_setup import t
from lm19 import constants as C, tube_params
from lm19.amp_engine import ANALYSIS_ERRORS, VIEW_ERR_NEEDS_UG2
from lm19.amplifier.constants import (
    CIRCUITS, CLASS_A_POWER_MODES, HD_METHODS, OPT_TARGETS, SRK_CHECK_OK, SRK_CHECKS,
    TAP_SWEEP_OFF, TAP_SWEEPS,
)
from lm19.app_config import AppConfig, config_file_and_key
from lm19.calibration import CAL_DIRECTIONS, IA_RANGE_CHANNELS, CalibrationData
from lm19.curve_data import (
    _CURVES_Y_META, CURVE_QUANTITIES, CURVE_READ_OFF_POINTS, build_curves_fields,
)
from lm19.health import EMISSION_MODES, HEALTH_VERDICTS
from lm19.health_targets import CENTERS
from lm19.optimizer import OptimizerConstraints
from lm19.quality import AMP_CLASSES
from lm19.tube_matching import (
    DELTA_QUALITIES, GROUP_RULES, MATCH_MODES, MATCH_USES, MATCHING_PROTOCOLS, PAIR_ALGORITHMS,
    SECTION_MODES,
)
from lm19.tube_model_base import FIT_QUALITIES
from lm19.tube_params import (
    REEFMAN_BEAM, REEFMAN_EXPONENTIAL, REEFMAN_TYPES, REEFMAN_VARIABLE_MU, ReefmanParams,
)
from tests._health_rig import make_health_tab

pytestmark = pytest.mark.usefixtures("qapp")


PROGRAM = Path(tube_params.__file__).resolve().parents[1]
CORE = dict(mu=20.0, ex=1.3, kg1=200.0, kg2=2000.0, kp=100.0, kvb=1000.0, als=3.0, be=0.1, A=0.001)


def _offered(combo: QComboBox) -> List[Any]:
    return [combo.itemData(i) for i in range(combo.count())]


class TestWordsKeptInFilesKeepTheirSpelling:
    """A constant may be renamed; its word stands in the records of the user
    and in the configuration, and is compared with what is read from there."""

    @pytest.mark.parametrize("registry, words", [
        (C.VERDICTS, "Strong Good Weak Replace N/A"),
        (CENTERS, "central shifted_op"),
        (MATCH_USES, "latest best"),
        (PAIR_ALGORITHMS, "greedy optimal"),
        (GROUP_RULES, "least_spread best_first"),
        (REEFMAN_TYPES, "PenthodeD PenthodeDE PenthodeVD PenthodeVDE BTetrodeD BTetrodeDE"),
        (CAL_DIRECTIONS, "read set"),
        (IA_RANGE_CHANNELS, "ia_low ia_high")])
    def test_the_words(self, registry: Any, words: str) -> None:
        assert sorted(registry) == sorted(words.split())

    def test_a_health_test_and_a_scan_give_the_same_verdicts(self) -> None:
        assert HEALTH_VERDICTS == C.VERDICTS

    @pytest.mark.parametrize("setting, registry", [
        ("health_matching_use", MATCH_USES), ("health_matching_anode", SECTION_MODES),
        ("health_matching_algorithm", PAIR_ALGORITHMS),
        ("health_matching_protocol", MATCHING_PROTOCOLS),
        ("health_matching_group_rule", GROUP_RULES),
        ("compare_matching_algorithm", PAIR_ALGORITHMS),
        ("compare_matching_group_rule", GROUP_RULES),
        ("health_emission_mode_default", EMISSION_MODES)])
    def test_a_setting_begins_with_one_of_them(self, setting: str, registry: Any) -> None:
        """Of the program and of the file it is shipped with: the list of the
        window passes over a word it does not offer."""
        name, key = config_file_and_key(setting)
        assert self._shipped(f"{name}.json")[key] in registry
        assert getattr(AppConfig(), setting) in registry

    @staticmethod
    def _shipped(name: str) -> Dict:
        return json.loads((PROGRAM / "config" / name).read_text(encoding="utf-8"))

    def test_the_shipped_configuration_speaks_them(self) -> None:
        types = {item["reefman"]["type"] for item in self._shipped("tube_params.json")["tubes"].values()
                 if item.get("reefman")}
        assert types and types <= REEFMAN_TYPES
        channels = {f"{channel}_{direction}" for channel in
                    ("ua", "ug1", "ug2", "uh", "ih", "ig2", *IA_RANGE_CHANNELS)
                    for direction in CAL_DIRECTIONS}
        assert set(CalibrationData().channels) <= channels


class TestAListOffersItsWholeRegistry:

    @pytest.mark.parametrize("combo, registry", [
        ("optimizer.opt_target_combo", OPT_TARGETS), ("sweeps.ul_sweep_mode_combo", TAP_SWEEPS),
        ("optimizer.opt_class_a_mode_combo", CLASS_A_POWER_MODES),
        ("hd_method_combo", HD_METHODS), ("circuit_combo", CIRCUITS)])
    def test_of_the_amplifier_panel(self, combo: str, registry: Any) -> None:
        panel = AmpControlPanel()
        offered = _offered(attrgetter(combo)(panel))
        assert len(offered) == len(registry) and set(offered) == set(registry)
        panel.close()

    def test_the_modes_of_an_import(self) -> None:
        dialog = ImportMetaDialog()
        offered = _offered(dialog.topology_combo)
        dialog.close()
        assert len(offered) == len(C.UG2_MODES) and set(offered) == C.UG2_MODES

    def test_the_mode_filter_of_compare(self) -> None:
        """Every mode, after the word for all of them."""
        tab = CompareTab()
        offered = _offered(tab.matching.mode_combo)
        tab.close()
        assert offered[0] == FILTER_ALL
        assert len(offered) == len(C.UG2_MODES) + 1 and set(offered[1:]) == C.UG2_MODES

    def test_the_mode_filter_of_health(self) -> None:
        tab = make_health_tab()
        offered = _offered(tab.history.filter_mode_combo)
        tab.close()
        assert offered[0] == FILTER_ALL
        assert len(offered) == len(C.UG2_MODES) + 1 and set(offered[1:]) == C.UG2_MODES

    @pytest.mark.parametrize("combo, registry", [
        ("mode_combo", MATCH_MODES), ("use_combo", MATCH_USES),
        ("algorithm_combo", PAIR_ALGORITHMS), ("protocol_combo", MATCHING_PROTOCOLS),
        ("sections_combo", SECTION_MODES)])
    def test_of_the_match_panel(self, combo: str, registry: Any) -> None:
        panel = MatchPanel()
        offered = _offered(getattr(panel, combo))
        assert len(offered) == len(registry) and set(offered) == set(registry)

    @pytest.mark.parametrize("combo, registry", [
        ("amp_class_combo", AMP_CLASSES), ("algorithm_combo", PAIR_ALGORITHMS),
        ("sections_combo", SECTION_MODES)])
    def test_of_the_compare_tab(self, combo: str, registry: Any) -> None:
        tab = CompareTab()
        offered = _offered(getattr(tab.matching, combo))
        assert len(offered) == len(registry) and set(offered) == set(registry)
        tab.close()

    def test_the_models_of_a_spice_export(self) -> None:
        offered = [word for word, _label in SPICE_MODEL_CHOICES]
        assert len(offered) == len(C.MODEL_TYPES) and set(offered) == C.MODEL_TYPES

    def test_the_sources_of_an_analysis(self) -> None:
        """The measurements stand first, then the models of the series."""
        panel = AmpControlPanel()
        panel.set_available_models({C.MODEL_TYPE_KOREN: "Koren"})
        assert panel.data_source_combo.checked_keys() == [
            C.SOURCE_MEASUREMENTS, C.MODEL_TYPE_KOREN]
        panel.data_source_combo.set_all_checked(False)
        assert panel.params_snapshot().sources == [C.SOURCE_MEASUREMENTS]
        panel.close()

    def test_the_buttons_of_the_match_panel_name_every_source(self) -> None:
        panel = MatchPanel()
        asked: List[str] = []
        panel.calculate_requested.connect(lambda config: asked.append(config.source))
        for button in (panel.calc_all_btn, panel.calc_filtered_btn, panel.calc_selected_btn):
            assert isinstance(button, QPushButton)
            button.setEnabled(True)
            button.click()
        assert len(asked) == len(set(asked)) == len(MATCH_SOURCES)
        assert set(asked) == MATCH_SOURCES

    def test_a_run_begins_with_words_of_the_lists(self) -> None:
        asked = OptimizerConstraints()
        assert asked.target in OPT_TARGETS and asked.ul_tap_mode == TAP_SWEEP_OFF
        assert asked.class_a_power_mode in CLASS_A_POWER_MODES


class TestAMapKnowsEveryWord:

    def test_the_colours(self) -> None:
        assert set(ui_theme.QUALITY_COLORS) == C.VERDICTS - {C.VERDICT_NA}
        assert set(ui_theme.DELTA_QUALITY_COLOR_MAP) == set(DELTA_QUALITIES)
        assert set(_QUALITY_COLORS) == FIT_QUALITIES

    def test_every_check_of_the_s_r_k_has_its_text(self) -> None:
        plain = _format_method_tag({"method": "numerical"})
        said = {check: _format_method_tag({"method": "numerical", "srk_check": check,
                                           "srk_divergence_pct": 37.0}) for check in SRK_CHECKS}
        assert len(set(said.values()) | {plain}) == len(SRK_CHECKS) + 1
        # the check does not take the place of what the figures come from
        assert all(text.startswith(plain) for text in said.values())
        assert all("37" in text for check, text in said.items() if check != SRK_CHECK_OK)

    def test_every_failure_of_an_analysis_has_its_text(self) -> None:
        """A screen voltage is asked for in a dialog; the others are told."""
        told = {error: analysis_error_html(error) for error in ANALYSIS_ERRORS - {VIEW_ERR_NEEDS_UG2}}
        assert len(told) >= 2 and len(set(told.values())) == len(told)
        assert t("amp.analysis_failed") not in told.values()

    def test_the_quantities_of_the_curves_plot(self) -> None:
        assert set(_CURVES_Y_META) == set(CURVE_QUANTITIES) == set(Y_LABELS)
        assert set(_SCREEN_Y_PARAMS) < set(CURVE_READ_OFF_POINTS) < set(CURVE_QUANTITIES)
        named = [build_curves_fields(quantity, "Ua")["y_name"] for quantity in CURVE_QUANTITIES]
        assert len(set(named)) == len(CURVE_QUANTITIES)

    def test_each_read_off_the_points_is_read(self) -> None:
        """One the reader does not know is a curve of zeros."""
        point = {"ua": 250.0, "ug1": -7.3, "ug2": 200.0, "ia": 48.0, "ig2": 5.0}
        read = [read_values([point], quantity)[0]
                for quantity in CURVE_READ_OFF_POINTS]
        assert read == [48.0, 5.0, 12.0, 1.0, pytest.approx(9.6)]

    def test_the_layouts_of_the_live_panel_differ(self) -> None:
        panels = {layout: LivePanel(layout_mode=layout) for layout in LIVE_LAYOUTS}
        rows = {panel.layout().rowCount() for panel in panels.values()}
        assert len(rows) == len(LIVE_LAYOUTS) == 2

class TestTheVariantsOfTheReefmanModel:

    def test_each_adds_what_its_name_says(self) -> None:
        """By the names of TubeLib.inc: BTetrode - secondary emission, V -
        variable mu, E at the end - the exponential splitting."""
        assert REEFMAN_BEAM == {kind for kind in REEFMAN_TYPES if kind.startswith("BTetrode")}
        assert REEFMAN_VARIABLE_MU == {kind for kind in REEFMAN_TYPES if kind.startswith("PenthodeV")}
        assert REEFMAN_EXPONENTIAL == {kind for kind in REEFMAN_TYPES if kind.endswith("DE")}

    @pytest.mark.parametrize("kind", sorted(REEFMAN_TYPES))
    def test_the_names_are_known(self, kind: str) -> None:
        assert ReefmanParams(type=kind, **CORE).type == kind

    @pytest.mark.parametrize("kind", ["Penthode", "btetroded", ""])
    def test_another_name_is_an_error(self, kind: str) -> None:
        """It was computed as the plain pentode, without a word."""
        with pytest.raises(ValueError, match="BTetrodeDE"):
            ReefmanParams(type=kind, **CORE)

    def test_the_reader_of_the_sets_refuses_it(self) -> None:
        """The caller leaves that tube out with a WARNING."""
        with pytest.raises(ValueError, match="Pentode"):
            tube_params._load_tube_entry("TYPO", {
                "topology": C.TOPOLOGY_PENTODE,
                C.MODEL_TYPE_REEFMAN: {"type": "Pentode", **CORE}}, {})


class TestADirectionOfACalibration:

    @pytest.mark.parametrize("ask", [
        lambda cal: cal.get_channel("ua", "reed"),
        lambda cal: cal.set_channel("ua", "reed", 1.1, 0.0),
        lambda cal: cal.reset_channel("ua", "reed")])
    def test_there_is_none_of_is_an_error(self, ask: Any) -> None:
        """It got an entry of its own, and the value went on uncorrected."""
        calibration = CalibrationData()
        before = set(calibration.channels)
        with pytest.raises(KeyError):
            ask(calibration)
        assert set(calibration.channels) == before
