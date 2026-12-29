"""What is wrong with the fit of a model goes with the model.

A screen whose current nobody has read was told of by two fitters out of
three, each in words of its own. The table of all the models called every one
of them "OK", and a model taken from that table stood on the plots with
nothing said of it; the message of a SPICE file knew of one warning of one
fitter. The same model, and what its figures were worth depended on the way it
had come.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Dict, List, Set, Tuple

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

import app.export_manager as export_manager
from app.main_window import MainWindow
from app.model_dialog import ModelDialog
from app.model_words import fit_warning_lines
from i18n_setup import available_locales, locale_override, t
from lm19.amplifier.constants import HD_METHOD_5POINT
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    MODEL_TYPES,
    QUALITY_GOOD,
    QUALITY_UNKNOWN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import WARNING_MARK
from lm19.tube_model_base import (
    FIT_QUALITY_YELLOW_PCT,
    MODEL_REGISTRY,
    MODEL_WARN_AT_A_LIMIT,
    MODEL_WARN_NO_IG2,
    MODEL_WARN_ONE_ANODE_VOLTAGE,
    MODEL_WARN_ONE_GRID_LEVEL,
    ModelFitError,
    ModelFitResult,
    fit_warnings_of,
    model_as_measured,
    stopped_by_a_range,
)
from lm19.tube_sim import ScanGrid, fit_koren, load_model
from tests._sim_rig import wait_for

# (every model fitted, and a stage analysed on each)
pytestmark = pytest.mark.timeout(60)

KINDS = sorted(MODEL_TYPES)
TUBE = "EL84"
SCREENS = (150.0, 250.0, 50.0)      # three: enough for every fitter


def _scan(tube: str = TUBE, *, screen_read: bool = True) -> List[Dict]:
    """A scan that ends short of 0 V of grid, as the tester takes it."""
    points = load_model(tube).generate_scan(ScanGrid(
        ua=(20, 300, 40), ug1=(-12, -2, 1), ug2=SCREENS, uh=6.3, ih=0.76))
    return points if screen_read else [
        {key: value for key, value in p.items() if key != "ig2"} for p in points]


@pytest.fixture(scope="module")
def fits() -> Callable[[str, bool], ModelFitResult]:
    """The fit of a kind of model to the pentode, by whether its screen was
    read; each made once."""
    made: Dict[object, ModelFitResult] = {}

    def fit(kind: str, screen_read: bool) -> ModelFitResult:
        if (kind, screen_read) not in made:
            made[kind, screen_read] = MODEL_REGISTRY[kind].fitter(
                _scan(screen_read=screen_read), TOPOLOGY_PENTODE)
        return made[kind, screen_read]
    return fit


def _codes(warnings: List[Dict]) -> List[str]:
    return [warning["code"] for warning in warnings]


# ── the fitters ───────────────────────────────────────────────────────

class TestAScreenNobodyHasReadTheCurrentOf:

    def test_every_model_says_so_in_the_same_words(
            self, fits: Callable[[str, bool], ModelFitResult]) -> None:
        said: Set[str] = set()
        for kind in KINDS:
            warnings = [w for w in fits(kind, False).warnings
                        if w["code"] == MODEL_WARN_NO_IG2]
            assert len(warnings) == 1, kind
            said.update(fit_warning_lines(warnings))
        assert len(said) == 1

    @pytest.mark.parametrize("kind", KINDS)
    def test_one_that_was_read_is_no_warning(
            self, kind: str, fits: Callable[[str, bool], ModelFitResult]) -> None:
        assert MODEL_WARN_NO_IG2 not in _codes(fits(kind, True).warnings)

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_model_has_what_its_fit_has(
            self, kind: str, fits: Callable[[str, bool], ModelFitResult]) -> None:
        fit = fits(kind, False)
        assert fit.warnings and fit_warnings_of(fit.model) == fit.warnings
        # ... and so has the one that is pinned to the line of its scan
        pinned = model_as_measured(fit.model, TOPOLOGY_TRIODE_CONNECTED, _scan())
        assert pinned is not fit.model
        assert fit_warnings_of(pinned) == fit.warnings

    @pytest.mark.parametrize("kind, topology", [
        (MODEL_TYPE_KOREN, TOPOLOGY_TRIODE), (MODEL_TYPE_DEMPWOLF, TOPOLOGY_TRIODE),
        (MODEL_TYPE_KOREN, TOPOLOGY_TRIODE_CONNECTED)])
    def test_a_tube_without_a_screen_of_its_own_is_not_told_of_one(
            self, kind: str, topology: str) -> None:
        """Beside a triode: a screen that goes with the anode is a part of
        it for Koren, who then fits a triode (Dempwolf fits a pentode)."""
        points = load_model("12AU7").generate_scan(ScanGrid(
            ua=(20, 300, 20), ug1=(-13, -1, 2), ug2=(0, 0, 0), uh=6.3, ih=0.3))
        warnings = MODEL_REGISTRY[kind].fitter(points, topology).warnings
        assert MODEL_WARN_NO_IG2 not in _codes(warnings)


class TestPointsOfOneLineOfTheFamily:
    """A model put through one curve of a tube has next to no error over it,
    whatever it makes of the others: an EL84 taken from its curve at -8 V came
    out with a mu of 46 for its 19, and the fit was called good."""

    @staticmethod
    def _line(voltage: str, at: float, spread: float) -> List[Dict]:
        """The points of a scan that stand at one value of ``voltage``, read
        back within ``spread`` of it."""
        return [{**point, voltage: at + spread * (index % 3 - 1) / 2.0}
                for index, point in enumerate(
                    p for p in _scan() if p[voltage] == pytest.approx(at))]

    @pytest.mark.parametrize("voltage, at, spread, code", [
        ("ug1", -8.0, 0.04, MODEL_WARN_ONE_GRID_LEVEL),
        ("ua", 260.0, 1.0, MODEL_WARN_ONE_ANODE_VOLTAGE),
    ])
    @pytest.mark.parametrize("kind", KINDS)
    def test_a_small_error_over_it_is_no_good_fit(
            self, kind: str, voltage: str, at: float, spread: float,
            code: str) -> None:
        points = self._line(voltage, at, spread)
        assert len({p[voltage] for p in points}) == 3   # (as a tester reads it)
        dialog = ModelDialog(points=points, is_triode=False)
        _fit(kind)(dialog)
        fit = MODEL_REGISTRY[kind].fitter(points, TOPOLOGY_PENTODE)
        assert _codes(fit.warnings).count(code) == 1
        assert fit.rms_pct < FIT_QUALITY_YELLOW_PCT and fit.quality == QUALITY_UNKNOWN
        verdict, *told = dialog.fit_info.text().splitlines()
        assert verdict.endswith(t("model.Quality_unknown"))
        assert fit_warning_lines([{"code": code}])[0] in told

    @pytest.mark.parametrize("voltage, pair", [
        ("ug1", (-8.0, -7.0)), ("ua", (220.0, 260.0))])
    def test_two_lines_are_not_one(self, voltage: str, pair: Tuple[float, float]) -> None:
        points = [p for p in _scan() if p[voltage] in pair]
        fit = MODEL_REGISTRY[MODEL_TYPE_KOREN].fitter(points, TOPOLOGY_PENTODE)
        assert fit.quality == QUALITY_GOOD and fit.warnings == []


class TestASearchStoppedByItsLimits:
    """Nineteen points of an EL84, three grid levels at one screen: Koren went
    through them with an error of 0.4 per cent and a Kg2 of 20 000, the largest
    he is let to. The fit was called good, and past these points the screen of
    such a tube takes anything."""

    @staticmethod
    def _of_a_tube(tube: str, **changed: float) -> List[Dict]:
        """The scan of a tube with some numbers of its own."""
        model = load_model(tube)
        model = dataclasses.replace(model, koren=dataclasses.replace(model.koren, **changed))
        screens = SCREENS if model.topology == TOPOLOGY_PENTODE else (0, 0, 0)
        return model.generate_scan(ScanGrid(
            ua=(20, 300, 40), ug1=(-12, -2, 1), ug2=screens, uh=6.3, ih=0.76))

    @staticmethod
    def _told(warnings: List[Dict]) -> List[str]:
        return [w["numbers"] for w in warnings if w["code"] == MODEL_WARN_AT_A_LIMIT]

    @pytest.mark.parametrize("kind, tube, changed, told", [
        (MODEL_TYPE_KOREN, TUBE, {"kg2": 60000.0}, "Kg2 = 20000"),
        (MODEL_TYPE_KOREN, "12AU7", {"ex": 4.2}, "Ex = 3.50"),
        (MODEL_TYPE_REEFMAN, TUBE, {"ex": 3.1}, "Ex = 2.50"),
        (MODEL_TYPE_DEMPWOLF, TUBE, {"ex": 3.1}, "γ = 2.50"),
        (MODEL_TYPE_DEMPWOLF, "12AU7", {"ex": 3.1}, "γ = 2.50"),
    ])
    def test_is_told_with_the_number(
            self, kind: str, tube: str, changed: Dict[str, float], told: str) -> None:
        """A tube with a number no search of this fitter gets to."""
        topology = load_model(tube).topology
        fit = MODEL_REGISTRY[kind].fitter(self._of_a_tube(tube, **changed), topology)
        (numbers,) = self._told(fit.warnings)
        assert told in numbers.split(", ")
        assert numbers in "\n".join(fit_warning_lines(fit_warnings_of(fit.model)))

    @pytest.mark.parametrize("kind", KINDS)
    def test_a_scan_of_the_field_settles_them(
            self, kind: str, fits: Callable[[str, bool], ModelFitResult]) -> None:
        assert self._told(fits(kind, True).warnings) == []

    def test_it_is_held_to_the_limits_of_its_own_start(self) -> None:
        """The set of the reference is one of them, and of a tube of a low mu it
        lets the search to a mu of 15 and no further. A tube of 15, found from
        the readings with room to spare, was not stopped there."""
        of_the_reference = load_model("6S19P").koren
        assert of_the_reference.mu < 8.0
        fit = fit_koren(self._of_a_tube("12AU7", mu=15.0), TOPOLOGY_TRIODE, of_the_reference)
        assert fit.params["mu"] == pytest.approx(15.0, rel=0.005)
        assert self._told(fit.warnings) == []

    @pytest.mark.parametrize("number, stopped", [
        (100.0, True), (99.2, True), (98.0, False), (10.0, True), (10.09, True), (10.3, False)])
    def test_near_an_end_is_at_it(self, number: float, stopped: bool) -> None:
        """A search with limits comes to one from inside."""
        assert bool(stopped_by_a_range([5.0, number], ([1.0, 10.0], [9.0, 100.0]), {1: "x"})) is stopped

    def test_all_of_them_are_named_and_none_that_was_not_asked_about(self) -> None:
        (warning,) = stopped_by_a_range(
            [500.0, 0.8, 7.0, 0.5], ([3.0, 0.8, 1.0, 0.5], [500.0, 2.5, 9.0, 60.0]), {0: "µ", 1: "Ex", 2: "Kg1"})
        assert warning == {"code": MODEL_WARN_AT_A_LIMIT, "numbers": "µ = 500, Ex = 0.800"}


# ── the window ────────────────────────────────────────────────────────

def _show(window: MainWindow, points: List[Dict]) -> None:
    # (the quickest method: the analysis of a stage is no part of it)
    method = window.amp_control_panel.hd_method_combo
    method.setCurrentIndex(method.findData(HD_METHOD_5POINT))
    plots = window.plot_mgr
    plots.points = [{**p, "series_id": 0} for p in points]
    plots.refresh_lamp_combos()
    plots.refresh_ug2_combos(plots.points)
    plots.invalidate_cache()
    plots.render_all()


def _in_the_dialog(monkeypatch: pytest.MonkeyPatch,
                   does: Callable[[ModelDialog], None]) -> None:
    """The next dialog of models: what the user does in it, and "Add"."""
    def exec_(dialog: ModelDialog) -> int:
        does(dialog)
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(ModelDialog, "exec", exec_)


def _fit(kind: str) -> Callable[[ModelDialog], None]:
    def does(dialog: ModelDialog) -> None:
        dialog.model_type_combo.setCurrentIndex(
            dialog.model_type_combo.findData(kind))
        dialog.fit_radio.setChecked(True)
        dialog._on_accept()
        wait_for(lambda: dialog._fit_worker is None)
    return does


def _alerts(window: MainWindow) -> List[str]:
    return window.warning_indicator.told.get("model_fit", [])


def _names_in_the_lists(window: MainWindow) -> List[str]:
    combo = window.lamp_calc_combo
    return [combo.itemText(i) for i in range(combo.count())]


class TestAModelOnThePlots:

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_indicator_and_the_lists_tell_of_it(
            self, kind: str, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            fits: Callable[[str, bool], ModelFitResult]) -> None:
        _show(window, _scan(screen_read=False))
        _in_the_dialog(monkeypatch, _fit(kind))
        window._show_model_dialog()
        ((name, *told),) = [entry.splitlines() for entry in _alerts(window)]
        assert MODEL_REGISTRY[kind].label.split()[0] in name
        assert told == fit_warning_lines(fits(kind, False).warnings)
        (listed,) = [text for text in _names_in_the_lists(window) if name in text]
        assert listed.endswith(WARNING_MARK)

    def test_a_clean_model_is_not_marked(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        _show(window, _scan())
        _in_the_dialog(monkeypatch, _fit(MODEL_TYPE_KOREN))
        window._show_model_dialog()
        assert len(window.plot_mgr.series_models) == 1
        assert _alerts(window) == []
        assert not any(WARNING_MARK in name for name in _names_in_the_lists(window))

    def test_a_model_taken_from_the_table_of_all_comes_with_the_same(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch, qtbot,
            fits: Callable[[str, bool], ModelFitResult]) -> None:
        """"Compare all" and "Add selected": no way round the warnings."""
        _show(window, _scan(screen_read=False))
        for kind in KINDS:      # (each is fitted once for the whole file)
            monkeypatch.setitem(MODEL_REGISTRY, kind, dataclasses.replace(
                MODEL_REGISTRY[kind],
                fitter=lambda _points, _topology, made=fits(kind, False): made))
        seen: Dict[str, object] = {}

        def compare_and_add(dialog: ModelDialog) -> None:
            dialog.show()
            dialog._compare_btn.click()
            qtbot.waitUntil(lambda: bool(dialog._compare_rows), timeout=10_000)
            QApplication.processEvents()
            seen["fields"] = [(spin.height(), spin.sizeHint().height()) for spin in (
                dialog.ua_start, dialog.ug1_stop, dialog.ug2_step_spin)]
            seen["shown"] = dialog._compare_notes_area.isVisible()
            seen["series"] = dialog._series_name
            table = dialog._compare_table
            seen["outcomes"] = [
                [table.item(row, col).text() for col in range(table.columnCount())
                 if table.item(row, col) is not None]
                for row in range(table.rowCount())]
            seen["notes"] = dialog._compare_notes.text().splitlines()
            for box in dialog._compare_checkboxes:
                box.setChecked(True)
            dialog._add_selected_btn.click()

        _in_the_dialog(monkeypatch, compare_and_add)
        window._show_model_dialog()

        ok = t("model.outcome_ok")
        assert len(seen["outcomes"]) == len(KINDS)
        for cells in seen["outcomes"]:
            assert ok not in cells
            assert any(WARNING_MARK in cell for cell in cells)
        expected = {line for kind in KINDS
                    for line in fit_warning_lines(fits(kind, False).warnings)}
        assert sorted(line.split(": ", 1)[1] for line in seen["notes"]) == sorted(expected)
        # ... each once, with the models it is of
        (missing,) = [line for line in seen["notes"]
                      if line.endswith(fit_warning_lines([{"code": MODEL_WARN_NO_IG2}])[0])]
        assert all(MODEL_REGISTRY[kind].label in missing for kind in KINDS)
        # and they take no room from the fields above them
        assert seen["shown"]
        assert all(height >= wanted for height, wanted in seen["fields"]), seen["fields"]
        # and on the plots each of the three with its own
        assert len(window.plot_mgr.series_models) == len(KINDS)
        assert sorted(sorted(entry.splitlines()[1:]) for entry in _alerts(window)) == sorted(
            sorted(fit_warning_lines(fits(kind, False).warnings)) for kind in KINDS)
        assert sum(WARNING_MARK in name for name in _names_in_the_lists(window)) == len(KINDS)
        # ... and with the lamp it was fitted to
        assert all(seen["series"] and seen["series"] in window.plot_mgr.series_labels[sid]
                   for sid in window.plot_mgr.series_models)


class TestASpiceFile:
    """The menu of the window, through to the file and the message."""

    @staticmethod
    def _export(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                path: Path, kind: str, *, loaded: bool) -> str:
        """What the user is told of the file; ``loaded`` — the model on the
        plots is written as it is."""
        def choose(dialog: export_manager.SpiceExportDialog) -> int:
            for radio in dialog._model_radios:
                radio.setChecked(radio._model_key == kind)
            dialog.cb_use_loaded.setChecked(loaded)
            return QDialog.DialogCode.Accepted

        said: List[str] = []
        monkeypatch.setattr(export_manager.SpiceExportDialog, "exec", choose)
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *args, **kwargs: (str(path), "")))
        monkeypatch.setattr(QMessageBox, "information",
                            staticmethod(lambda _parent, _title, text: said.append(text)))
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: pytest.fail(text)))
        window.exports.spice()
        (text,) = said
        return text

    @pytest.mark.parametrize("kind", KINDS)
    def test_of_a_fresh_fit_and_of_the_model_on_the_plots(
            self, kind: str, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path, fits: Callable[[str, bool], ModelFitResult]) -> None:
        _show(window, _scan(screen_read=False))
        _in_the_dialog(monkeypatch, _fit(kind))
        window._show_model_dialog()
        for loaded in (False, True):
            path = tmp_path / f"tube_{loaded}.sub"
            told = self._export(window, monkeypatch, path, kind, loaded=loaded)
            assert ".SUBCKT" in path.read_text(encoding="utf-8")
            lines = told.splitlines()
            for line in fit_warning_lines(fits(kind, False).warnings):
                assert lines.count(line) == 1, (loaded, line)

    def test_of_a_clean_fit_nothing(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path, fits: Callable[[str, bool], ModelFitResult]) -> None:
        _show(window, _scan())
        told = self._export(window, monkeypatch, tmp_path / "tube.sub",
                            MODEL_TYPE_KOREN, loaded=False)
        missing = fit_warning_lines(fits(MODEL_TYPE_KOREN, False).warnings)
        assert missing and not any(line in told for line in missing)

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_file_itself_says_the_screen_is_not_fitted(
            self, kind: str, tmp_path: Path) -> None:
        """It outlives the message, and goes to others."""
        from lm19.spice_export import fit_and_export_spice
        heads = {}
        for screen_read in (False, True):
            path = tmp_path / f"{screen_read}.sub"
            fit_and_export_spice(str(path), TUBE, _scan(screen_read=screen_read),
                                 topology=TOPOLOGY_PENTODE, model_type=kind)
            heads[screen_read] = path.read_text(encoding="utf-8").split(".SUBCKT")[0]
        assert "not fitted" in heads[False] and "not fitted" not in heads[True]
        assert "(Ig2)" in heads[True] and "(Ig2)" not in heads[False]


# ── a fit there is none of ────────────────────────────────────────────

class TestAFitterThatGivesNoModel:

    @pytest.mark.parametrize("locale", available_locales())
    @pytest.mark.parametrize("kind", KINDS)
    def test_the_dialog_says_why_in_the_language_of_the_window(
            self, kind: str, locale: str, qapp) -> None:
        few = _scan()[-4:]
        with pytest.raises(ModelFitError) as failure:
            MODEL_REGISTRY[kind].fitter(few, TOPOLOGY_PENTODE)
        with locale_override(locale):
            dialog = ModelDialog(points=few, is_triode=False)
            _fit(kind)(dialog)
            words = t(f"model.err_{failure.value.code}", **failure.value.figures)
            assert dialog.fit_info.text() == words
        assert "%{" not in words and "model." not in words
        assert "4" in words, "how many points there were"
        if locale != "en":
            assert words != str(failure.value)

    def test_a_tube_the_model_is_not_for(self) -> None:
        with pytest.raises(ModelFitError) as failure:
            MODEL_REGISTRY[MODEL_TYPE_REEFMAN].fitter(_scan(), TOPOLOGY_TRIODE)
        words = t(f"model.err_{failure.value.code}", **failure.value.figures)
        assert words != f"model.err_{failure.value.code}"
