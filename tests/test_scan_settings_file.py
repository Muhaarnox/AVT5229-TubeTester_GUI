"""A scan settings file is taken whole or not at all.

The file was applied to the controls value by value: a value of the
wrong kind — a text where a voltage belongs, a list where a section
does — raised in the middle, the controls before it had taken the file,
the ones after it had not, and no message said so. The file is now
judged as a whole first; a file with a value that cannot be used is
refused with the names of those values, and no control is touched.

It holds everything a scan is set by, and what of it does not stand as it is
written - a field has its range and its step, a heater is of another tube - is
named with what stands and why: "4 of 4 sections applied" was said of 12.6 V
asked of a heater of 6.3.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import pytest
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QFileDialog, QGroupBox, QMessageBox, QRadioButton,
)

from i18n_setup import t
from lm19.config import find_lamp, load_lamps
from lm19.scan_settings import (
    ROOT_NAME, SETTINGS_SHAPE, absent_from, file_of, settings_problems, unknown_settings,
    values_of,
)
from tests._main_window import main_window, trigger_menu_action

NOT_A_NUMBER = float("nan")


def _leaves(shape: Dict, prefix: Tuple[str, ...] = ()) -> List[Tuple]:
    """Every value the shape names, as (path, kind)."""
    found: List[Tuple] = []
    for key, kind in shape.items():
        if isinstance(kind, dict):
            found += _leaves(kind, prefix + (key,))
        else:
            found.append((prefix + (key,), kind))
    return found


def _sections(shape: Dict, prefix: Tuple[str, ...] = ()) -> List[Tuple]:
    found: List[Tuple] = []
    for key, kind in shape.items():
        if isinstance(kind, dict):
            found.append(prefix + (key,))
            found += _sections(kind, prefix + (key,))
    return found


def _file_with(path: Tuple[str, ...], value: object) -> Dict:
    data: Dict = {}
    section = data
    for key in path[:-1]:
        section = section.setdefault(key, {})
    section[path[-1]] = value
    return data


# a value of each kind and values that are not of it
GOOD = {"number": 12.5, "flag": True, "text": "track", "level": "250"}
BAD = {"number": ["thick", None, True, [1], {"v": 1}, NOT_A_NUMBER,
                  float("inf")],
       "flag": [1, 0, "yes", None],
       "text": [5, None, ["EL84"]],
       "level": [None, True, ["250"], {"v": 250}, NOT_A_NUMBER]}
LEAVES = _leaves(SETTINGS_SHAPE)
SECTIONS = _sections(SETTINGS_SHAPE)


class TestTheShapeOfTheFile:

    def test_a_file_as_the_program_writes_it_has_no_problems(self) -> None:
        data: Dict = {}
        for path, kind in LEAVES:
            section = data
            for key in path[:-1]:
                section = section.setdefault(key, {})
            section[path[-1]] = GOOD[kind]
        assert settings_problems(data) == []

    def test_an_empty_file_has_no_problems(self) -> None:
        assert settings_problems({}) == []

    def test_a_whole_number_is_a_number(self) -> None:
        assert settings_problems(_file_with(("scan", "ua", "start"), 50)) == []

    @pytest.mark.parametrize("path, kind", LEAVES,
                             ids=[".".join(path) for path, _ in LEAVES])
    def test_every_value_is_judged_by_its_kind(
        self, path: Tuple[str, ...], kind: str,
    ) -> None:
        for value in BAD[kind]:
            assert settings_problems(_file_with(path, value)) == [
                ".".join(path)], (path, value)

    @pytest.mark.parametrize("path", SECTIONS,
                             ids=[".".join(path) for path in SECTIONS])
    def test_a_section_that_is_no_object_is_named(
        self, path: Tuple[str, ...],
    ) -> None:
        for value in ([], "plot", 3, None):
            assert settings_problems(_file_with(path, value)) == [
                ".".join(path)]

    @pytest.mark.parametrize("data", [[], "settings", 3, None])
    def test_a_file_that_is_no_object_is_named(self, data: object) -> None:
        assert settings_problems(data) == [ROOT_NAME]

    def test_every_problem_is_named_in_the_order_of_the_file(self) -> None:
        data = {"plot": [], "scan": {"ua": {"start": "x", "stop": 300},
                                     "uh": None},
                "preheat": {"enabled": "yes"}}
        assert settings_problems(data) == [
            "scan.ua.start", "scan.uh", "preheat.enabled", "plot"]

    def test_a_key_the_window_does_not_apply_is_not_judged(self) -> None:
        assert settings_problems(
            {"plot": {"line_width": "thick"}, "extra": [1, 2]}) == []

    @pytest.mark.parametrize("level", [250, 250.0, "250"])
    def test_a_level_is_a_number_or_the_text_of_one(self, level: object) -> None:
        assert settings_problems(_file_with(("plot", "ug2_calc"), level)) == []


class TestTheValuesOfAFile:

    def test_a_file_of_all_values_gives_them_back(self) -> None:
        values = {path: number for number, (path, _kind) in enumerate(LEAVES)}
        assert values_of(file_of(values)) == values
        assert unknown_settings(file_of(values)) == [] and absent_from(values) == []

    def test_a_file_that_lacks_a_value_is_not_made(self) -> None:
        values = {path: 1 for path, _kind in LEAVES[1:]}
        with pytest.raises(KeyError):
            file_of(values)

    def test_the_older_name_of_the_level(self) -> None:
        level = ("plot", "ug2_calc")
        assert values_of({"plot": {"ug2_slice": "200"}}) == {level: "200"}
        assert values_of({"plot": {"ug2_slice": "200", "ug2_calc": "250"}}) == {level: "250"}

    def test_a_slip_in_a_name_is_seen_at_any_depth(self) -> None:
        data = {"scna": {"ua": {}}, "scan": {"uhh": 6.3, "ua": {"strat": 10, "stop": 300}},
                "srk": {"zone": {"ug3": 1}}, "extra": 42}
        assert unknown_settings(data) == [
            "scna", "scan.uhh", "scan.ua.strat", "srk.zone.ug3", "extra"]

    def test_what_older_files_hold_is_no_slip(self) -> None:
        """The width of the lines lives with the look of the plots now; a key
        that begins with a dash is a remark."""
        assert unknown_settings({"_schema_version": 1, "_note": "for the bench", "plot": {
            "line_width": 2.0, "ug2_slice": "250", "ug2_calc": "250"}}) == []

    def test_what_a_file_does_not_have_is_named_by_section(self) -> None:
        every = {path for path, _kind in LEAVES}
        zone = {path for path in every if path[:2] == ("srk", "zone")}
        assert absent_from({}) == [("lamp_type",), ("scan",), ("srk",), ("preheat",), ("plot",)]
        assert absent_from(every - zone) == [("srk", "zone")]
        assert absent_from(every - {("scan", "ua", "step"), ("scan", "refine")}) == [
            ("scan", "ua", "step"), ("scan", "refine")]


# ── the window ──

def _saved(window, folder: Path, monkeypatch: pytest.MonkeyPatch) -> Dict:
    """What the window writes into a settings file as it stands: every
    value it takes from one (and the free-form ones)."""
    path = folder / f"saved_{len(list(folder.glob('saved_*.json')))}.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *args, **kwargs: (str(path), ""))
    window.settings_file.save()
    return json.loads(path.read_text(encoding="utf-8"))


def _at(data: Dict, path: Tuple[str, ...]) -> object:
    for key in path:
        data = data[key]
    return data


def _differing(got: Dict, wanted: Dict) -> List[str]:
    """The values of the shape that ``got`` holds otherwise than
    ``wanted``, by name."""
    out = []
    for path, kind in LEAVES:
        a, b = _at(got, path), _at(wanted, path)
        same = (abs(a - b) <= _SAME_NUMBER if kind == "number" else a == b)
        if not same:
            out.append(".".join(path))
    return out


def _twin_pentodes() -> Tuple[str, str]:
    """Two pentodes of the catalogue the window shows alike -- the same
    ranges and limits: a file moves from one to the other without its
    numbers meeting a range of another tube."""
    seen: Dict = {}
    for lamp in load_lamps():
        if lamp.is_triode:
            continue
        alike = (tuple(sorted((k, (r.min, r.max, r.step))
                              for k, r in lamp.ranges.items())),
                 tuple(sorted(lamp.limits.items())))
        if alike in seen:
            return seen[alike], lamp.tube_type
        seen[alike] = lamp.tube_type
    pytest.fail("the catalogue holds no two pentodes shown alike")


@pytest.fixture
def other_lamp(window) -> str:
    """The window at the first of two pentodes it shows alike; the other
    is the one a file moves it to."""
    first, other = _twin_pentodes()
    window.lamp_combo.setCurrentIndex(window.lamp_combo.findText(first))
    assert window.lamp_combo.currentText() == first
    return other


# how far each number of the file is moved from what stands in its
# control (the pentode of ``other_lamp``): a step the control takes,
# inside its range
NUMBER_MOVES = {
    ("srk", "zone", "ua_min"): -10.0, ("srk", "zone", "ua_max"): -5.0,
    ("srk", "zone", "ug1_min"): -0.6, ("srk", "zone", "ug1_max"): -0.2,
    ("srk", "zone", "ug2"): -20.0, ("srk", "repeats"): 4,
    ("scan", "ua", "start"): 10.0, ("scan", "ua", "stop"): -10.0,
    ("scan", "ua", "step"): 5.0,
    ("scan", "ug1", "start"): 1.0, ("scan", "ug1", "stop"): 1.0,
    ("scan", "ug1", "step"): 0.5,
    ("scan", "ug2", "start"): 10.0, ("scan", "ug2", "stop"): -10.0,
    ("scan", "ug2", "step"): 5.0,
    ("scan", "uh"): -0.3, ("scan", "ih"): 0.1,
    ("scan", "pa_over_pct"): 5.0, ("scan", "pig2_over_pct"): 5.0,
    ("scan", "ia_samples"): 2, ("scan", "ug2_offset"): 5.0,
    ("preheat", "warmup_s"): 7, ("plot", "ia_max"): 3.0,
}
# the words of each choice the file names
CHOICES = {("scan", "ug2_scan_mode"): ("track", "sweep"),
           ("plot", "ug2_mode"): ("series", "color")}
LAMP = ("lamp_type",)
LEVEL = ("plot", "ug2_calc")
# the levels of the screen the data on the plots have
LEVELS = ("200", "250")
_SAME_NUMBER = 1e-9


def _otherwise(*words: str, asked: str, stands: str, why: str) -> str:
    """The line of a value that does not stand as the file has it, called by
    the captions of the window with these keys."""
    what = " \u00b7 ".join(t(word).rstrip(": ") for word in words)
    return t("msg.Settings_otherwise_line", what=what, asked=asked, stands=stands, why=why)


def _load(window, data: object, path: Path,
          monkeypatch: pytest.MonkeyPatch) -> List[Tuple[str, str]]:
    """Load ``data`` as a settings file; the boxes shown, in order."""
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *args, **kwargs: (str(path), ""))
    shown: List[Tuple[str, str]] = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QMessageBox, kind,
            lambda parent, title, text, *a, _kind=kind, **k: shown.append(
                (_kind, text)))
    window.settings_file.load()
    return shown


def _a_file_that_moves_everything(now: Dict, other_lamp: str) -> Dict:
    """A good file whose every value differs from ``now`` -- what the
    window writes as it stands: every value of the shape of the file,
    moved by its kind."""
    data: Dict = {}
    for path, kind in LEAVES:
        value = _at(now, path)
        if kind == "flag":
            moved = not value
        elif kind == "number":
            moved = value + NUMBER_MOVES[path]
        elif path == LAMP:
            moved = other_lamp
        elif path == LEVEL:
            moved = next(level for level in LEVELS if level != value)
        else:
            moved = next(word for word in CHOICES[path] if word != value)
        section = data
        for key in path[:-1]:
            section = section.setdefault(key, {})
        section[path[-1]] = moved
    return data


# what the program writes into the file and no control shows
NO_SETTING = {("_schema_version",)}


def _written_leaves(data: Dict, prefix: Tuple[str, ...] = ()) -> set:
    found = set()
    for key, value in data.items():
        if isinstance(value, dict):
            found |= _written_leaves(value, prefix + (key,))
        else:
            found.add(prefix + (key,))
    return found


class TestTheShapeNamesWhatTheProgramWrites:

    def test_every_value_of_a_saved_file_is_judged(
        self, window, tmp_path, monkeypatch,
    ) -> None:
        path = tmp_path / "saved.json"
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *args, **kwargs: (str(path), ""))
        window.settings_file.save()
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert settings_problems(saved) == []
        assert _written_leaves(saved) - NO_SETTING == {
            path_ for path_, _ in LEAVES}


class TestTheWindowTakesTheFileWholeOrNotAtAll:

    @pytest.fixture
    def window(self, window) -> Any:
        """... with data of two levels of the screen on its plots."""
        window.ug2_calc_combo.addItems(LEVELS)
        return window

    def test_every_value_of_the_shape_is_moved_by_its_kind(self) -> None:
        assert set(NUMBER_MOVES) == {path for path, kind in LEAVES
                                     if kind == "number"}
        assert set(CHOICES) | {LAMP} == {path for path, kind in LEAVES
                                         if kind == "text"}
        assert [LEVEL] == [path for path, kind in LEAVES if kind == "level"]

    def test_a_key_it_does_not_know_is_named(
        self, window, other_lamp, tmp_path, monkeypatch, caplog,
    ) -> None:
        """A typo in a hand-edited file is said: the top-level keys the
        window does not read are named, and the rest is applied."""
        data = _a_file_that_moves_everything(
            _saved(window, tmp_path, monkeypatch), other_lamp)
        data["scan"]["uhh"] = 6.3
        data.update({"scna": {}, "Plot": {}, "extra_thing": 42})
        with caplog.at_level(logging.WARNING):
            (kind, told), = _load(window, data, tmp_path / "s.json", monkeypatch)
        said = [record.getMessage() for record in caplog.records
                if record.levelno >= logging.WARNING]
        unknown = ["scan.uhh", "scna", "Plot", "extra_thing"]
        assert any(str(unknown) in text for text in said)
        assert kind == "warning"
        assert t("msg.Settings_not_read", keys=", ".join(unknown)) in told
        assert _differing(_saved(window, tmp_path, monkeypatch), data) == []

    def test_a_good_file_moves_the_controls(
        self, window, other_lamp, tmp_path, monkeypatch,
    ) -> None:
        """Every value of the file is taken: the window writes back what
        it was given, and none of it stood there before."""
        before = _saved(window, tmp_path, monkeypatch)
        data = _a_file_that_moves_everything(before, other_lamp)
        assert len(_differing(before, data)) == len(LEAVES)
        shown = _load(window, data, tmp_path / "s.json", monkeypatch)
        assert shown == [("information", "\n\n".join(
            [t("msg.Settings_loaded", version=0), t("msg.Settings_as_in_the_file")]))]
        assert _differing(_saved(window, tmp_path, monkeypatch), data) == []

    def test_the_file_written_before_moves_them_back(
        self, window, other_lamp, tmp_path, monkeypatch,
    ) -> None:
        """Each flag and each choice is taken both ways, not only away from
        where the window happened to stand."""
        before = _saved(window, tmp_path, monkeypatch)
        _load(window, _a_file_that_moves_everything(before, other_lamp),
              tmp_path / "s.json", monkeypatch)
        _load(window, before, tmp_path / "s.json", monkeypatch)
        assert _differing(_saved(window, tmp_path, monkeypatch), before) == []

    @pytest.mark.parametrize("key", ["ug2_calc", "ug2_slice"])
    @pytest.mark.parametrize("level, stands", [("250", "250"), ("300", "200")],
                             ids=["in the data", "not in them"])
    def test_the_screen_level_of_the_calculations(
        self, window, tmp_path, monkeypatch, key: str, level: str, stands: str,
    ) -> None:
        """The level of the file is taken where the data hold it; a level
        they do not hold leaves the one that stands. An older file names
        it a slice."""
        (_kind, told), = _load(window, {"plot": {key: level}}, tmp_path / "s.json", monkeypatch)
        assert window.ug2_calc_combo.currentText() == stands
        line = _otherwise("common.Ug2", "plot.Ug2_calc", asked=level, stands=stands,
                          why=t("msg.Settings_why_level"))
        assert (line in told) is (level != stands)

    @pytest.mark.parametrize("path, bad", [
        (("plot",), []),
        (("plot", "ia_max"), "high"),
        (("scan", "ug2", "step"), None),
        (("preheat", "warmup_s"), "long"),
        (("scan",), "everything"),
    ])
    def test_one_bad_value_and_nothing_is_applied(
        self, window, other_lamp, tmp_path, monkeypatch, path: Tuple[str, ...], bad,
    ) -> None:
        before = _saved(window, tmp_path, monkeypatch)
        data = _a_file_that_moves_everything(before, other_lamp)
        section = data
        for key in path[:-1]:
            section = section.setdefault(key, {})
        section[path[-1]] = bad
        shown = _load(window, data, tmp_path / "s.json", monkeypatch)
        assert _saved(window, tmp_path, monkeypatch) == before
        assert shown == [("warning", t("msg.Settings_file_bad",
                                       keys=".".join(path)))]

    def test_every_bad_value_is_named_at_once(
        self, window, tmp_path, monkeypatch,
    ) -> None:
        data = {"scan": {"uh": "hot", "ih": []}, "plot": 5}
        shown = _load(window, data, tmp_path / "s.json", monkeypatch)
        assert shown == [("warning", t(
            "msg.Settings_file_bad", keys="scan.uh, scan.ih, plot"))]

    def test_a_file_that_is_a_list_is_refused(
        self, window, tmp_path, monkeypatch,
    ) -> None:
        before = _saved(window, tmp_path, monkeypatch)
        shown = _load(window, [1, 2], tmp_path / "s.json", monkeypatch)
        assert _saved(window, tmp_path, monkeypatch) == before
        assert shown == [("warning", t("msg.Settings_file_bad",
                                       keys=ROOT_NAME))]

    def test_a_file_that_is_no_json_is_told(
        self, window, tmp_path, monkeypatch,
    ) -> None:
        path = tmp_path / "s.json"
        shown = _load(window, {}, path, monkeypatch)
        shown.clear()
        path.write_text("{ not json", encoding="utf-8")
        window.settings_file.load()
        assert [kind for kind, _ in shown] == ["warning"]
        assert shown[0][1].startswith(
            t("msg.Failed_to_load", error="").strip())


class TestTheTubeOfAFile:
    """A file of "KT88-XX" was applied to the 6AC7 chosen at the moment, with
    "4 of 4 sections applied": 6.9 V in the field of a heater of 6.3, and up
    to 300 V for a screen of 150. So was one of "el34"."""

    CHOSEN, OTHER = "6AC7", "EL34"

    @pytest.fixture
    def asked(self, monkeypatch: pytest.MonkeyPatch) -> List[Tuple[str, object]]:
        """What was asked, with the answer that is meant without one."""
        questions: List[Tuple[str, object]] = []
        self.answer = QMessageBox.No
        monkeypatch.setattr(QMessageBox, "question", lambda _parent, _title, text, _buttons, default: (
            questions.append((text, default)), self.answer)[1])
        return questions

    @staticmethod
    def _file(tube: str) -> Dict:
        return {"lamp_type": tube, "scan": {"uh": 12.6, "ih": 0.9, "ug2": {
            "start": 200.0, "stop": 300.0, "step": 50.0}}, "preheat": {"warmup_s": 7}}

    @pytest.mark.parametrize("written", ["EL34", "el34", " El34 "])
    def test_is_found_under_whatever_case(
        self, window, tmp_path, monkeypatch, asked, written,
    ) -> None:
        window.lamp_combo.setCurrentText(self.CHOSEN)
        _load(window, self._file(written), tmp_path / "s.json", monkeypatch)
        assert asked == [] and window.lamp_combo.currentText() == self.OTHER
        assert window.ug2_stop.value() == 300.0 and window.preheat_seconds.value() == 7

    def test_that_the_list_does_not_have_is_asked_about(
        self, window, tmp_path, monkeypatch, asked,
    ) -> None:
        window.lamp_combo.setCurrentText(self.CHOSEN)
        before = _saved(window, tmp_path, monkeypatch)
        shown = _load(window, self._file("KT88-XX"), tmp_path / "s.json", monkeypatch)
        (text, meant), = asked
        assert "KT88-XX" in text and self.CHOSEN in text and meant == QMessageBox.No
        assert shown == [] and _saved(window, tmp_path, monkeypatch) == before

    def test_whose_ranges_are_wanted_keeps_its_heater_to_itself(
        self, window, tmp_path, monkeypatch, asked,
    ) -> None:
        window.lamp_combo.setCurrentText(self.CHOSEN)
        self.answer = QMessageBox.Yes
        before = _saved(window, tmp_path, monkeypatch)
        (kind, text), = _load(window, self._file("KT88-XX"), tmp_path / "s.json", monkeypatch)
        after = _saved(window, tmp_path, monkeypatch)
        assert after["scan"]["ug2"] == {"start": 200.0, "stop": 300.0, "step": 50.0}
        for part, key in (("scan", "uh"), ("scan", "ih"), ("preheat", "warmup_s")):
            assert after[part][key] == before[part][key], key
        assert window.lamp_combo.currentText() == self.CHOSEN
        # ... and says so, value by value
        assert kind == "warning"
        why = t("msg.Settings_why_heater", tube=self.CHOSEN)
        for words, (part, key), asked in (("common.Uh", ("scan", "uh"), "12.6"),
                                          ("common.Ih", ("scan", "ih"), "0.9"),
                                          ("heat.Warmup_s", ("preheat", "warmup_s"), "7")):
            assert _otherwise(words, asked=asked, stands=f"{before[part][key]:g}", why=why) in text

    @pytest.mark.parametrize("named", [None, "", "  "])
    def test_a_file_that_names_none_brings_no_heater(
        self, window, tmp_path, monkeypatch, asked, named,
    ) -> None:
        """Its ranges are for the one chosen; whose heater that is, nobody
        knows."""
        window.lamp_combo.setCurrentText(self.CHOSEN)
        before = _saved(window, tmp_path, monkeypatch)
        data = self._file("" if named is None else named)
        if named is None:
            del data["lamp_type"]
        _load(window, data, tmp_path / "s.json", monkeypatch)
        after = _saved(window, tmp_path, monkeypatch)
        assert asked == [] and after["scan"]["ug2"]["stop"] == 300.0
        for part, key in (("scan", "uh"), ("scan", "ih"), ("preheat", "warmup_s")):
            assert after[part][key] == before[part][key], key


class TestWhatDoesNotStandAsItIsWrittenIsNamed:
    """... with what was asked for, what stands and why."""

    TUBE = "6AC7"           # of 6.3 V, taken to 6.9 at the most

    @pytest.fixture
    def told(self, window, tmp_path, monkeypatch) -> Callable[[Dict], Tuple[str, str]]:
        """What is said when a file with this is loaded over the tube."""
        def told(data: Dict) -> Tuple[str, str]:
            (said,) = _load(window, {"lamp_type": self.TUBE, **data}, tmp_path / "s.json", monkeypatch)
            return said
        return told

    @staticmethod
    def _lines(text: str) -> List[str]:
        return next(part for part in text.split("\n\n") if "\n" in part).split("\n")[1:]

    def test_a_heater_beyond_what_the_tube_takes_stays_its_own(self, window, told) -> None:
        """Brought to the limit, 12.6 V asked of a heater of 6.3 put 6.9 on it."""
        lamp = find_lamp(window.lamps, self.TUBE)
        assert lamp.uh == 6.3 < window.uh_input.maximum() < 12.6
        kind, text = told({"scan": {"uh": 12.6, "ih": 0.4}})
        assert window.uh_input.value() == 6.3 and window.ih_input.value() == 0.4
        assert kind == "warning" and self._lines(text) == [_otherwise(
            "common.Uh", asked="12.6", stands="6.3", why=t(
                "msg.Settings_why_range", low="0", high=f"{window.uh_input.maximum():g}"))]
        assert t("msg.Settings_as_in_the_file") not in text

    def test_the_heater_of_the_tester_is_not_told(self, window, told, monkeypatch) -> None:
        """A file is no order to the instrument."""
        sent: List[Tuple] = []
        monkeypatch.setattr(type(window.conn_mgr), "is_connected", property(lambda _self: True))
        monkeypatch.setattr(type(window.conn_mgr), "client", property(
            lambda _self: sent.append("asked for") or None), raising=False)
        window.uh_input.valueChanged.connect(lambda value: sent.append(value))
        window.ih_input.valueChanged.connect(lambda value: sent.append(value))
        told({"scan": {"uh": 6.5, "ih": 0.3}})
        assert (window.uh_input.value(), window.ih_input.value()) == (6.5, 0.3)
        assert sent == []

    @pytest.mark.parametrize("data, words, asked, stands", [
        ({"scan": {"ua": {"stop": 900}}}, ("common.Ua", "scan.Max"), "900", "300"),
        ({"scan": {"ug1": {"start": -60}}}, ("common.Ug1", "scan.Min"), "-60", "-50"),
        ({"scan": {"ia_samples": 1000}}, ("action.Samples",), "1000", "10"),
        ({"srk": {"zone": {"ug1_max": 2.5}}}, ("zone.SRK_zone", "common.Ug1", "scan.Max"), "2.5", "0"),
        ({"preheat": {"warmup_s": 1e12}}, ("heat.Warmup_s",), "1e+12", None),
    ])
    def test_a_number_beyond_its_field(self, window, told, data, words, asked, stands) -> None:
        kind, text = told(data)
        (line,) = self._lines(text)
        assert kind == "warning"
        if stands is None:                  # of the tube: not brought to the limit
            stands = f"{find_lamp(window.lamps, self.TUBE).warmup_s}"
        head = _otherwise(*words, asked=asked, stands=stands, why="")
        assert line.startswith(head) and line != head

    @pytest.mark.parametrize("data, words, asked, stands, step", [
        ({"scan": {"ug1": {"step": 0.25}}}, ("common.Ug1", "scan.Step"), "0.25", "0.3", "0.1"),
        ({"srk": {"repeats": 3.7}}, ("zone.SRK_zone", "common.N"), "3.7", "3", "1"),
    ])
    def test_a_number_finer_than_its_field(self, told, data, words, asked, stands, step) -> None:
        _kind, text = told(data)
        (line,) = self._lines(text)
        assert line in {_otherwise(*words, asked=asked, stands=one, why=t(
            "msg.Settings_why_rounded", step=step)) for one in (stands, "0.2")}

    @pytest.mark.parametrize("data, words, asked, stands, choices", [
        ({"scan": {"ug2_scan_mode": "sideways"}}, ("scan.Ug2_mode",), "sideways", "sweep", "sweep, track"),
        ({"plot": {"ug2_mode": "rainbow"}}, ("plot.Plot_options", "plot.Ug2_mode"), "rainbow", "color",
         "series, color"),
    ])
    def test_a_word_that_is_no_choice(self, told, data, words, asked, stands, choices) -> None:
        """... put the screen into the mode of the other word, whatever it was."""
        _kind, text = told(data)
        assert self._lines(text) == [_otherwise(*words, asked=asked, stands=stands, why=t(
            "msg.Settings_why_word", words=choices))]

    def test_every_one_of_them(self, told) -> None:
        _kind, text = told({"scan": {"uh": 12.6, "ua": {"start": -5, "stop": 900}}})
        assert len(self._lines(text)) == 3

    def test_a_figure_of_the_field_reads_as_it_is_written(self, window, told) -> None:
        """6.4 is 6.3999999999999995 to the machine, and no slip of the user's."""
        window.uh_input.setValue(6.3)
        window.uh_input.stepUp()
        kind, text = told({"scan": {"uh": window.uh_input.value()}})
        assert (kind, window.uh_input.value()) == ("information", pytest.approx(6.4))

    def test_what_an_older_file_does_not_have_is_left_and_named(
            self, window, told, tmp_path, monkeypatch) -> None:
        window.lamp_combo.setCurrentText(self.TUBE)
        saved = _saved(window, tmp_path, monkeypatch)
        del saved["srk"], saved["scan"]["refine"], saved["lamp_type"]
        window.refine_cb.setChecked(True)
        window.srk_repeats.setValue(7)
        window.zone_ua_min.setValue(111.0)
        window.srk_sweep_cb.setChecked(True)
        kind, text = told(saved)
        assert kind == "information" and t("msg.Settings_as_in_the_file") in text
        assert t("msg.Settings_not_in_the_file", names=", ".join(
            [t("action.Refine"), t("zone.SRK_zone")])) in text
        assert window.refine_cb.isChecked() and window.srk_sweep_cb.isChecked()
        assert (window.srk_repeats.value(), window.zone_ua_min.value()) == (7, 111.0)

    def test_a_screen_that_follows_the_anode_has_its_fields(self, window, told) -> None:
        """The mode came from the file, and the fields stayed those of the
        other: the offset of the screen could not be typed."""
        told({"scan": {"ug2_scan_mode": "track", "ug2_offset": 12.0}})
        assert window.ug2_track_radio.isChecked() and window.ug2_offset.isEnabled()
        assert not window.ug2_start.isEnabled() and not window.zone_ug2.isEnabled()
        told({"scan": {"ug2_scan_mode": "sweep"}})
        assert window.ug2_start.isEnabled() and not window.ug2_offset.isEnabled()

    def test_a_file_saved_with_the_mark_of_an_editor(self, window, tmp_path, monkeypatch) -> None:
        path = tmp_path / "s.json"
        shown = _load(window, {}, path, monkeypatch)
        shown.clear()
        path.write_bytes(b"\xef\xbb\xbf" + b'{"scan": {"ia_samples": 7}}')
        window.settings_file.load()
        assert [kind for kind, _ in shown] == ["information"] and window.ia_samples_spin.value() == 7

    def test_a_level_the_program_chose_is_not_written(self, window, tmp_path, monkeypatch) -> None:
        """The list opens at the level nearest to the card: loaded into a
        window without data it was missed there every time."""
        from lm19.tube_sim import quick_pentode
        _model, points = quick_pentode("EL84")
        window.plot_mgr.points = [dict(point, series_id=0) for point in points]
        window.plot_mgr.refresh_ug2_combos(window.plot_mgr.points)
        put_there = window.ug2_calc_combo.currentText()
        assert put_there and _saved(window, tmp_path, monkeypatch)["plot"]["ug2_calc"] == ""
        window.ug2_calc_combo.addItem("300")
        window.ug2_calc_combo.setCurrentText("300")
        assert _saved(window, tmp_path, monkeypatch)["plot"]["ug2_calc"] == "300"


# The groups of the Measure tab that say nothing of how a scan is taken.
NOT_OF_THE_SCAN = {
    "conn.Connection": "the port",
    "lamp.Lamp": "which lamp it is: its type is in the file, the rest is of that one",
    "live.Live_parameters": "what the tester reads",
    "plot.Plot_options": "how the plots look",
}


class TestAFileIsTheWholeScan:
    """What was set for a scan in one window stands in another that has
    loaded the file: every control of the groups that set it, as they are
    found on the tab. "Refine", the zone of S/R/K, its repeats and "Sweep"
    were in no file, and "4 of 4 sections applied" was said."""

    @staticmethod
    def _controls(window: Any) -> Dict[str, Any]:
        """The controls of the scan by the names the window has for them."""
        names = {id(widget): name for name, widget in vars(window).items()}
        others = {t(key) for key in NOT_OF_THE_SCAN}
        found = {}
        for kind in (QAbstractSpinBox, QComboBox, QCheckBox, QRadioButton):
            for control in window.measure_tab.findChildren(kind):
                box = control.parentWidget()
                while box is not None and not isinstance(box, QGroupBox):
                    box = box.parentWidget()
                if box is None or window.amp_control_panel.isAncestorOf(control):
                    continue                # the axes of a map; a stage that is reckoned
                if box.title() not in others:
                    found[names[id(control)]] = control
        return found

    @staticmethod
    def _stands(control: Any) -> object:
        return (round(control.value(), 6) if isinstance(control, QAbstractSpinBox) else
                control.currentText() if isinstance(control, QComboBox) else control.isChecked())

    @classmethod
    def _set_otherwise(cls, control: Any) -> None:
        """... as a hand does: a step of the field, a click on the box."""
        before = cls._stands(control)
        if isinstance(control, QAbstractSpinBox):
            for step in (3, -3):
                if cls._stands(control) == before:
                    control.stepBy(step)
        elif not control.isChecked():
            control.setChecked(True)
        elif isinstance(control, QCheckBox):
            control.setChecked(False)
        # (a button of a choice that stands goes off with another one)

    def test_from_save_to_load_in_another_window(
            self, window, tmp_path, monkeypatch) -> None:
        path = tmp_path / "scan.json"
        for ask in ("getSaveFileName", "getOpenFileName"):
            monkeypatch.setattr(QFileDialog, ask, lambda *_a, **_k: (str(path), ""))
        shown: List[Tuple[str, str]] = []
        for kind in ("information", "warning"):
            monkeypatch.setattr(QMessageBox, kind, lambda _parent, _title, text, *_a, _kind=kind: (
                shown.append((_kind, text))))
        window.lamp_combo.setCurrentText("EL84")
        controls = self._controls(window)
        assert {"ua_start", "uh_input", "zone_ug2", "refine_cb"} <= set(controls)
        for control in controls.values():
            self._set_otherwise(control)
        wanted = {name: self._stands(control) for name, control in controls.items()}
        assert trigger_menu_action(window.menuBar(), t("menu.Save_scan_settings"))
        with main_window() as other:
            other.lamp_combo.setCurrentText("EL84")
            there = self._controls(other)
            differ = {name for name, control in there.items() if self._stands(control) != wanted[name]}
            assert differ == set(wanted), "a control that was not moved shows nothing"
            other.lamp_combo.setCurrentText("6AC7")
            assert trigger_menu_action(other.menuBar(), t("menu.Load_scan_settings"))
            assert other.lamp_combo.currentText() == "EL84"
            assert {name: self._stands(control) for name, control in there.items()} == wanted
        assert shown == [("information", "\n\n".join(
            [t("msg.Settings_loaded", version=1), t("msg.Settings_as_in_the_file")]))]

    def test_settings_that_were_not_saved_are_called_settings(
            self, window, tmp_path, monkeypatch) -> None:
        """("Failed to save measurement", it said.)"""
        def full(_path, _data) -> None:
            raise OSError("the disk is full")

        said: List[str] = []
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(tmp_path / "x.json"), ""))
        monkeypatch.setattr("app.scan_settings_file.write_json", full)
        monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text, *_a: said.append(text))
        assert trigger_menu_action(window.menuBar(), t("menu.Save_scan_settings"))
        assert said == [t("msg.Settings_not_saved", error="the disk is full")]

    def test_every_control_that_is_left_out_is_so_for_a_reason(self, window) -> None:
        """The groups that are named above are groups of the tab."""
        titles = {box.title() for box in window.measure_tab.findChildren(QGroupBox)}
        assert {t(key) for key in NOT_OF_THE_SCAN} <= titles
