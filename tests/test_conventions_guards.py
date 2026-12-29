"""Convention guards: colors, i18n, constants, type hints, Protocol,
tooltips, contract vocabularies.

Pins (discriminating-pin checklist):
- canonical colors — static pins on raw RGB
  in renderers, value identity, danger-fill derived from COLOR_LIMIT;
- LampPanel mode label via t() (per maintained locale + static);
- ra_range without magic numbers (static pin);
- annotation completeness: a count of missing hints per file;
- HealthConfig Protocol — AST typo pin in both directions;
- generic ratchet: every interactive ModelDialog widget
  carries a tooltip (catches future widgets added without one);
- colour ratchet: colour literals (hex, QColor(<numbers>), Qt named
  colours) live only in app/ui_theme.py and lm19/plot_style.py.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import io
import json
import re
import textwrap
from pathlib import Path
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, Iterator, List, Optional, Set, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from i18n_setup import available_locales
from tests import _source_cache, _vocabulary

pytestmark = [pytest.mark.timeout(_source_cache.SCAN_TIMEOUT_S)]


def _src(rel: str) -> str:
    return io.open(PROJECT_ROOT / rel, encoding="utf-8").read()


def _tree_of(code: "str | ast.AST") -> ast.AST:
    """A source is parsed; a tree, from the cache of the sources, is taken
    as it is."""
    return ast.parse(code) if isinstance(code, str) else code


# ═══════════════════════════════════════════════════════════════════
#  Colors
# ═══════════════════════════════════════════════════════════════════

class TestColorCanon:

    def test_color_ia_ig2_canonical_in_plot_style(self):
        from lm19 import plot_style as ps
        assert ps.COLOR_IA == ps.SERIES_PALETTE[1]
        assert ps.COLOR_IG2 == ps.SERIES_PALETTE[0]

    def test_ui_theme_reexports_not_redefines(self):
        from app import ui_theme
        from lm19 import plot_style as ps
        assert ui_theme.COLOR_IA == ps.COLOR_IA
        assert ui_theme.COLOR_IG2 == ps.COLOR_IG2
        # static: ui_theme must not carry its own hex literal
        src = _src("app/ui_theme.py")
        assert 'COLOR_IA = "#' not in src
        assert 'COLOR_IG2 = "#' not in src

    def test_danger_brush_derived_from_color_limit(self, qapp):
        import pyqtgraph as pg
        from app.plotting.overlays import _danger_brush
        from lm19.plot_style import COLOR_LIMIT, DANGER_FILL_ALPHA
        c = _danger_brush().color()
        ref = pg.mkColor(COLOR_LIMIT)
        assert (c.red(), c.green(), c.blue()) == (
            ref.red(), ref.green(), ref.blue())
        assert c.alpha() == DANGER_FILL_ALPHA

    def test_alpha_roles_not_swapped(self):
        """Call-site vs function: the helper pin
        proves the helper, not WHICH alpha each call site uses."""
        lines = _src("app/plotting/overlays.py").splitlines()
        marker = [l for l in lines
                  if "symbolBrush=pg.mkBrush(_load_line_tint(" in l]
        halo = [l for l in lines
                if "cross_pen = pg.mkPen(_load_line_tint(" in l]
        assert marker, "marker call site not found"
        assert halo, "halo call site not found"
        assert all("LOAD_LINE_MARKER_ALPHA" in l for l in marker)
        assert all("LOAD_LINE_HALO_ALPHA" in l for l in halo)

    def test_load_line_tint_helper(self, qapp):
        import pyqtgraph as pg
        from app.plotting.overlays import _load_line_tint
        from lm19.plot_style import COLOR_LOAD_LINE, LOAD_LINE_HALO_ALPHA
        c = _load_line_tint(LOAD_LINE_HALO_ALPHA)
        ref = pg.mkColor(COLOR_LOAD_LINE)
        assert (c.red(), c.green(), c.blue()) == (
            ref.red(), ref.green(), ref.blue())
        assert c.alpha() == LOAD_LINE_HALO_ALPHA


# ═══════════════════════════════════════════════════════════════════
#  Mode label via t()
# ═══════════════════════════════════════════════════════════════════

class TestLampModeLabelI18n:

    def _lamp(self, triode: bool):
        from lm19.config import LampConfig
        from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
        return LampConfig(
            tube_type="X", socket="B", anodes=1, warmup_s=120,
            topology=(TOPOLOGY_TRIODE if triode else TOPOLOGY_PENTODE),
            uh=6.3, ih=0.76, ug1=-7.0, ua=250.0, ia=48.0,
            ug2=(0.0 if triode else 250.0),
            ig2=(0.0 if triode else 5.0),
            s=5.0, r=10.0, k=50.0, ranges={}, limits={})

    def test_label_rendered_via_t(self, qapp):
        import i18n_setup
        from i18n_setup import t
        from app.lamp_panel import LampPanel
        panel = LampPanel()
        lamp = self._lamp(triode=False)
        panel.apply_lamp(lamp)
        pa = (lamp.ua * lamp.ia) / 1000.0
        pg2 = (lamp.ug2 * lamp.ig2) / 1000.0
        expected = t("lamp.Mode_line_pentode", heater=t("compare.Heater_Uh", value="6.3"),
                     ua=f"{lamp.ua:.0f}", ia=f"{lamp.ia:g}",
                     ug1=f"{lamp.ug1:g}", ug2=f"{lamp.ug2:.0f}",
                     pa=f"{pa:.2f}", pg2=f"{pg2:.2f}")
        assert panel.mode_label.text() == expected
        assert "%{" not in panel.mode_label.text(), "unfilled placeholder"

    def test_triode_label_rendered_via_t(self, qapp):
        """Twin pin: the pentode pin says nothing about the triode
        branch — a key swap there used to survive."""
        import i18n_setup
        from i18n_setup import t
        from app.lamp_panel import LampPanel
        panel = LampPanel()
        lamp = self._lamp(triode=True)
        panel.apply_lamp(lamp)
        pa = (lamp.ua * lamp.ia) / 1000.0
        expected = t("lamp.Mode_line_triode", heater=t("compare.Heater_Uh", value="6.3"),
                     ua=f"{lamp.ua:.0f}", ia=f"{lamp.ia:g}",
                     ug1=f"{lamp.ug1:g}", pa=f"{pa:.2f}")
        assert panel.mode_label.text() == expected
        assert "%{" not in panel.mode_label.text(), "unfilled placeholder"

    @pytest.mark.parametrize("triode", [True, False])
    @pytest.mark.parametrize("uh, ih, says", [(6.3, 0.0, "Uh 6.3V, Ua"), (0.0, 0.05, "Ih 0.05A, Ua")])
    def test_the_heater_is_the_one_the_card_gives(self, qapp, triode, uh, ih, says):
        """"Uh 6.3 V, Ih 0.0 A" of 52 cards out of 57: it read as a heater
        that draws nothing."""
        from dataclasses import replace

        from app.lamp_panel import LampPanel
        panel = LampPanel()
        import i18n_setup
        with i18n_setup.locale_override("en"):
            panel.apply_lamp(replace(self._lamp(triode=triode), uh=uh, ih=ih))
        assert panel.mode_label.text().startswith(says)

    @pytest.mark.parametrize("triode", [True, False])
    def test_a_small_tube_has_its_own_figures(self, qapp, triode):
        """An ECC83 stands at 1.2 mA and -1.35 V would be read as -1.4: in
        whole milliamperes and tenths of a volt the line was of another
        point than the card."""
        from dataclasses import replace

        from app.lamp_panel import LampPanel
        panel = LampPanel()
        panel.apply_lamp(replace(self._lamp(triode=triode), ia=1.2, ug1=-1.35))
        assert "Ia 1.2" in panel.mode_label.text()
        assert "Ug1 -1.35" in panel.mode_label.text()

    @pytest.mark.parametrize("triode", [True, False])
    @pytest.mark.parametrize("locale", available_locales())
    def test_line_is_one_line_of_values_without_a_caption(self, qapp,
                                                          locale, triode):
        """One line, values only, starting with the heater.

        Both branches, every locale — the quantity symbols (Uh/Ia/Pa) are
        physical notation and stay untranslated, so the same check holds
        everywhere. A caption in front would push the widest string in the
        panel further right for no information.
        """
        import i18n_setup
        from app.lamp_panel import LampPanel
        with i18n_setup.locale_override(locale):
            panel = LampPanel()
            panel.apply_lamp(self._lamp(triode=triode))
            text = panel.mode_label.text()
        assert text.startswith("Uh "), text
        assert "\n" not in text, text
        assert "%{" not in text, text
        for token in ("Ua ", "Ia ", "Ug1 ", "Pa "):
            assert token in text, (token, text)
        assert ("Ug2 " in text) is (not triode), text

    @pytest.mark.parametrize("locale", available_locales())
    def test_every_locale_shows_the_heater(self, locale):
        """Twin of the render pin at template level: a translation that
        dropped %{heater} would quietly hide the heater in that locale only."""
        data = json.loads(
            (PROJECT_ROOT / "locales" / f"{locale}.json")
            .read_text(encoding="utf-8"))
        for key in ("Mode_line_triode", "Mode_line_pentode"):
            tmpl = data["lamp"][key]
            assert tmpl.startswith("%{heater}, "), (locale, key)

    def test_line_starts_under_the_socket_letter(self, qapp):
        """Layout pin: the line is a full-width row of the panel, not a
        form row — indented into the form column it loses the socket
        column's width and wraps sooner."""
        from app.lamp_panel import LampPanel
        panel = LampPanel()
        panel.apply_lamp(self._lamp(triode=False))
        panel.resize(panel.sizeHint())
        panel.show()
        try:
            assert panel.mode_label.x() <= panel.socket_label.x()
            assert panel.mode_label.y() > panel.socket_label.y()
        finally:
            panel.close()


class TestLocalePlaceholderParity:
    """Keys existed in several locale files but the placeholder SETS
    were never compared — a %{...} dropped from a translation used to
    survive. Global ratchet: a %{...} set mismatch between the default
    locale and ANY other locale file fails the test — at every depth of
    the files, not in their sections alone. Keys missing from a
    translation are skipped — the default locale covers them at runtime
    by design."""

    @classmethod
    def _texts(cls, node: dict, prefix: str = "") -> dict:
        """Every text of a locale file by its dotted key."""
        found: dict = {}
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                found.update(cls._texts(value, path))
            elif isinstance(value, str):
                found[path] = value
        return found

    def test_the_texts_of_every_depth_are_found(self):
        nested = {"top": "a", "sec": {"key": "b", "deep": {"er": "c"}},
                  "number": 3}
        assert self._texts(nested) == {
            "top": "a", "sec.key": "b", "sec.deep.er": "c"}

    def test_all_keys_placeholder_parity(self):
        import re
        locales_dir = PROJECT_ROOT / "locales"
        en = json.loads((locales_dir / "en.json")
                        .read_text(encoding="utf-8"))
        others = sorted(p for p in locales_dir.glob("*.json")
                        if p.name != "en.json")
        assert others, "no translation files — pin would pass vacuously"
        ph = lambda s: frozenset(re.findall(r"%\{(\w+)\}", s))
        reference = self._texts(en)
        assert len(reference) > 1000, "the default locale was not read"
        mismatched = []
        for path in others:
            translated = self._texts(
                json.loads(path.read_text(encoding="utf-8")))
            for key, text in reference.items():
                other = translated.get(key)
                if other is not None and ph(text) != ph(other):
                    mismatched.append(f"{path.stem}: {key}")
        assert mismatched == [], (
            "placeholder sets differ from the default locale: "
            f"{mismatched}")


class TestACountGoesAfterItsNoun:
    """A noun after a number has three forms in Russian and in Polish, and a
    text has one: that of five stood after 63 as well. Where the number is a
    count that varies, it goes after the noun: "points: 63"."""

    LOCALES = ("ru", "pl")
    COUNTS = ("count", "dead", "files", "items", "n", "n_pareto", "n_samples", "n_total", "n_valid",
              "points", "removed", "rows", "cols", "skipped", "total")
    # after "of" the form is one for nearly every number; a word cut short has one
    OF_RU, OF_PL = "\u0438\u0437 ", "z "
    CUT_SHORT = ("\u0442\u0447\u043a", "pkt", "pts")
    WRONG = re.compile(rf"(?<!{OF_RU})(?<!{OF_PL})(?<!/)%\{{(?:{'|'.join(COUNTS)})\}}"
                       rf"[ \u00a0](?!{'|'.join(CUT_SHORT)})[^\W\d_]{{3,}}")
    # the number stands for one the program does not change, or the case of the
    # noun is one with a single plural
    ONE_FORM = frozenset({"amp.imd_by_curves", "amp.imd_na_imd_few_levels", "amp.imd_na_imd_few_levels_held",
                          "report.Cert_common_points"})

    @pytest.mark.parametrize("locale", LOCALES)
    def test_in_every_text(self, locale: str) -> None:
        texts = TestLocalePlaceholderParity._texts(json.loads(
            (PROJECT_ROOT / "locales" / f"{locale}.json").read_text(encoding="utf-8")))
        found = {key: text for key, text in texts.items() if self.WRONG.search(text)}
        assert {key: text for key, text in found.items() if key not in self.ONE_FORM} == {}

    @pytest.mark.parametrize("text, wrong", [
        ("Zebrano %{count} punktow", True), ("\u0438 %{n} \u0442\u043e\u0447\u0435\u043a", True),
        ("Zebrane punkty: %{count}", False), ("%{n} z %{total} punktow", False),
        ("%{n} \u0438\u0437 %{total} \u0442\u043e\u0447\u0435\u043a", False), ("do %{points} pkt", False)])
    def test_one_that_does_not_is_seen(self, text: str, wrong: bool) -> None:
        assert bool(self.WRONG.search(text)) is wrong


class TestEveryPlaceholderIsFilled:
    """The text a call names exists in the default locale, and a
    placeholder added to a text is given a value by every call of it: one
    call that was not printed "THD=0.69%%{hd2_only}" in the results and the
    reports of every push-pull stage. The parity of the translations says
    nothing of either — they all lack a key alike and all have the
    placeholder."""

    # the names the translator goes by in the code
    _TRANSLATORS = frozenset({"t", "tr"})

    @classmethod
    def _unfilled(cls, source: "str | ast.AST", texts: dict) -> tuple:
        """How many calls with a literal key were looked at, and the ones
        that leave a placeholder (``**values`` are not told here)."""
        looked, found = 0, []
        for node in ast.walk(_tree_of(source)):
            if not (isinstance(node, ast.Call) and node.args
                    and isinstance(node.args[0], ast.Constant)):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            text = texts.get(node.args[0].value) if name in cls._TRANSLATORS else None
            given = {word.arg for word in node.keywords}
            if text is None or None in given:
                continue
            looked += 1
            left = set(re.findall(r"%\{(\w+)\}", text)) - given
            if left:
                found.append(f"{node.lineno}: {node.args[0].value} {sorted(left)}")
        return looked, found

    @staticmethod
    def _texts() -> dict:
        en = json.loads((PROJECT_ROOT / "locales" / "en.json").read_text(encoding="utf-8"))
        return TestLocalePlaceholderParity._texts(en)

    @classmethod
    def _not_shown(cls, source: "str | ast.AST", texts: dict) -> list:
        """The calls that give a text a value it has no place for: the
        figure was meant to be read and is not."""
        found = []
        for node in ast.walk(_tree_of(source)):
            if not (isinstance(node, ast.Call) and node.args
                    and isinstance(node.args[0], ast.Constant)):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            text = texts.get(node.args[0].value) if name in cls._TRANSLATORS else None
            if text is None:
                continue
            lost = ({word.arg for word in node.keywords if word.arg}
                    - set(re.findall(r"%\{(\w+)\}", text)))
            if lost:
                found.append(f"{node.lineno}: {node.args[0].value} {sorted(lost)}")
        return found

    def test_by_every_call(self) -> None:
        texts, looked, found = self._texts(), 0, []
        for rel in _source_cache.files("app", "lm19"):
            count, left = self._unfilled(_source_cache.tree(rel), texts)
            looked += count
            found += [f"{rel}:{one}" for one in left]
        assert looked > 1000, "the calls were not found"
        assert found == []

    def test_every_value_given_is_shown(self) -> None:
        texts = self._texts()
        assert [f"{rel}:{one}" for rel in _source_cache.files("app", "lm19")
                for one in self._not_shown(_source_cache.tree(rel), texts)] == []

    def test_the_guard_sees_a_value_that_is_not_shown(self) -> None:
        texts = {"a.b": "%{x}", "a.c": "plain"}
        assert self._not_shown("t('a.b', x=1, y=2)\ntr('a.c', z=1)", texts) == [
            "1: a.b ['y']", "2: a.c ['z']"]
        assert self._not_shown("t('a.b', x=1); t('a.b', **v); other('a.c', z=1)",
                               texts) == []

    def test_the_guard_sees_one_left(self) -> None:
        texts = {"a.b": "%{x} of %{y}", "a.c": "plain"}
        assert self._unfilled("t('a.b', x=1)", texts) == (1, ["1: a.b ['y']"])
        assert self._unfilled("self.tr('a.b', y=1)", texts) == (1, ["1: a.b ['x']"])
        assert self._unfilled("t('a.b', x=1, y=2); t('a.c')", texts) == (2, [])
        # what cannot be told from the call is left alone
        assert self._unfilled("t('a.b', **values); t(key); other('a.b')", texts) == (0, [])

    # A key the default locale does not hold is shown as the key itself:
    # the user reads "amp.ul_steps_tip" where a sentence should stand, and
    # the parity of the locales cannot tell -- they all lack it alike.

    @classmethod
    def _missing(cls, source: "str | ast.AST", texts: dict) -> tuple:
        """How many calls with a literal key were looked at, and the keys
        among them the default locale does not hold."""
        looked, missing = 0, []
        for node in ast.walk(_tree_of(source)):
            if not (isinstance(node, ast.Call) and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name not in cls._TRANSLATORS:
                continue
            looked += 1
            if node.args[0].value not in texts:
                missing.append(f"{node.lineno}: {node.args[0].value}")
        return looked, missing

    def test_every_literal_key_is_in_the_default_locale(self) -> None:
        texts, looked, found = self._texts(), 0, []
        for rel in _source_cache.files("app", "lm19", "tools"):
            count, missing = self._missing(_source_cache.tree(rel), texts)
            looked += count
            found += [f"{rel}:{one}" for one in missing]
        assert looked > 2000, "the calls were not found"
        assert found == []

    def test_the_guard_sees_a_key_that_is_not_there(self) -> None:
        texts = {"a.b": "plain"}
        assert self._missing("t('a.b'); t('a.c'); self.tr('a.d')", texts) == (
            3, ["1: a.c", "1: a.d"])
        # a key made at run time is not told here
        assert self._missing("t(key); t(f'a.{x}'); other('a.c')", texts) == (0, [])

    # A key is as often handed on -- to a factory of widgets, through a
    # table of labels, as what a function answers -- as given to the
    # translator. Any string shaped like a key names a text; one that ends in
    # "_" is the start of a key made at run time, and some text begins so.
    # "scan.json" is the name of a file.

    @staticmethod
    def _shaped(source: "str | ast.AST", texts: dict) -> tuple:
        """How many strings shaped "section.Key" were looked at, and those
        that name no text."""
        sections = {key.split(".", 1)[0] for key in texts}
        looked, missing = 0, []
        for node in ast.walk(_tree_of(source)):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and re.fullmatch(r"[a-z_]+(?:\.\w+)+", node.value)):
                continue
            key = node.value
            if key.split(".", 1)[0] not in sections or key.endswith(".json"):
                continue
            looked += 1
            if not (any(text.startswith(key) for text in texts)
                    if key.endswith("_") else key in texts):
                missing.append((node.lineno, key))
        return looked, [f"{line}: {key}" for line, key in sorted(missing)]

    def test_every_string_shaped_like_a_key_names_a_text(self) -> None:
        texts, looked, found = self._texts(), 0, []
        for rel in _source_cache.files("app", "lm19"):
            count, missing = self._shaped(_source_cache.tree(rel), texts)
            looked += count
            found += [f"{rel}:{one}" for one in missing]
        assert looked > 3000, "the strings were not found"
        assert found == []

    def test_the_guard_sees_a_key_handed_on(self) -> None:
        texts = {"tip.Copy": "x", "amp.warn_dry": "y"}
        source = ("make(tooltip_key='tip.Copy')\nmake(tooltip_key='tip.Copi')\n"
                  "LABELS = {1: 'amp.gone'}\nkey = f'amp.warn_{code}'\n"
                  "key = f'amp.wrn_{code}'")
        assert self._shaped(source, texts) == (
            5, ["2: tip.Copi", "3: amp.gone", "5: amp.wrn_"])
        # another section, a file, a sentence
        assert self._shaped("a = 'numpy.array'; b = 'amp.json'; c = 'amp. No'",
                            texts) == (0, [])


class TestLocaleKeysResolvable:
    """The t() resolver splits the lookup key on dots and walks NESTED
    dicts — a literal key name containing a dot (e.g. a top-level
    "msg.Settings_loaded" instead of "Settings_loaded" inside the "msg"
    section) is unreachable by construction: t() shows the raw key in
    the UI while every set-based locale check (key parity, flatten
    comparisons) sees the flattened path as present. The placeholder
    pin above skips non-dict top-level values, so nothing else catches
    this shape."""

    def test_no_dotted_key_names_in_any_locale(self):
        offenders = []
        for path in sorted((PROJECT_ROOT / "locales").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))

            def walk(node, crumb):
                for k, v in node.items():
                    if "." in k:
                        offenders.append(f"{path.stem}: {crumb}{k}")
                    if isinstance(v, dict):
                        walk(v, f"{crumb}{k}/")

            walk(data, "")
        assert offenders == [], (
            "locale key NAMES must not contain dots — t() resolves "
            "dots as nesting, these keys are unreachable: "
            f"{offenders}")


# ═══════════════════════════════════════════════════════════════════
#  ra_range without magic (static pin)
# ═══════════════════════════════════════════════════════════════════

class TestAWidgetSpeaksTheLanguageOfTheUser:
    """A text written into a widget by hand stays English in every other
    language: the SPICE dialog had a "Push-Pull" among the words of it."""

    _GIVE_A_TEXT = frozenset({
        "QLabel", "QPushButton", "QToolButton", "QCheckBox", "QRadioButton", "QGroupBox", "QAction",
        "QTableWidgetItem", "TextItem", "InfiniteLine", "PlotWidget", "setText", "setTitle", "setToolTip",
        "setWindowTitle", "setPlaceholderText", "setSuffix", "setPrefix", "setSpecialValueText",
        "setHorizontalHeaderLabels", "setHeaderLabels", "setLabel", "setInformativeText", "addItem", "addItems",
        "insertItem", "addTab", "addRow", "addMenu", "addAction", "addButton", "plot"})
    _BOXES = frozenset({"information", "warning", "critical", "question"})      # of a QMessageBox, not of a log
    _TEXT_KEYWORDS = frozenset({"title", "text", "name", "label", "suffix", "placeholder"})
    # more letters than a quantity or a unit has
    _A_WORD = re.compile(r"[A-Za-z]{4,}|[A-Z][a-z]{2,}")
    _NOT_FOR_A_TRANSLATOR = {
        "left": "an axis of the plot library", "bottom": "an axis of the plot library",
        "max Pout ": "a term"}

    @classmethod
    def _written(cls, tree: ast.AST) -> List[Tuple[int, str]]:
        found = []
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call):
                continue
            of, name = getattr(getattr(call.func, "value", None), "id", ""), _vocabulary.called(call)
            if name not in (cls._BOXES if of == "QMessageBox" else cls._GIVE_A_TEXT):
                continue
            given = [*call.args, *(word.value for word in call.keywords if word.arg in cls._TEXT_KEYWORDS)]
            for text in given + [part for one in given if isinstance(one, (ast.List, ast.Tuple)) for part in one.elts]:
                pieces = text.values if isinstance(text, ast.JoinedStr) else [text]
                found += [(call.lineno, piece.value) for piece in pieces
                          if isinstance(piece, ast.Constant) and isinstance(piece.value, str)
                          and cls._A_WORD.search(piece.value)]
        return found

    def test_no_text_of_a_widget_is_written_past_t(self) -> None:
        found = {(rel, line, text) for rel in _source_cache.files("app")
                 for line, text in self._written(_source_cache.tree(rel))}
        told = sorted(f"{rel}:{line}: {text!r}" for rel, line, text in found
                      if text not in self._NOT_FOR_A_TRANSLATOR)
        assert not told, "give the text a key in the locales:\n" + "\n".join(told)
        assert set(self._NOT_FOR_A_TRANSLATOR) == {text for _rel, _line, text in found}, "strike it off the list"

    @pytest.mark.parametrize("code, seen", [
        ("QLabel('Tube B:')", True), ("combo.addItem('Push-Pull', KIND)", True),
        ("box.setText(f'Saved {count}')", True), ("table.setHorizontalHeaderLabels(['Lamp', x])", True),
        ("QMessageBox.warning(self, t('msg.Load'), 'Not saved')", True), ("log.warning('Not saved')", False),
        ("QLabel(t('msg.Source'))", False), ("QLabel('Ug1 (V)')", False)])
    def test_one_that_is_is_seen(self, code: str, seen: bool) -> None:
        assert bool(self._written(ast.parse(code))) is seen


class TestRaRangeNoMagic:

    def test_behavior_matches_documented_formula(self, qapp):
        """Numbers here are independent of the constants (catch drift)."""
        from app.amp_control_panel import AmpControlPanel
        panel = AmpControlPanel()
        panel.ra_spin.setValue(20.0)
        assert panel.optimizer_constraints().ra_range == (0.5, 100.0)
        panel.ra_spin.setValue(2.0)
        assert panel.optimizer_constraints().ra_range == (0.5, 50.0)
        panel.close()


# ═══════════════════════════════════════════════════════════════════
#  Type hints: every parameter and every result
# ═══════════════════════════════════════════════════════════════════

class TestTypeHintRatchets:
    """Every function of the program says the types of its parameters and of
    its result: ``self`` and ``cls`` aside, ``*args`` and ``**kwargs``
    included, ``__init__`` with ``-> None``. The functions written before
    the guard are counted file by file; a count may only go down, and a
    file without a count -- every new one -- is held to zero."""

    _SCANNED = ("lm19", "app")

    @staticmethod
    def _unannotated(tree: ast.AST) -> List[str]:
        """The functions of a tree a hint is missing from."""
        found = []
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            params = args.posonlyargs + args.args + args.kwonlyargs
            if params and params[0].arg in ("self", "cls"):
                params = params[1:]
            params += [p for p in (args.vararg, args.kwarg) if p is not None]
            missing = [p.arg for p in params if p.annotation is None]
            if missing or node.returns is None:
                result = " and the result" if node.returns is None else ""
                found.append(f"{node.lineno}: {node.name}({', '.join(missing)}){result}")
        return found

    def test_a_count_only_goes_down(self) -> None:
        found = {rel: places for rel in _source_cache.files(*self._SCANNED)
                 if (places := self._unannotated(_source_cache.tree(rel)))}
        grew = [f"{rel}:{place}" for rel, places in found.items()
                if len(places) > self._COUNTS.get(rel, 0) for place in places]
        assert not grew, "type hints missing:\n" + "\n".join(grew)
        stale = {rel: (len(found.get(rel, [])), count)
                 for rel, count in self._COUNTS.items()
                 if len(found.get(rel, [])) < count}
        assert not stale, (
            f"lower these counts to what is found (strike a file at zero): {stale}")

    @pytest.mark.parametrize("source", [
        "def f(x) -> int:\n    return x",
        "def f(x: int):\n    return x",
        "class C:\n    def __init__(self, x: int):\n        self.x = x",
        "def f(*args, **kwargs) -> None:\n    pass",
        "def f(x: int, *, y) -> None:\n    pass",
        "async def f(x) -> None:\n    pass",
        "def outer() -> None:\n    def inner(x) -> None:\n        pass",
    ])
    def test_a_missing_hint_is_found(self, source: str) -> None:
        assert self._unannotated(ast.parse(source))

    @pytest.mark.parametrize("source", [
        "def f(x: int) -> int:\n    return x",
        "class C:\n    def m(self, x: int) -> None:\n        pass",
        "class C:\n    @classmethod\n    def m(cls) -> None:\n        pass",
        "def f(*args: int, **kwargs: str) -> None:\n    pass",
        "f = lambda x: x",
    ])
    def test_a_full_set_is_not_found(self, source: str) -> None:
        assert self._unannotated(ast.parse(source)) == []

    # What the functions written before the guard still miss, file by file.
    _COUNTS: Dict[str, int] = {
    }


# ═══════════════════════════════════════════════════════════════════
#  HealthConfig Protocol — AST typo pin
# ═══════════════════════════════════════════════════════════════════

class TestHealthConfigProtocol:

    def _cfg_uses(self):
        """What the modules of Health ask of ``cfg``, their own or that of a
        test under way (``run.cfg``)."""
        trees = [_source_cache.tree(rel) for rel in _source_cache.files("lm19")
                 if rel.startswith("lm19/health")]
        used = set()
        for tree in trees:
            for node in ast.walk(tree):
                if (isinstance(node, ast.Attribute)
                        and "cfg" == getattr(node.value, "id", getattr(node.value, "attr", ""))):
                    used.add(node.attr)
        return used, trees

    def test_every_cfg_attr_declared_in_protocol(self):
        """A typo in ``cfg.<attr>`` (or a new attribute without a
        declaration) fails CI — what the bare parameter used to mask."""
        from lm19.health import HealthConfig
        used, _ = self._cfg_uses()
        declared = set(HealthConfig.__annotations__)
        missing = sorted(used - declared)
        assert missing == [], f"cfg attrs not in HealthConfig: {missing}"

    def test_protocol_subset_of_app_config(self):
        from lm19.health import HealthConfig
        from lm19.app_config import AppConfig
        fields = {f.name for f in dataclasses.fields(AppConfig)}
        extra = sorted(set(HealthConfig.__annotations__) - fields)
        assert extra == [], f"HealthConfig attrs not in AppConfig: {extra}"

    def test_protocol_types_match_app_config(self):
        """Names were compared but TYPES were not
        (health_ua_retries: str used to survive)."""
        import typing
        from lm19.health import HealthConfig
        from lm19.app_config import AppConfig
        proto = typing.get_type_hints(HealthConfig)
        app = typing.get_type_hints(AppConfig)
        mismatched = sorted(
            n for n, t_ in proto.items() if app.get(n) is not t_)
        assert mismatched == [], f"type drift vs AppConfig: {mismatched}"

    def test_all_cfg_params_annotated(self):
        _, trees = self._cfg_uses()
        bare = []
        for node in (node for tree in trees for node in ast.walk(tree)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in node.args.args:
                    if a.arg == "cfg" and a.annotation is None:
                        bare.append(node.name)
        assert bare == [], f"defs with unannotated cfg: {bare}"


# ═══════════════════════════════════════════════════════════════════
#  Generic ModelDialog tooltip ratchet
# ═══════════════════════════════════════════════════════════════════

class TestModelDialogTooltips:

    def _points(self, pentode: bool):
        pts = []
        for ug1 in (-8.0, -6.0, -4.0):
            for ua in (100.0, 200.0, 300.0):
                p = {"ua": ua, "ug1": ug1, "ia": 10.0 + ua / 50.0}
                if pentode:
                    p["ug2"] = 250.0
                pts.append(p)
        return pts

    @pytest.mark.parametrize("triode, screen_tracks_the_anode",
                             [(False, False), (False, True), (True, False)])
    def test_every_interactive_widget_has_tooltip(
            self, qapp, triode: bool, screen_tracks_the_anode: bool):
        from app.model_dialog import ModelDialog
        from tests._ui_probe import interactive_children, tooltip_complaints
        kw = dict(points=self._points(not triode), is_triode=triode)
        if screen_tracks_the_anode:
            kw["scan_settings"] = {"ug2_track_ua": True}
        dialog = ModelDialog(**kw)
        walked = len(interactive_children(dialog))
        complaints = tooltip_complaints(
            dialog, key_prefixes=("model.", "tip.", "amp.", "scan.", "health."))
        dialog.close()
        assert walked > 10, "the dialog was not walked"
        assert complaints == []

# ═══════════════════════════════════════════════════════════════════
#  Contract vocabularies (no-magic-strings rule)
# ═══════════════════════════════════════════════════════════════════

class TestContractVocabularies:
    """A word of a vocabulary is written once: where its constant is defined.

    One module writes the word and another compares with it; spelled by
    hand, a slip of either leads into another branch without a sound, and
    whoever looks for the users of the constant does not find that place.
    The vocabularies are the registries of the program, found without a list
    by ``tests/_vocabulary.py``, which also says what counts as writing a
    word: a registry added later is guarded from its first line.

    Not guarded, each for its reason: the collections that are no
    vocabulary (``NOT_VOCABULARY``), and the words of a vocabulary the
    program or its tests write in another meaning (``LEFT_OUT``) -- guarded,
    they would bark at code about something else.
    ``test_words_have_one_home.py`` still holds those module by module, and
    ``test_tube_vocabulary.py`` the short codes of the tube reference in its
    own files.

    The program carries no debt. The tests and the tools carry a count per
    file that may only go down; a file without a count -- every new one --
    is held to zero.
    """

    _SCANNED = ("lm19", "app", "tests", "tools")
    _NOT_SCANNED = "tests/spice_test_data/"
    # A kwarg, a field or a default named after a vocabulary takes its
    # constant: any string there is a slip, also one no vocabulary knows.
    _NAMED_AFTER_A_VOCABULARY = frozenset({
        "hd_method", "circuit", "topology", "ug2_mode", "model_type"})
    # A circuit misspelt; it lived in three tests by the default branch.
    _MISSPELT_CIRCUIT = "resistive"

    _SECTIONS = ("the names of the parts of a report, each defined in its "
                 "entry: the dialog, the configuration and the rendering "
                 "read them from there")
    _KEYS = "keys of a point, a mode, a record or a table"
    _CONFIG_KEYS = "the keys a configuration file must hold"
    _CHANNELS = ("the channels of the tester and the fields of what it reports: "
                 "TestTheNamesOfTheTesterHaveOneHome holds them")
    _QUANTITIES = ("what a plot or a matrix shows: the same letters are labels "
                   "and keys all over the program, and no guard holds them; the "
                   "list the user picks from is the registry itself")
    _TEXT_KEYS = "keys of texts in the locales"
    _LOOKS = "colours, signs, and names the plotting library knows"
    NOT_VOCABULARY: Dict[str, str] = {
        "app.report_sections.AMP_SECTION_IDS": _SECTIONS,
        "app.report_sections.COMPARISON_SECTION_IDS": _SECTIONS,
        "app.report_sections.CERT_SECTION_IDS": _SECTIONS,
        "app.report_sections.BRIEF_SECTION_IDS": _SECTIONS,
        "app.report_sections.SECTION_IDS": _SECTIONS,
        "app.tube_browser.MODE_COLUMNS": _KEYS,
        "app.tube_browser.SRK_COLUMNS": _KEYS,
        "lm19.amplifier.stage_points.COUPLED_POINT_KEYS": _KEYS,
        "lm19.amplifier.sweeps.ANODES_OF_A_PAIR": _KEYS,
        "lm19.amplifier.sweeps.SCREENS_OF_A_PAIR": _KEYS,
        "lm19.config.NOMINAL_KEYS": _KEYS,
        "lm19.csv_export.SERIES_COLUMNS": _KEYS,
        "lm19.csv_import.VALID_KEYS": _KEYS,
        "lm19.health_index.INDEX_COMPONENTS": _KEYS,
        "lm19.health_refs.REFERENCE_POINT_KEYS": _KEYS,
        "lm19.measurements.POINT_REQUIRED_KEYS": _KEYS,
        "lm19.scan.exceptions.PROTECTION_KINDS": _KEYS,
        "lm19.tube_catalog.MODE_FIELDS": _KEYS,
        "lm19.match_records.METRIC_KEYS": _KEYS,
        "lm19.tube_reference.TABLE_FIELDS": _KEYS,
        "lm19.app_config.HEALTH_REQUIRED_KEYS": _CONFIG_KEYS,
        "lm19.app_config.SCAN_REQUIRED_KEYS": _CONFIG_KEYS,
        "lm19.app_config.SRK_REQUIRED_KEYS": _CONFIG_KEYS,
        "lm19.calibration.ALL_READ_CHANNELS": _CHANNELS,
        "lm19.calibration.ALL_SET_CHANNELS": _CHANNELS,
        "lm19.calibration.IA_RANGE_CHANNELS": _CHANNELS,
        "lm19.curve_data.CURVE_ARGUMENTS": _CHANNELS,
        "lm19.curve_data.CURVE_QUANTITIES": _QUANTITIES,
        "lm19.curve_data.CURVE_READ_OFF_POINTS": _QUANTITIES,
        "lm19.csv_export.MATRIX_QUANTITIES": _QUANTITIES,
        "lm19.protocol.READ_PARAMS": _CHANNELS,
        "lm19.protocol.SET_PARAMS": _CHANNELS,
        "lm19.protocol.SNAPSHOT_FIELDS": _CHANNELS,
        "lm19.safe_reset.ALL_OUTPUTS": _CHANNELS,
        "lm19.safe_reset.FEEDING_OUTPUTS": _CHANNELS,
        "lm19.safe_reset.HEATER_OUTPUTS": _CHANNELS,
        "lm19.safe_reset.HV_OUTPUTS": _CHANNELS,
        "lm19.safe_reset.VOLTAGES_ON_THE_TUBE": _CHANNELS,
        "lm19.simulator.device.HEATER_CHANNELS": _CHANNELS,
        "lm19.simulator.device.MEASURED_CHANNELS": _CHANNELS,
        "lm19.simulator.device.READ_ERROR_SLOTS": _CHANNELS,
        "lm19.simulator.device.SETPOINT_CHANNELS": _CHANNELS,
        "lm19.simulator.protocol_sim.SNAPSHOT_ORDER": _CHANNELS,
        "app.tube_card_overlay.READING_COLUMNS": _TEXT_KEYS,
        "app.plot_style_dialog.OVERLAY_PEN_GLYPHS": _LOOKS,
        "app.tube_compare.BASE_BADGE": _LOOKS,
        "lm19.plot_style.COLOR_MAPS": _LOOKS,
        "lm19.plot_style.REFERENCE_LEVEL_COLORS": _LOOKS,
        "lm19.plot_style.SERIES_MARKERS": _LOOKS,
        "lm19.plot_style.SERIES_PALETTE": _LOOKS,
        "lm19.plot_style.SERIES_PALETTE_COLOR_BLIND": _LOOKS,
        "lm19.plot_style.SERIES_PALETTE_GREY": _LOOKS,
    }

    _SHORT = ("a letter or two, or a letter and a digit: a section, a class of "
              "a stage, an electrode, a key of a value, the id of a tube "
              "elsewhere")
    _PLAIN = "a plain word the program or its tests write in another meaning"
    _KEY_TOO = "a key of a record, a point or a file as well"
    LEFT_OUT: Dict[str, str] = {
        **dict.fromkeys((
            "1", "2", "a", "A", "A1", "A2", "AB", "AB1", "AB2", "B", "bp",
            "CN", "EU", "f", "g1", "g2", "g3", "G1", "G2", "GB", "h", "H1",
            "H2", "ic", "JP", "k", "K", "L1", "nc", "p", "s", "SCR", "SU",
            "t", "US"), _SHORT),
        **dict.fromkeys((
            "all", "best", "both", "display", "empty", "first", "gap",
            "good", "health", "low", "mean", "N/A", "none", "number", "OK",
            "other", "preheat", "read", "resistor", "scan", "screen",
            "second", "sections", "series", "set", "SRK", "step", "stop",
            "sweep", "transfer", "tube", "turn", "unit", "unknown", "weak"),
            _PLAIN),
        **dict.fromkeys((
            "bias_servo", "computed", "emission_sweep", "heater_lost",
            "max_delta", "measured", "protection"), _KEY_TOO),
    }

    @classmethod
    def _also_guarded(cls) -> FrozenSet[str]:
        """Words with a constant but no registry, guarded all the same."""
        from app.health_history import FILTER_UNMATCHED
        from app.scan_controller import RESET_DROPPED_PORT_CLOSED
        return frozenset({FILTER_UNMATCHED, RESET_DROPPED_PORT_CLOSED,
                          cls._MISSPELT_CIRCUIT})

    @staticmethod
    def _on_purpose() -> Dict[str, FrozenSet[str]]:
        """Written out by design: the defaults of the configuration, read
        before anything that needs numpy while the registries live behind
        it. ``test_words_two_modules_agree_on.py`` holds each to a word of
        its registry."""
        from lm19.health import EMISSION_MODE_SINGLE
        from lm19.tube_matching import (
            GROUP_RULE_LEAST_SPREAD, MATCH_USE_LATEST, MATCHING_PROTOCOL_STRICT,
            PAIR_ALGORITHM_GREEDY, PAIR_ALGORITHM_OPTIMAL)
        return {"lm19/app_config.py": frozenset({
            EMISSION_MODE_SINGLE, GROUP_RULE_LEAST_SPREAD, MATCH_USE_LATEST,
            MATCHING_PROTOCOL_STRICT, PAIR_ALGORITHM_GREEDY, PAIR_ALGORITHM_OPTIMAL})}

    @classmethod
    def _vocabulary(cls) -> FrozenSet[str]:
        words = {word for name, registry in _vocabulary.registries().items()
                 if name not in cls.NOT_VOCABULARY for word in registry}
        return frozenset(words - set(cls.LEFT_OUT)) | cls._also_guarded()

    @classmethod
    def _slips(cls, tree: ast.AST, vocab: FrozenSet[str],
               ) -> List[Tuple[int, str]]:
        """A string no vocabulary knows, given to a kwarg, a field or a
        default named after one. An empty one is no word: nothing given."""
        found = []
        for node in ast.walk(tree):
            pairs: List[Tuple[str, Optional[ast.AST]]] = []
            if (isinstance(node, ast.Call)
                    and _vocabulary.called(node) not in _vocabulary.I18N):
                pairs = [(kw.arg or "", kw.value) for kw in node.keywords]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                pairs = [(node.target.id, node.value)]
            elif isinstance(node, ast.arguments):
                positional = node.posonlyargs + node.args
                pairs = [(arg.arg, default) for arg, default in zip(
                    positional[len(positional) - len(node.defaults):], node.defaults)]
                pairs += [(arg.arg, default) for arg, default
                          in zip(node.kwonlyargs, node.kw_defaults)]
            found += [(value.lineno, f"{name}={value.value!r}")
                      for name, value in pairs
                      if name in cls._NAMED_AFTER_A_VOCABULARY
                      and isinstance(value, ast.Constant)
                      and isinstance(value.value, str) and value.value
                      and value.value not in vocab]
        return found

    @classmethod
    def _places(cls, tree: ast.AST, vocab: FrozenSet[str],
                spared: FrozenSet[str] = frozenset()) -> List[str]:
        places = [f"{line}: {word!r}"
                  for line, word in _vocabulary.spelled_out(tree, vocab)
                  if word not in spared]
        return places + [f"{line}: {slip}" for line, slip in cls._slips(tree, vocab)]

    # The places of every file, found once per process: three tests read
    # them.
    _found_in_the_tree: Optional[Dict[str, List[str]]] = None

    @classmethod
    def _found(cls) -> Dict[str, List[str]]:
        if cls._found_in_the_tree is None:
            vocab, on_purpose = cls._vocabulary(), cls._on_purpose()
            found = {}
            for rel in _source_cache.files(*cls._SCANNED):
                if rel.startswith(cls._NOT_SCANNED):
                    continue
                places = cls._places(_source_cache.tree(rel), vocab,
                                     on_purpose.get(rel, frozenset()))
                if places:
                    found[rel] = [f"{rel}:{place}" for place in places]
            cls._found_in_the_tree = found
        return cls._found_in_the_tree

    def test_the_program_spells_no_word(self) -> None:
        spelled = [place for rel, places in self._found().items()
                   if rel.startswith(("lm19/", "app/")) for place in places]
        assert not spelled, (
            "words of vocabularies written out in the program - use the "
            "constants of their registries:\n" + "\n".join(spelled))

    def test_the_count_of_a_file_only_goes_down(self) -> None:
        found = {rel: places for rel, places in self._found().items()
                 if rel.startswith(("tests/", "tools/"))}
        grew = [place for rel, places in found.items()
                if len(places) > self._COUNTS.get(rel, 0) for place in places]
        assert not grew, (
            "words of vocabularies written out - use the constants of their "
            "registries:\n" + "\n".join(grew))
        stale = {rel: (len(found.get(rel, [])), count)
                 for rel, count in self._COUNTS.items()
                 if len(found.get(rel, [])) < count}
        assert not stale, (
            f"lower these counts to what is found (strike a file at zero): {stale}")

    def test_what_is_spelled_on_purpose_is_spelled(self) -> None:
        """The list holds nothing to spare: a word struck from the file
        leaves the list too."""
        for rel, words in self._on_purpose().items():
            found = {word for _line, word
                     in _vocabulary.spelled_out(_source_cache.tree(rel), words)}
            assert found == words, (rel, sorted(words - found))

    # ---- what the guard sees -------------------------------------------

    def test_registries_are_found_without_a_list(self) -> None:
        from lm19.amplifier.constants import (
            DIST_ERR_FEW_INTERSECTIONS, IMD_NA_PAIR, NFB_NA_SPARSE,
            UNTRUSTED_NOT_A_STAGE)
        from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
        found = _vocabulary.registries()
        # among them the five a list made by hand had missed
        assert {"lm19.amplifier.constants.DIST_ERR_CODES",
                "lm19.amplifier.constants.IMD_NA_REASONS",
                "lm19.amplifier.constants.NFB_NA_REASONS",
                "lm19.amplifier.constants.UNTRUSTED_REASONS",
                "lm19.amplifier.constants.LEFT_OUT_REASONS",
                "lm19.constants.UG2_MODES", "app.live_panel.LIVE_LAYOUTS"} <= set(found)
        assert {DIST_ERR_FEW_INTERSECTIONS, IMD_NA_PAIR, NFB_NA_SPARSE,
                UNTRUSTED_NOT_A_STAGE, TOPOLOGY_TRIODE_CONNECTED} <= self._vocabulary()

    def test_what_a_registry_is(self) -> None:
        source = textwrap.dedent('''
            A_REGISTRY = ("x", "y")
            ALSO: Tuple[str, ...] = ("z",)
            _PRIVATE = ("w",)
            lower = ("v",)
            class Inner:
                INSIDE = ("u",)
            ''')
        assert _vocabulary._registry_names(ast.parse(source)) == ["A_REGISTRY", "ALSO"]

    def test_a_collection_left_out_is_one_there_is(self) -> None:
        assert set(self.NOT_VOCABULARY) <= set(_vocabulary.registries())

    def test_a_word_left_out_is_a_word_of_a_vocabulary(self) -> None:
        """Nothing to spare: a word no vocabulary has would let a new
        vocabulary of that spelling by."""
        words = {word for name, registry in _vocabulary.registries().items()
                 if name not in self.NOT_VOCABULARY for word in registry}
        assert set(self.LEFT_OUT) <= words, sorted(set(self.LEFT_OUT) - words)

    def test_a_word_also_guarded_has_no_registry_yet(self) -> None:
        words = {word for registry in _vocabulary.registries().values()
                 for word in registry}
        assert not self._also_guarded() & words

    def _flags(self, code: str) -> List[str]:
        return self._places(ast.parse(textwrap.dedent(code)), self._vocabulary())

    @pytest.mark.parametrize("code, form", [
        ('x = "triode" if flag else "pentode"', "ternary"),
        ('def f():\n    return "pentode"', "return"),
        ('M = {"pentode": "Pent", "triode": "Tri"}', "a map keyed by hand"),
        ('fit(points, "pentode")', "positional argument"),
        ('topo = "pentode"', "assignment"),
        ('mode = d.get("k", "pentode")', "the default of a lookup"),
        ('if m in {"triode", "pentode"}:\n    pass', "a registry of its own"),
        ('fit(points, topology="pentode")', "kwarg"),
        ('match(entries, mode="similar")', "kwarg of any name"),
        ('if chosen == "similar":\n    pass', "comparison"),
        ('if topo == "pentode":\n    pass', "comparison with no word about it"),
        ('ok = lamp.kind == "triode"', "comparison with an attribute"),
        ('if x in ("min_thd", y):\n    pass', "in a tuple"),
        ('ok = "pentode" in name', "the word left of in"),
        ('use = combo.currentData() or "optimal"', "a word to fall back on"),
        ('def match(curves, weigh_as="class_ab"):\n    pass', "default of any name"),
        ('pick = lambda topo="pentode": topo', "default of a lambda"),
        ('CHOICES = [("koren", "Koren"), ("reefman", "Derk")]', "a list of pairs"),
        ('ORDER = [("koren", 1), ("later", 2)]', "one pair in capitals"),
        ('match topo:\n    case "pentode":\n        pass', "a case of match"),
        ('self.topology = "pentode"', "an attribute set"),
        ('d["topology"] = "pentode"', "an item set"),
        ('fit(points, hd_method="chebyshv")', "a slip, given to a kwarg named after a vocabulary"),
        ('class C:\n    circuit: str = "push"', "... to a field named after one"),
        ('def f(topology="pentod"):\n    pass', "... to a default named after one"),
        ('@pytest.mark.parametrize("mode", ["triode"])\ndef test(mode):\n    pass',
         "a value of a parameter of a test"),
    ])
    def test_form_is_detected(self, code: str, form: str) -> None:
        assert self._flags(code), f"{form}: the word is not seen"

    @pytest.mark.parametrize("code, why", [
        ('TOPOLOGY_PENTODE = "pentode"', "the definition"),
        ('TOPOLOGIES = frozenset({"triode", "pentode"})', "a registry listing its words"),
        ('KINDS = ("triode", "pentode")', "... in a tuple"),
        ('v = item.get("koren")', "a key looked up"),
        ('v = params["koren"]', "a key subscripted"),
        ('v = getattr(ref, "koren")', "an attribute looked up"),
        ('label = t("pentode")', "the key of a text"),
        ('label = t("k", mode="similar")', "a placeholder of a text"),
        ('log.warning("pentode")', "what the log is given"),
        ('pytest.raises(ValueError, match="pentode")', "a piece of a message"),
        ('x = f"{a}pentode"', "a piece of an f-string"),
        ('"""pentode"""', "a docstring"),
        ('__all__ = ["pentode"]', "the names of a module"),
        ('if source == "all":\n    pass', "a word left out"),
        ('x = "some_other_string"', "no word of a vocabulary"),
        ('def f(ug2_mode=""):\n    pass', "nothing given to a default named after one"),
        ('@pytest.mark.parametrize("triode", [True])\ndef test(triode):\n    pass',
         "the name of a parameter of a test"),
    ])
    def test_exemption_is_not_flagged(self, code: str, why: str) -> None:
        assert not self._flags(code), f"false positive: {why}"

    def test_in_capitals_only_the_definition_is_spared(self) -> None:
        """``_MODE_LABELS = {"pentode": ...}`` is an upper-case name whose
        value may be written out, but whose keys are words written by hand."""
        assert self._flags('M = {"pentode": "Pent"}')
        assert self._flags('M = [f(x, "pentode")]')
        assert not self._flags('M = "pentode"')

    # The codes whose text is found by a key made of them: where the texts
    # stand, how their keys begin, the codes, and the texts that begin so and
    # are no code's.
    _WORDED = (
        ("amp", "warn_", "lm19.amp_engine", "ENGINE_WARNING_CODES", ()),
        ("amp", "opt_warn_", "lm19.optimizer", "OPT_WARNING_CODES", ()),
        ("amp", "opt_err_", "lm19.optimizer", "OPT_ERROR_CODES", ()),
        ("amp", "imd_na_", "lm19.amplifier.constants", "IMD_NA_REASONS", ("line",)),
        ("amp", "nfb_na_", "lm19.amplifier.constants", "NFB_NA_REASONS", ()),
        ("amp", "limit_", "lm19.amplifier.constants", "DRIVE_LIMITS", ()),
        ("amp", "untrusted_", "lm19.amplifier.constants", "UNTRUSTED_REASONS", ()),
        ("amp", "circuit_", "lm19.amplifier.constants", "CIRCUITS", ("type_tip",)),
        ("msg", "Scan_status_", "lm19.scan.events", "SCAN_CURVE_STATUSES", ()),
        ("plot", "Wl_no_hd_", "lm19.amplifier.constants", "DIST_ERR_CODES", ()),
        ("model", "warn_", "lm19.tube_model_base", "MODEL_WARNING_CODES", ()),
        ("model", "err_", "lm19.tube_model_base", "MODEL_ERROR_CODES", ()),
        ("model", "Quality_", "lm19.tube_model_base", "FIT_QUALITIES", ()),
        ("report", "Cert_q_", "lm19.tube_matching", "DELTA_QUALITIES", ()),
        ("report", "Verify_warn_", "lm19.ltspice_verify", "VERIFY_WARNING_CODES", ()),
        ("report", "Verify_err_", "lm19.ltspice_verify", "VERIFY_ERROR_CODES", ()),
        ("report", "Verify_step_", "lm19.ltspice_verify", "VERIFY_STEPS", ()),
    )

    @pytest.mark.parametrize("section, start, module, registry, others", _WORDED,
                             ids=[f"{row[0]}.{row[1]}" for row in _WORDED])
    def test_every_code_has_its_text_and_every_text_its_code(
            self, section, start, module, registry, others) -> None:
        """A code without a text is said to the user as a raw code; a text
        without a code is a translation of nothing, or of a code renamed.
        (That the other languages hold the same texts is
        test_locales_have_same_keys.)"""
        texts = json.loads(_src("locales/en.json"))[section]
        said = {key[len(start):] for key in texts if key.startswith(start)}
        assert said == set(getattr(importlib.import_module(module), registry)) | set(
            others)

    def test_every_reason_for_no_figures_has_its_text(self) -> None:
        """``DIST_ERR_CODES``: a reason may be said with the range of the
        data as well (``<code>_range``)."""
        from lm19.amplifier.constants import DIST_ERR_CODES
        start = "dist_err_"
        said = {key[len(start):] for key in json.loads(_src("locales/en.json"))["amp"]
                if key.startswith(start)}
        assert DIST_ERR_CODES <= said
        assert said - DIST_ERR_CODES <= {f"{code}_range" for code in DIST_ERR_CODES}

    def test_resolvers_cover_every_registered_method(self) -> None:
        """Registry <-> BOTH resolvers (engine.resolve_hd_method and
        optimizer._resolve_methods), both directions: a new method in
        HD_METHODS without a branch fails (the auto fallback returns
        something else); a removed one fails on the constant import."""
        from lm19.amp_engine import SOURCE_MEASUREMENTS, resolve_hd_method
        from lm19.amplifier.constants import (
            HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT,
            HD_METHODS)
        from lm19.optimizer import _resolve_methods
        concrete = {HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT}
        for m in sorted(HD_METHODS):
            for src in (SOURCE_MEASUREMENTS, "model"):
                r = resolve_hd_method(m, src)
                assert r in concrete, (m, src, r)
                if m in concrete:
                    assert r == m, (m, src, r)
            for has_model in (False, True):
                grid, refine, _warn = _resolve_methods(m, has_model)
                assert grid in concrete and refine in concrete, (m, grid)
                if m in concrete and (has_model or m != HD_METHOD_DFT):
                    assert grid == m, (m, grid)

    # What the tests and the tools still write out, file by file: only
    # going down, a file absent is held to zero.
    _COUNTS: Dict[str, int] = {
        "tests/test_auto_swing.py": 1,
        "tests/test_simulator_calibration.py": 2,
        "tools/optimizer_benchmark.py": 1,
        "tools/trip_check/window_trips.py": 1,
        "tools/ui_check/loaded_check.py": 2,
        "tools/ui_check/scan_check.py": 1,

    }


# ═══════════════════════════════════════════════════════════════════
#  Color literals live in the theme modules only
# ═══════════════════════════════════════════════════════════════════

class TestColorLiteralsLiveInThemeModules:
    """Color ratchet: every colour literal in ``lm19/`` + ``app/`` lives in
    ``app/ui_theme.py`` or ``lm19/plot_style.py``.

    Why: the palette is designed as ONE set of absolute values (light
    base — see ``app.main.configure_application``). A colour written
    inline at a call site is invisible to any future palette work (a
    dark variant, a contrast audit, a colour-blind palette) and is what
    produced white-on-white table cells when the OS palette flipped.
    Forms flagged: hex string literals (``"#abc"``…``"#aabbccdd"``,
    including inside f-strings), CSS ``rgb()`` / ``rgba()`` and a colour
    named in a style sheet (``"border: 1px solid gray"``), ``QColor`` of
    numbers or of a name, ``QColor.fromRgb`` and its kin of numbers,
    pyqtgraph ``mkPen`` / ``mkBrush`` / ``mkColor`` of numbers or of a
    tuple of them, a tuple of numbers given to a ``color`` / ``pen`` /
    ``brush`` keyword, and ``Qt.GlobalColor.x`` / ``Qt.x`` named colours.
    Consciously NOT flagged: pyqtgraph one-letter pens (``pg.mkPen("w")``),
    ``pg.mkColor(*rgb, alpha)`` alpha tints — those derive from a theme
    constant already — and ``transparent`` in a style sheet, the same in
    any palette; docstrings and comments are outside the AST.
    Baseline is ZERO: a new inline colour anywhere fails at once.
    """

    _SCAN_DIRS = ("lm19", "app")
    _OWNERS = frozenset({"app/ui_theme.py", "lm19/plot_style.py"})
    _HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
    _CSS_RGB_RE = re.compile(r"(?i)\brgba?\s*\(")
    _CSS_NAMED_RE = re.compile(
        r"(?i)\b(?:color|background|border[a-z-]*|selection-[a-z-]+)\s*:"
        r"[^;]*\b(?:black|white|gr[ae]y|darkgr[ae]y|lightgr[ae]y|red|green|"
        r"blue|cyan|magenta|yellow|orange|purple|brown|pink|navy|maroon|"
        r"olive|teal|silver|lime|aqua|fuchsia)\b")
    _QT_COLOR_NAMES = frozenset({
        "color0", "color1", "black", "white", "darkGray", "gray",
        "lightGray", "red", "green", "blue", "cyan", "magenta", "yellow",
        "darkRed", "darkGreen", "darkBlue", "darkCyan", "darkMagenta",
        "darkYellow", "transparent",
    })
    _QCOLOR_FROM = frozenset({
        "fromRgb", "fromRgbF", "fromRgba", "fromHsv", "fromHsvF", "fromHsl",
        "fromHslF", "fromCmyk", "fromCmykF"})
    _PG_MAKERS = frozenset({"mkPen", "mkBrush", "mkColor"})
    _PAINT_KEYWORD = re.compile(r"(?i)color|pen|brush")

    @staticmethod
    def _is_a_number(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool)

    @classmethod
    def _numbers_of_a_colour(cls, node: ast.AST) -> bool:
        """A tuple or a list of three numbers, and an alpha of any kind."""
        return (isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) in (3, 4)
                and all(cls._is_a_number(elt) for elt in node.elts[:3]))

    @classmethod
    def _violations_in(cls, tree: ast.AST) -> list:
        out = []
        docstrings = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                docstrings.add(id(node.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if id(node) in docstrings:
                    continue
                if cls._HEX_RE.search(node.value):
                    out.append((node.lineno, f"hex literal {node.value!r}"))
                elif cls._CSS_RGB_RE.search(node.value):
                    out.append((node.lineno, f"css rgb() {node.value!r}"))
                elif cls._CSS_NAMED_RE.search(node.value):
                    out.append((node.lineno, f"colour named in a style sheet {node.value!r}"))
            elif isinstance(node, ast.Call):
                f = node.func
                name = (f.id if isinstance(f, ast.Name)
                        else f.attr if isinstance(f, ast.Attribute) else None)
                args = node.args
                if name == "QColor" and args and (
                        all(cls._is_a_number(a) for a in args)
                        or (isinstance(args[0], ast.Constant)
                            and isinstance(args[0].value, str)
                            and not cls._HEX_RE.search(args[0].value))):
                    out.append((node.lineno, "QColor(<numbers or a name>)"))
                elif (name in cls._QCOLOR_FROM and args
                      and all(cls._is_a_number(a) for a in args)):
                    out.append((node.lineno, f"QColor.{name}(<numbers>)"))
                elif name in cls._PG_MAKERS and args and (
                        cls._is_a_number(args[0]) or cls._numbers_of_a_colour(args[0])):
                    out.append((node.lineno, f"{name}(<numbers>)"))
                out += [(kw.value.lineno, f"{kw.arg}=(<numbers>)")
                        for kw in node.keywords
                        if kw.arg and cls._PAINT_KEYWORD.search(kw.arg)
                        and cls._numbers_of_a_colour(kw.value)]
            elif isinstance(node, ast.Attribute) and node.attr in cls._QT_COLOR_NAMES:
                base = node.value
                if ((isinstance(base, ast.Attribute) and base.attr in ("GlobalColor", "Qt"))
                        or (isinstance(base, ast.Name) and base.id == "Qt")):
                    out.append((node.lineno, f"Qt named colour .{node.attr}"))
        return out

    def _flags(self, code: str) -> list:
        return self._violations_in(ast.parse(textwrap.dedent(code)))

    def test_no_color_literals_outside_theme_modules(self) -> None:
        found = []
        for rel in _source_cache.files(*self._SCAN_DIRS):
            if rel not in self._OWNERS:
                found += [f"{rel}:{ln}: {what}"
                          for ln, what in self._violations_in(_source_cache.tree(rel))]
        assert not found, (
            "inline colour literals (move to app/ui_theme.py or "
            "lm19/plot_style.py):\n" + "\n".join(found))

    def test_owner_modules_exist_and_carry_colors(self) -> None:
        """The exemption must name real files that actually hold colours —
        a renamed owner would otherwise silently exempt nothing."""
        for rel in self._OWNERS:
            assert self._violations_in(_source_cache.tree(rel)), rel

    @pytest.mark.parametrize("code,form", [
        ('c = "#e8f4f8"', "hex string"),
        ('s = f"color: #000; padding: 4px;"', "hex inside f-string"),
        ('pen = pg.mkPen("#cc0000", width=2)', "hex as call arg"),
        ('c = QColor(220, 240, 255)', "QColor(r, g, b)"),
        ('c = QColor(220, 240, 255, 128)', "QColor(r, g, b, a)"),
        ('item.setBackground(Qt.GlobalColor.lightGray)', "Qt.GlobalColor"),
        ('item.setBackground(Qt.white)', "Qt.<colour>"),
        ('item.setForeground(QtCore.Qt.red)', "QtCore.Qt.<colour>"),
        ('c = QColor("red")', "QColor of a name"),
        ('c = QColor.fromRgb(255, 0, 0)', "QColor.fromRgb"),
        ('c = QColor.fromHsvF(0.5, 1.0, 1.0)', "QColor.fromHsvF"),
        ('pen = pg.mkPen((255, 0, 0))', "mkPen of a tuple"),
        ('pen = pg.mkPen((0, 102, 204, HALO_ALPHA))', "... with an alpha of a constant"),
        ('brush = pg.mkBrush(255, 0, 0, 50)', "mkBrush of numbers"),
        ('item = pg.TextItem("x", color=(0, 0, 0))', "a tuple given to color="),
        ('curve = pg.PlotDataItem(symbolBrush=[255, 0, 0])', "a list given to symbolBrush="),
        ('s = "background: rgb(255, 0, 0)"', "css rgb()"),
        ('s = f"border: 1px solid gray; padding: {p}px"', "a colour named in a style sheet"),
    ])
    def test_form_is_detected(self, code: str, form: str) -> None:
        assert self._flags(code), f"{form}: inline colour not detected"

    def test_a_hex_name_given_to_qcolor_is_one_place(self) -> None:
        assert len(self._flags('c = QColor("#cc0000")')) == 1

    @pytest.mark.parametrize("code,why", [
        ('c = QColor(COLOR_IA)', "QColor from a theme constant"),
        ('c = QColor(r, g, b)', "QColor from variables"),
        ('"""Never hardcode #ff0000 here."""', "docstring"),
        ('x = "#1 item"', "hash that is not a colour"),
        ('pen = pg.mkPen("w", width=1)', "pyqtgraph one-letter pen (conscious)"),
        ('c = pg.mkColor(*rgb, 200)', "alpha tint of a theme colour"),
        ('e = Qt.AlignLeft', "Qt enum that is not a colour"),
        ('s = "background: transparent"', "transparent in a style sheet"),
        ('pen = pg.mkPen(color=COLOR_IA, width=2)', "a pen of a theme colour"),
        ('c = QColor.fromRgb(*rgb)', "QColor.fromRgb of variables"),
        ('s = "the red line is the limit"', "a colour word in a text"),
        ('item.setPos(*(1, 2, 3))', "numbers given to no colour"),
        ('item = pg.ScatterPlotItem(size=(1, 2, 3))', "a tuple given to another keyword"),
    ])
    def test_exemption_is_not_flagged(self, code: str, why: str) -> None:
        assert not self._flags(code), f"false positive: {why}"


# ═══════════════════════════════════════════════════════════════════
#  Numbers the code or the config defines are placeholders in texts
# ═══════════════════════════════════════════════════════════════════

class TestAPercentSignIsWrittenOnce:
    """The texts are not formatted with ``%``: a doubled sign is shown
    doubled ("0.5%%"). Before a placeholder it is a sign and the placeholder:
    ``%{thd}%%{note}``."""

    _DOUBLED = re.compile(r"%%(?!\{)")
    # Fewer texts than this in a locale means the walk lost its way.
    _A_LOCALE_HOLDS_AT_LEAST = 1000

    @classmethod
    def _doubled(cls, texts: Dict[str, str]) -> List[str]:
        return sorted(key for key, text in texts.items() if cls._DOUBLED.search(text))

    def test_in_every_locale(self) -> None:
        doubled = {}
        for path in sorted((PROJECT_ROOT / "locales").glob("*.json")):
            texts = TestLocalePlaceholderParity._texts(
                json.loads(path.read_text(encoding="utf-8")))
            assert len(texts) >= self._A_LOCALE_HOLDS_AT_LEAST, path.name
            found = self._doubled(texts)
            if found:
                doubled[path.name] = found
        assert doubled == {}

    @pytest.mark.parametrize("text", ["THD 0.5%%", "%% of Ua", "%%"])
    def test_form_is_detected(self, text: str) -> None:
        assert self._doubled({"key": text}) == ["key"]

    @pytest.mark.parametrize("text, why", [
        ("%{thd}%%{note}", "a sign before a placeholder"),
        ("50% of Ua", "one sign"),
        ("%{pct}", "a placeholder alone"),
    ])
    def test_exemption_is_not_flagged(self, text: str, why: str) -> None:
        assert self._doubled({"key": text}) == [], f"false positive: {why}"


class TestDefinedNumbersArePlaceholders:
    """A number defined in the configuration or in the code (a default
    share, a threshold, a resolution, a floor, a time budget) reaches a
    translation as a placeholder and is filled from its source; typed into
    the text it keeps describing the shipped value after that changes.

    Detected form: a sentence of the en source locale that states a
    default with a typed number ("Default: 10% of Ua"). The placeholder
    parity ratchet then carries every placeholder into the other locales,
    so en is the one place to look. Other forms — a floor or a threshold
    quoted without the word "default" — are left to review, consciously:
    a number in prose is not machine-distinguishable from a notation
    example or a guide value from the literature.
    """

    # Keys that still type a default number in; may only shrink.
    _BASELINE = frozenset({
        "amp.opt_target_tip",   # "Default w = 0.5" — balance weight
    })
    _DEFAULT = re.compile(r"(?i)\bdefault")
    _PLACEHOLDER = re.compile(r"%\{\w+\}")
    # A digit right after a letter is part of a name (Ug1, HD2), not a value.
    _NUMBER = re.compile(r"(?<![A-Za-z_])\d")
    # A sentence ends at a stop or a line break followed by whitespace;
    # "0.04" does not end one.
    _SENTENCE_END = re.compile(r"[.;:!?]?\n|[.;!?]\s")

    @classmethod
    def _states_typed_default(cls, text: str) -> bool:
        for match in cls._DEFAULT.finditer(text):
            rest = cls._SENTENCE_END.split(text[match.end():], maxsplit=1)[0]
            if cls._NUMBER.search(cls._PLACEHOLDER.sub("", rest)):
                return True
        return False

    @classmethod
    def _offenders(cls) -> set:
        data = json.loads((PROJECT_ROOT / "locales" / "en.json")
                          .read_text(encoding="utf-8"))
        found = set()

        def walk(prefix: str, node) -> None:
            for key, value in node.items():
                path = f"{prefix}.{key}" if prefix else key
                if isinstance(value, dict):
                    walk(path, value)
                elif isinstance(value, str) and cls._states_typed_default(value):
                    found.add(path)

        walk("", data)
        return found

    def test_no_new_typed_default(self) -> None:
        new = sorted(self._offenders() - self._BASELINE)
        assert not new, (
            f"texts that type a default number in: {new}. Pass the number "
            f"as a placeholder filled from the config / code constant.")

    def test_baseline_only_shrinks(self) -> None:
        stale = sorted(self._BASELINE - self._offenders())
        assert not stale, f"fixed — drop from _BASELINE: {stale}"

    @pytest.mark.parametrize("text", [
        "Default: 10% of Ua, rounded to 1V.",
        "Set in app.json (srk_ug1_step, default 0.04V).",
        "Balanced trade-off. Default w = 0.5; see the field.",
    ])
    def test_form_is_detected(self, text: str) -> None:
        assert self._states_typed_default(text)

    @pytest.mark.parametrize("text, why", [
        ("Default: %{pct}% of Ua, rounded to %{step} V.", "placeholders"),
        ("Default: %{pct}% of |Ug1|, for µ(g1→g2).", "electrode names"),
        ("Default: %{ratio_10}% of the heater.", "digits inside a placeholder"),
        ("Reset fields from config defaults.\n5 = quick.", "next sentence"),
        ("Defaults come from the plan.", "no number"),
    ])
    def test_exemption_is_not_flagged(self, text: str, why: str) -> None:
        assert not self._states_typed_default(text), f"false positive: {why}"


class TestScreenPresenceHasOneOwner:
    """Whether a reading is a screen voltage, and whether a series was
    taken with a screen, is asked of ``lm19.plotting.grids``
    (``reads_a_screen`` / ``is_screen_voltage`` / ``has_screen``).

    A place that compares a screen reading with zero, or with the
    threshold, on its own is a second rule: five such places took a
    freshly scanned triode with one stray reading for a pentode in
    triode connection while the analysis went on seeing a triode.
    """

    _OWNER = "lm19/plotting/grids.py"
    _SCANNED = ("lm19", "app")
    _SCREEN_KEY = "ug2"
    _THRESHOLD = "MIN_VALID_UG2_V"

    @classmethod
    def _reads_the_screen_key(cls, node: ast.AST) -> bool:
        """``x.get("ug2", ...)`` or ``x["ug2"]``."""
        if isinstance(node, ast.Call):
            return (isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get" and bool(node.args)
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == cls._SCREEN_KEY)
        if isinstance(node, ast.Subscript):
            return (isinstance(node.slice, ast.Constant)
                    and node.slice.value == cls._SCREEN_KEY)
        return False

    @classmethod
    def _is_the_threshold(cls, node: ast.AST) -> bool:
        return ((isinstance(node, ast.Name) and node.id == cls._THRESHOLD)
                or (isinstance(node, ast.Attribute)
                    and node.attr == cls._THRESHOLD))

    @classmethod
    def _is_zero(cls, node: ast.AST) -> bool:
        return (isinstance(node, ast.Constant)
                and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool) and node.value == 0)

    @classmethod
    def _second_rules(cls, source: "str | ast.AST") -> List[int]:
        """Lines that decide on a screen on their own: a reading ordered
        against zero, or anything compared with the threshold.

        A reading tested for EQUALITY with zero is another question
        (an import filling the blank a parser left for an absent
        column) and is not flagged.
        """
        ordering = (ast.Gt, ast.GtE, ast.Lt, ast.LtE)
        lines: List[int] = []
        for node in ast.walk(_tree_of(source)):
            if not isinstance(node, ast.Compare):
                continue
            sides = [node.left, *node.comparators]
            ordered = any(isinstance(op, ordering) for op in node.ops)
            if any(cls._is_the_threshold(side) for side in sides) or (
                    ordered
                    and any(cls._reads_the_screen_key(side) for side in sides)
                    and any(cls._is_zero(side) for side in sides)):
                lines.append(node.lineno)
        return lines

    def test_no_place_decides_on_a_screen_on_its_own(self) -> None:
        offenders: List[str] = []
        for rel in _source_cache.files(*self._SCANNED):
            if rel != self._OWNER:
                offenders += [f"{rel}:{line}" for line
                              in self._second_rules(_source_cache.tree(rel))]
        assert not offenders, (
            "ask lm19.plotting.grids (reads_a_screen / is_screen_voltage / "
            f"has_screen) instead of comparing a screen reading: {offenders}")

    def test_the_owner_holds_the_one_comparison(self) -> None:
        assert len(self._second_rules(_source_cache.tree(self._OWNER))) == 1

    @pytest.mark.parametrize("source", [
        'ok = p.get("ug2", 0.0) > 0.0',
        'ok = p.get("ug2", 0) > 0',
        'ok = 0 < p["ug2"]',
        'ok = any(p.get("ug2", 0.0) > 0 for p in points)',
        'ok = p.get("ug2", 0.0) > MIN_VALID_UG2_V',
        'ok = value <= MIN_VALID_UG2_V',
        'ok = value <= constants.MIN_VALID_UG2_V',
    ])
    def test_form_is_detected(self, source: str) -> None:
        assert self._second_rules(source)

    @pytest.mark.parametrize("source, why", [
        ('ok = reads_a_screen(p)', "asks the owner"),
        ('ok = p.get("ug2", 0.0) > low - tolerance', "a range, not presence"),
        ('ok = p.get("ua", 0.0) > 0.0', "another channel"),
        ('ok = best.ug2 > 0', "a field of a result, not a reading"),
        ('blank = p["ug2"] == 0.0', "the blank of an absent column"),
        ('from lm19.constants import MIN_VALID_UG2_V', "an import"),
    ])
    def test_exemption_is_not_flagged(self, source: str, why: str) -> None:
        assert not self._second_rules(source), f"false positive: {why}"


class TestTheStageOfThePanelHasOneRecipe:
    """The stage on the amplifier panel is put together in one place,
    ``StageOfThePanel.as_analysed``: the snapshot of the panel at the screen
    level of the list of the window, else at the voltage a user gave a
    series whose points read none.

    The snapshot alone holds no screen level and looks complete — an
    unset level is a value the engine takes the middle of the readings
    for — so a tool that took it computed another stage without a word:
    the optimizer and Auto Q ran a model of a pentode at a screen of 0 V,
    the line of the optimizer's mode read the list on its own, the
    exported schematic left the screen to the scan. Outside the recipe
    the snapshot is read only for a field the screen level does not
    touch (``params_snapshot().circuit``), and the level of the list is
    read by the recipe alone.
    """

    _SCANNED = "app"
    # where the snapshot is defined: the panel has no screen level to add
    _OWNER = "app/amp_control_panel.py"
    _RECIPE = "as_analysed"
    _RECIPE_FILE = "app/stage_of_the_panel.py"
    _SNAPSHOT = "params_snapshot"
    _LIST_LEVEL = "level_of_the_list"
    _SCREEN_FIELD = "ug2_filter"

    @classmethod
    def _in_recipe(cls, node: ast.AST, parents: dict) -> bool:
        while node in parents:
            node = parents[node]
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name == cls._RECIPE):
                return True
        return False

    @classmethod
    def _stages_of_their_own(cls, source: "str | ast.AST") -> List[int]:
        """Lines that take the snapshot of the panel, or the level of the
        list, outside the recipe — a field of the snapshot the screen
        level does not touch excepted."""
        tree = _tree_of(source)
        parents = {child: node for node in ast.walk(tree)
                   for child in ast.iter_child_nodes(node)}
        lines: List[int] = []
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in (cls._SNAPSHOT, cls._LIST_LEVEL)):
                continue
            if cls._in_recipe(node, parents):
                continue
            read = parents.get(node)
            if (node.func.attr == cls._SNAPSHOT
                    and isinstance(read, ast.Attribute) and read.value is node
                    and read.attr != cls._SCREEN_FIELD):
                continue
            lines.append(node.lineno)
        return lines

    def test_the_window_takes_the_stage_by_the_recipe(self) -> None:
        offenders: List[str] = []
        for rel in _source_cache.files(self._SCANNED):
            if rel != self._OWNER:
                offenders += [f"{rel}:{line}" for line in
                              self._stages_of_their_own(_source_cache.tree(rel))]
        assert not offenders, (
            f"take the stage of the panel by {self._RECIPE}() — the "
            f"snapshot alone has no screen level: {offenders}")

    def test_the_recipe_reads_both(self) -> None:
        """The guard stands on the recipe: renamed or rid of its reads,
        it would excuse nothing and catch everything — or the reverse."""
        tree = ast.parse(_src(self._RECIPE_FILE))
        recipe = next(node for node in ast.walk(tree)
                      if isinstance(node, ast.FunctionDef)
                      and node.name == self._RECIPE)
        called = {node.func.attr for node in ast.walk(recipe)
                  if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute)}
        assert {self._SNAPSHOT, self._LIST_LEVEL} <= called

    @pytest.mark.parametrize("source", [
        "def tool(self):\n    params = self.panel.params_snapshot()",
        "def tool(self):\n    level = self.stage.level_of_the_list()",
        "def tool(self):\n    return self.panel.params_snapshot().ug2_filter",
        "def tool(self):\n    run(self.panel.params_snapshot())",
        "params = window.amp_control_panel.params_snapshot()",
        "def as_analysed_too(self):\n"
        "    return self.panel.params_snapshot()",
    ])
    def test_form_is_detected(self, source: str) -> None:
        assert self._stages_of_their_own(source)

    @pytest.mark.parametrize("source, why", [
        ("def as_analysed(self):\n"
         "    params = self.panel.params_snapshot()\n"
         "    level = self.level_of_the_list()", "the recipe"),
        ("def as_analysed(self):\n"
         "    def level():\n"
         "        return self.level_of_the_list()", "inside the recipe"),
        ("def tool(self):\n    circuit = self.panel.params_snapshot().circuit",
         "a field the screen level does not touch"),
        ("def tool(self):\n    return self.stage.as_analysed()",
         "takes the recipe"),
        ("def level_of_the_list(self):\n    return None",
         "a definition, not a read"),
    ])
    def test_exemption_is_not_flagged(self, source: str, why: str) -> None:
        assert not self._stages_of_their_own(source), f"false positive: {why}"


class TestEveryConfigFieldHasAReader:
    """A key of the configuration nothing reads is a setting the program
    offers and does not keep: the keys of the sweeps of the amplifier tab
    were loaded long after the analysis moved into the engine, which took
    defaults of its own, and an edit of them changed nothing without a
    word. Every field of ``AppConfig`` is read outside the loader — by its
    name (``cfg.<field>``, ``getattr(cfg, "<field>", …)``, a key of the
    file read before the config is loaded, ``data.get("<field>", …)``) or,
    a field of the view, by the name ``plot_look`` composes of a field of
    the look.

    The fields known to be unread stand in ``_UNREAD``; the set is the
    fact, both ways: a new unread field fails, and so does one of the set
    that gained a reader — the set only shrinks.
    """

    _OWNER = "lm19/app_config.py"
    _SCANNED = ("app", "lm19", "tools")
    _UNREAD: frozenset = frozenset()
    # What the configuration is called where it is read: ``cfg``,
    # ``self._app_config``, ``ctx.get_app_config()``. Another object with an
    # attribute of the same name reads nothing of it: the settings of the
    # S/R/K run have a ``settle_s`` of their own.
    _A_CONFIGURATION = re.compile(r"(?i)cfg|config")

    @classmethod
    def _names_read_in(cls, tree: ast.AST) -> set:
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if cls._A_CONFIGURATION.search(ast.unparse(node.value)):
                    names.add(node.attr)
            elif not isinstance(node, ast.Call):
                continue
            elif (isinstance(node.func, ast.Name)
                  and node.func.id == "getattr" and len(node.args) >= 2
                  and isinstance(node.args[1], ast.Constant)
                  and isinstance(node.args[1].value, str)):
                if cls._A_CONFIGURATION.search(ast.unparse(node.args[0])):
                    names.add(node.args[1].value)
            elif (isinstance(node.func, ast.Attribute)
                  and node.func.attr == "get" and node.args
                  and isinstance(node.args[0], ast.Constant)
                  and isinstance(node.args[0].value, str)):
                names.add(node.args[0].value)
        return names

    @classmethod
    def _names_read(cls, source: str) -> set:
        """The names a source reads off the configuration: attributes and
        the names ``getattr`` is given as text, off what is called a
        configuration; and the keys ``.get`` is given, off anything -- a
        file is read so before the configuration is loaded."""
        return cls._names_read_in(ast.parse(source))

    @classmethod
    def _read(cls) -> set:
        from lm19.plot_look import CONFIG_PREFIX, PlotLook, ViewDefaults
        names = set()
        for rel in _source_cache.files(*cls._SCANNED):
            if rel != cls._OWNER:
                names |= cls._names_read_in(_source_cache.tree(rel))
        # the view: plot_look reads its fields by prefix and field name
        names |= {CONFIG_PREFIX + item.name
                  for look in (PlotLook, ViewDefaults)
                  for item in dataclasses.fields(look)}
        return names

    def test_every_field_is_read(self) -> None:
        from lm19.app_config import AppConfig
        unread = ({item.name for item in dataclasses.fields(AppConfig)}
                  - self._read())
        assert unread == self._UNREAD, (
            f"read nowhere: {sorted(unread - self._UNREAD)}; read now, "
            f"out of the set: {sorted(self._UNREAD - unread)}")

    @pytest.mark.parametrize("source, name", [
        ("steps = cfg.amp_sweep_ra_steps", "amp_sweep_ra_steps"),
        ("steps = self._app_config.amp_sweep_ra_steps", "amp_sweep_ra_steps"),
        ('delay = getattr(cfg, "health_ia_sample_delay_ms", 50)',
         "health_ia_sample_delay_ms"),
        ('level = data.get("log_level", "INFO")', "log_level"),
        ("ms = self.ctx.get_app_config().live_poll_ms", "live_poll_ms"),
    ])
    def test_form_is_a_read(self, source: str, name: str) -> None:
        assert name in self._names_read(source)

    @pytest.mark.parametrize("source, name, why", [
        ('"""The key amp_sweep_ra_steps of the config."""',
         "amp_sweep_ra_steps", "a word of a text"),
        ("# cfg.amp_sweep_ra_steps", "amp_sweep_ra_steps", "a comment"),
        ('key = "amp_sweep_ra_steps"', "amp_sweep_ra_steps",
         "a name not read off anything"),
        ("base = settings.settle_s", "settle_s",
         "the same name, read off another object"),
        ('base = getattr(settings, "settle_s")', "settle_s",
         "... and looked up on it"),
    ])
    def test_exemption_is_no_read(self, source: str, name: str,
                                  why: str) -> None:
        assert name not in self._names_read(source), f"false read: {why}"


# ═══════════════════════════════════════════════════════════════════
#  The names of the tester
# ═══════════════════════════════════════════════════════════════════

class TestTheNamesOfTheTesterHaveOneHome:
    """A command with a name the tester does not know is dropped without a
    word. The names are written once: those of the tester in
    ``lm19/protocol.py``; the quantities of the plots, which are the same
    letters, in ``lm19/curve_data.py``; the channels of the calibration in
    ``lm19/calibration.py``.

    The simulator has a table of its own, for it stands for the instrument: a
    slip in the program is seen against it. The fakes of the tests do the
    same. What a wrong name does is in ``test_the_names_of_the_tester.py``."""

    _THE_INSTRUMENT = "lm19/simulator/"
    # where the letters are defined: any other constant of them is a second home
    _HOMES = ("lm19/protocol.py", "lm19/curve_data.py", "lm19/csv_export.py")
    _COLUMNS = "the columns of a CSV file"
    _TEXT = "a text on the screen or on paper"
    # where the letters are no name of a value: what they are, and how many
    # times -- a count that may only go down
    _NO_NAMES: Dict[str, Tuple[int, str]] = {
        "app/checkable_combo.py": (1, _TEXT),
        "app/compare_plot.py": (1, _TEXT),
        "app/health_history.py": (2, _TEXT),
        "app/main_window_settings.py": (2, _TEXT),
        "app/match_certificate.py": (1, _TEXT),
        "app/match_panel.py": (1, _TEXT),
        "app/match_words.py": (1, _TEXT),
        "app/report.py": (6, _TEXT),
        "app/tube_card_builder.py": (1, _TEXT),
        "lm19/csv_export.py": (7, _COLUMNS),
        "lm19/scan/events.py": (5, _TEXT),
    }

    @staticmethod
    def _names() -> FrozenSet[str]:
        from lm19.protocol import READ_PARAMS
        return READ_PARAMS

    @staticmethod
    @lru_cache(maxsize=None)
    def _program() -> List[Tuple[str, ast.Module]]:
        return [(rel, _source_cache.tree(rel)) for rel in _source_cache.files("lm19", "app")]

    @classmethod
    def _written_out(cls, program: Iterable[Tuple[str, ast.AST]]) -> Dict[str, List[str]]:
        found: Dict[str, List[str]] = {}
        for rel, tree in program:
            if rel.startswith(cls._THE_INSTRUMENT):
                continue
            places = _vocabulary.spelled_out(
                tree, cls._names(), keys_are_uses=True, definitions_are_uses=rel not in cls._HOMES)
            if places:
                found[rel] = [f"{rel}:{line}: {word!r}" for line, word in places]
        return found

    def test_the_program_writes_them_nowhere_else(self) -> None:
        grew = [place for rel, places in self._written_out(self._program()).items()
                if len(places) > self._NO_NAMES.get(rel, (0, ""))[0] for place in places]
        assert not grew, (
            "names of the tester written out - use PARAM_* of lm19/protocol.py "
            "(for a plot CURVE_* of lm19/curve_data.py):\n" + "\n".join(grew))

    def test_a_count_only_goes_down(self) -> None:
        found = self._written_out(self._program())
        assert {rel: len(found.get(rel, ())) for rel in self._NO_NAMES} == {
            rel: count for rel, (count, _why) in self._NO_NAMES.items()}

    def test_a_constant_of_them_made_elsewhere_is_seen(self) -> None:
        code = ast.parse('OUTPUT_ANODE = "Ua"\nORDER = ("Ug2", "Ua")\nclient.set_param("Ug1", 0)\n')
        assert self._written_out([("app/x.py", code)]) == {
            "app/x.py": ["app/x.py:1: 'Ua'", "app/x.py:2: 'Ua'", "app/x.py:2: 'Ug2'", "app/x.py:3: 'Ug1'"]}
        assert self._written_out([(self._HOMES[0], code)]) == {
            self._HOMES[0]: [f"{self._HOMES[0]}:3: 'Ug1'"]}

    @classmethod
    def _commands(cls, program: Iterable[Tuple[str, ast.AST]]) -> List[str]:
        """Texts of the protocol with a name in them, f-strings included: sent
        as it is, one goes past ``set_param`` and what it refuses."""
        # ("(?:Ua|Ug1)" is a group of a pattern)
        on_the_wire = re.compile(rf"(?<!\()[!?]:?(?:{'|'.join(sorted(cls._names()))})(?!\w)")
        told = []
        for rel, tree in program:
            docs = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
            told += [f"{rel}:{node.lineno}: {node.value!r}" for node in sorted(
                (node for node in ast.walk(tree) if isinstance(node, ast.Constant)),
                key=lambda node: (node.lineno, node.col_offset))
                if isinstance(node.value, str) and id(node) not in docs and on_the_wire.search(node.value)]
        return told

    def test_no_command_is_written_out_whole(self) -> None:
        assert self._commands(self._program()) == []

    def test_a_command_written_out_is_seen(self) -> None:
        code = ast.parse('"""Asks ?:Ua; of it."""\nport.write(f"!Ua={volts};")\nport.write("?:Ug1;")\n'
                         'say("Ready?")\nport.write("!" + name)\nre.compile("(?:Ua|Ug1)=")\n')
        assert self._commands([("m.py", code)]) == ["m.py:2: '!Ua='", "m.py:3: '?:Ug1;'"]

    # ── the channels of the calibration: the same letters, small, are the keys
    #    of a point, so they are told by what they are given to ──────────────

    _A_CHANNEL = frozenset({"channel", "ch", "_ch", "base", "output", "_read_ch"})
    # where the small letters are a channel wherever they stand
    _ONLY_CHANNELS = ("lm19/calibration.py", *(f"app/calibration_{of}.py" for of in (
        "tab", "wire", "load", "pages", "measure_pages", "stitch_page", "result_pages", "wizard")))

    @staticmethod
    @lru_cache(maxsize=None)
    def _channels() -> FrozenSet[str]:
        from lm19.calibration import ALL_READ_CHANNELS, IA_RANGE_CHANNELS
        return frozenset(ALL_READ_CHANNELS + IA_RANGE_CHANNELS)

    @classmethod
    @lru_cache(maxsize=None)
    def _tables(cls) -> FrozenSet[str]:
        """What the calibration keeps by the channel."""
        from lm19 import calibration
        return frozenset(name for name, table in vars(calibration).items()
                         if isinstance(table, dict) and table and set(table) <= cls._channels())

    @classmethod
    def _letters(cls, value: Optional[ast.AST]) -> Iterator[ast.Constant]:
        """The channels written out in a value: itself, either branch of it,
        the members of a collection."""
        if isinstance(value, ast.Constant) and value.value in cls._channels():
            yield value
        parts = ([value.body, value.orelse] if isinstance(value, ast.IfExp)
                 else value.values if isinstance(value, ast.BoolOp)
                 else value.elts if isinstance(value, _vocabulary.COLLECTIONS) else [])
        for part in parts:
            yield from cls._letters(part)

    @classmethod
    def _is_a_channel(cls, node: ast.AST) -> bool:
        return getattr(node, "id", getattr(node, "attr", "")) in cls._A_CHANNEL

    @classmethod
    def _what_it_gets(cls, target: ast.AST, value: Optional[ast.AST], *,
                      each: bool = False) -> List[Optional[ast.AST]]:
        """What a variable of a channel is given by an assignment or, *each*
        member in turn, by a loop: its own place of a tuple."""
        if each:
            members = value.elts if isinstance(value, _vocabulary.COLLECTIONS) else []
            return [got for member in members for got in cls._what_it_gets(target, member)]
        if isinstance(value, ast.IfExp):
            return cls._what_it_gets(target, value.body) + cls._what_it_gets(target, value.orelse)
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple):
            return [got for one, its in zip(target.elts, value.elts) for got in cls._what_it_gets(one, its)]
        return [value] if cls._is_a_channel(target) else []

    @classmethod
    def _by_hand(cls, program: Iterable[Tuple[str, ast.AST]]) -> List[str]:
        """The letters of a channel given to a parameter called ``channel`` --
        of a function or of a class of the program, found by their signatures --
        or to a variable called so, compared with one, or looked up in a table
        of the calibration."""
        program = list(program)
        place: Dict[str, int] = {}
        for _rel, tree in program:
            for node in ast.walk(tree):
                made_by = [(node.name, item) for item in node.body
                           if getattr(item, "name", "") == "__init__"] if isinstance(node, ast.ClassDef) else (
                    [(node.name, node)] if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name != "__init__" else [])
                for name, function in made_by:
                    names = [arg.arg for arg in function.args.posonlyargs + function.args.args]
                    if "channel" in names:
                        place[name] = names.index("channel") - (names[0] in ("self", "cls"))
        told = []
        for rel, tree in program:
            given: List[Optional[ast.AST]] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    given += [kw.value for kw in node.keywords if kw.arg == "channel"]
                    at = place.get(_vocabulary.called(node))
                    given += node.args[at:at + 1] if at is not None else []
                    table = getattr(node.func, "value", None)
                    if _vocabulary.called(node) == "get" and cls._named(table) in cls._tables():
                        given += node.args[:1]
                elif isinstance(node, ast.Subscript) and cls._named(node.value) in cls._tables():
                    given.append(node.slice)
                elif isinstance(node, ast.Assign):
                    given += [got for target in node.targets for got in cls._what_it_gets(target, node.value)]
                elif isinstance(node, ast.AnnAssign):
                    given += cls._what_it_gets(node.target, node.value)
                elif isinstance(node, (ast.For, ast.comprehension)):
                    given += cls._what_it_gets(node.target, node.iter, each=True)
                elif isinstance(node, ast.Compare):
                    sides = [node.left, *node.comparators]
                    if any(cls._is_a_channel(side) for side in sides):
                        given += sides
            told += sorted({f"{rel}:{one.lineno}: {one.value!r}" for value in given for one in cls._letters(value)})
        return told

    @staticmethod
    def _named(node: Optional[ast.AST]) -> str:
        return getattr(node, "id", getattr(node, "attr", "")) if node is not None else ""

    def test_a_channel_is_named_by_its_constant(self) -> None:
        assert self._by_hand(self._program()) == []

    def test_the_calibration_writes_no_channel_by_its_letters(self) -> None:
        """A key of a table, a member of a tuple, a default: all are channels
        there. Its own module has the definitions."""
        for rel in self._ONLY_CHANNELS:
            assert _vocabulary.spelled_out(
                _source_cache.tree(rel), self._channels(), keys_are_uses=True,
                definitions_are_uses=rel != self._ONLY_CHANNELS[0]) == [], rel

    def test_the_tables_are_found(self) -> None:
        assert {"SET_LIMITS", "CHANNEL_UNITS", "OFFSET_BOUNDS"} <= self._tables()

    @pytest.mark.parametrize("code, seen", [
        ("c.apply('ua', 1)", ["ua"]),
        ("put(x, 'ug1')", ["ug1"]),
        ("put(x, channel='ug2')", ["ug2"]),
        ("put(x, 'uh' if by_voltage else 'ih')", ["ih", "uh"]),
        ("Page(client, 'ia_low')", ["ia_low"]),
        ("channel = 'ua'", ["ua"]),
        ("channel, value = ('uh', uh) if by_voltage else ('ih', ih)", ["ih", "uh"]),
        ("for ch in ('ua', 'ug2'): pass", ["ua", "ug2"]),
        ("for name, channel in (('Ua', 'ua'), ('Uh', 'uh')): pass", ["ua", "uh"]),
        ("[read(channel) for channel in ['ig2']]", ["ig2"]),
        ("if channel == 'ia': pass", ["ia"]),
        ("if self.channel in ('uh', 'ih'): pass", ["ih", "uh"]),
        ("if base == 'ug1': pass", ["ug1"]),
        ("SET_LIMITS['ug1'][0]", ["ug1"]),
        ("calibration.CHANNEL_UNITS.get('ih', '')", ["ih"]),
        # its constant, and the same letters as the key of a point
        ("c.apply(CHANNEL_UA, 1)", []), ("c.other('ua')", []), ("point['ua']", []),
        ("for key in ('ua', 'ug1'): pass", []), ("point.get('ih')", []),
        ("super().__init__(parent, 'ua')", [])])
    def test_one_named_by_its_letters_is_seen(self, code: str, seen: List[str]) -> None:
        tree = ast.parse("class C:\n    def apply(self, channel, value): ...\n"
                         "class Page:\n    def __init__(self, client, channel): ...\n"
                         "def put(client, channel): ...\n" + code)
        assert self._by_hand([("m.py", tree)]) == [f"m.py:6: {word!r}" for word in seen]


# ═══════════════════════════════════════════════════════════════════
#  The tests share their means
# ═══════════════════════════════════════════════════════════════════

class TestTheTestsShareTheirMeans:
    """What pytest, its plugins and tests/conftest.py give, a test module does
    not make again: an application, a window with ports of its own, a folder
    to be removed after -- each had been written out dozens of times, and a
    copy that differed from the others differed by accident."""

    _INSTEAD = {
        "sys.path": "the program is found without it: tests is a package",
        "tempfile": "the folder of a test is the fixture ``tmp_path``",
        "TestCase": "a class of tests needs no base, an assert no method",
        "QApplication": "the application is the fixture ``qapp``",
        "MainWindow": "the window is the fixture ``window``, or one of "
                      "tests/_main_window.py",
        "PlotManager": "a manager without a window is ``plot_manager`` of "
                       "tests/_plots.py",
        "HealthTab": "the tab without its window is ``make_health_tab`` of "
                     "tests/_health_rig.py",
    }
    # the home of each, and those that are about the thing itself
    _HOMES = {
        "QApplication": {"tests/_qt_collector_probe.py"},
        "MainWindow": {"tests/_main_window.py", "tests/test_closed_windows_are_deleted.py"},
        "PlotManager": {"tests/_plots.py"},
        "HealthTab": {"tests/_health_rig.py"},
    }
    # so many files need a thing: it is a helper, not a part of a test
    _A_HELPER_FROM = 3

    @classmethod
    def _made_again(cls, tree: ast.AST) -> List[Tuple[int, str]]:
        """(line, what) of everything a module makes by its own hand."""
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                last = name.split(".")[-1]
                if name in ("sys.path.insert", "sys.path.append"):
                    found.append((node.lineno, "sys.path"))
                elif last in ("QApplication", "MainWindow", "HealthTab"):
                    found.append((node.lineno, last))
                elif last == "__new__" and node.args:
                    made = ast.unparse(node.args[0]).split(".")[-1]
                    if made in ("MainWindow", "PlotManager"):
                        found.append((node.lineno, made))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                         else [alias.name for alias in node.names])
                if "tempfile" in names:
                    found.append((node.lineno, "tempfile"))
            elif isinstance(node, ast.ClassDef) and any(
                    ast.unparse(base).split(".")[-1] == "TestCase" for base in node.bases):
                found.append((node.lineno, "TestCase"))
        return found

    @classmethod
    def _told(cls, modules: Iterable[Tuple[str, ast.AST]]) -> List[str]:
        """What is said of these modules, each given with its path."""
        return [f"{rel}:{line}: {cls._INSTEAD[what]}"
                for rel, tree in modules
                for line, what in cls._made_again(tree)
                if rel not in cls._HOMES.get(what, ())]

    def test_no_module_makes_them_again(self) -> None:
        # (the folder of the sample data keeps programs of its own)
        told = self._told((rel, _source_cache.tree(rel))
                          for rel in _source_cache.files("tests") if rel.count("/") == 1)
        assert not told, "\n".join(told)

    def test_a_thing_is_made_at_its_home_and_nowhere_else(self) -> None:
        window, folder = ast.parse("w = MainWindow()"), ast.parse("import tempfile")
        home = min(self._HOMES["MainWindow"])
        assert self._told([(home, window), ("tests/test_x.py", window)]) == [
            f"tests/test_x.py:1: {self._INSTEAD['MainWindow']}"]
        # a home is one for its own thing alone
        assert self._told([(home, folder)]) == [f"{home}:1: {self._INSTEAD['tempfile']}"]

    @staticmethod
    def _takers(modules: Iterable[Tuple[str, ast.AST]]) -> Dict[str, Set[str]]:
        """Who takes each name one test module hands to another."""
        takers: Dict[str, Set[str]] = {}
        for rel, tree in modules:
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("tests.test_"):
                    for alias in node.names:
                        takers.setdefault(f"{node.module}.{alias.name}", set()).add(rel)
        return takers

    def test_what_three_files_take_from_a_fourth_has_a_module_of_its_own(self) -> None:
        """Two may share it; what more of them need is a helper (tests/_*.py),
        and a change made there for one test is seen to be made for all."""
        takers = self._takers((rel, _source_cache.tree(rel)) for rel in _source_cache.files("tests"))
        assert {name: sorted(files) for name, files in takers.items()
                if len(files) >= self._A_HELPER_FROM} == {}

    def test_every_taker_is_counted_once(self) -> None:
        twice = ast.parse("from tests.test_a import x\ndef f():\n    from tests.test_a import x, y")
        assert self._takers([("b", twice), ("c", ast.parse("from tests.test_a import x"))]) == {
            "tests.test_a.x": {"b", "c"}, "tests.test_a.y": {"b"}}
        assert self._takers([("b", ast.parse("from tests._plots import x"))]) == {}

    @pytest.mark.parametrize("code, what", [
        ("import sys\nsys.path.insert(0, 'x')", "sys.path"),
        ("import tempfile", "tempfile"),
        ("from tempfile import mkdtemp", "tempfile"),
        ("class TestX(unittest.TestCase):\n    pass", "TestCase"),
        ("app = QApplication.instance() or QApplication([])", "QApplication"),
        ("w = main_window.MainWindow()", "MainWindow"),
        ("tab = HealthTab(AppContext(**parts))", "HealthTab"),
        ("w = MainWindow.__new__(MainWindow)", "MainWindow"),
        ("m = object.__new__(PlotManager)", "PlotManager")])
    def test_a_form_is_seen(self, code: str, what: str) -> None:
        assert [name for _line, name in self._made_again(ast.parse(code))] == [what]

    @pytest.mark.parametrize("code", [
        "from unittest.mock import patch", "QApplication.instance().processEvents()",
        "r = object.__new__(PlotRenderer)", "with main_window() as window:\n    pass",
        "text = 'sys.path.insert(0, root)'"])
    def test_what_is_no_means_is_not(self, code: str) -> None:
        assert self._made_again(ast.parse(code)) == []
