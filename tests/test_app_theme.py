"""Application colour-scheme pins.

The UI palette is light-only by design (``app.main.configure_application``):
table tints / validation backgrounds / HTML text colours in
``app/ui_theme.py`` are absolute values tuned for a light base, and
OS-scheme-following styles (``windows11``, ``Fusion``) would otherwise
swap the palette to dark under an OS dark theme and leave light text on
light tints.

Pins (discriminating-pin checklist):
- the function pins the LIGHT scheme on the application it is given
  (spy on a fake app: the offscreen platform ignores ``setColorScheme``,
  so the effect is not observable through Qt there);
- ``main()`` wires the function in, BEFORE the window is built
  (call-site != function);
- real-platform end-to-end (win32 only, subprocess): with Fusion under a
  simulated dark scheme the window palette is light after configure.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from PySide6.QtCore import Qt

from i18n_setup import available_locales

pytestmark = pytest.mark.usefixtures("qapp")


class TestConfigureApplication:

    def test_pins_light_color_scheme(self) -> None:
        from app.main import configure_application
        fake_app = mock.Mock()
        configure_application(fake_app)
        fake_app.styleHints.return_value.setColorScheme.assert_called_once_with(
            Qt.ColorScheme.Light)

    def test_sets_ui_font_from_theme_constants(self) -> None:
        from app.main import configure_application
        from app.ui_theme import UI_FONT_FAMILY, UI_FONT_SIZE_PT
        fake_app = mock.Mock()
        configure_application(fake_app)
        fake_app.setFont.assert_called_once()
        font = fake_app.setFont.call_args.args[0]
        assert (font.family(), font.pointSize()) == (UI_FONT_FAMILY, UI_FONT_SIZE_PT)


class TestMainWiring:

    def test_main_configures_app_before_building_window(self, monkeypatch) -> None:
        import app.main as m
        events: list = []
        fake_app = mock.Mock()
        fake_app.exec.return_value = 0
        for name in ("UnexpectedErrors", "StopInReach", "EndsFromOutside"):
            monkeypatch.setattr(m, name, mock.Mock())

        class _Win:
            def __init__(self) -> None:
                events.append("window")
                self.warning_indicator = mock.Mock()

            def something_is_on(self) -> bool:
                return False

            def _on_reset_all_clicked(self) -> None:
                pass

            def show(self) -> None:
                events.append("shown")

            def tell_of_the_config(self) -> None:
                events.append("told of the config")

            something_is_on = _on_reset_all_clicked = what_stands_on_the_tester = lambda self: None
            findChildren = lambda self, _kind: []
            everything_goes_off = everything_off_by_the_wire = lambda self: None
            closed = mock.Mock()

        monkeypatch.setattr(m, "_setup_logging", lambda: None)
        monkeypatch.setattr(m, "QApplication", lambda argv: fake_app)
        monkeypatch.setattr(m, "MainWindow", _Win)
        monkeypatch.setattr(
            m, "configure_application",
            lambda app: events.append(("configure", app)))
        monkeypatch.setattr(
            m, "translate_qt",
            lambda app, locale: events.append(("translate", app, locale)))
        monkeypatch.setattr(m, "StopInReach", mock.Mock())
        assert m.main() == 0
        assert events == [("configure", fake_app),
                          ("translate", fake_app, m._locale), "window",
                          # (a dialog over no window is of no program)
                          "shown", "told of the config"]


class TestTheWordsOfQt:
    """The buttons Qt puts into a dialog: "Cancel" and "Close" stood in
    English in the windows of every language."""

    @staticmethod
    def _texts() -> list:
        from PySide6.QtWidgets import QDialogButtonBox
        kinds = QDialogButtonBox.StandardButton
        box = QDialogButtonBox(kinds.Cancel | kinds.Close | kinds.Yes)
        return [box.button(kind).text().replace("&", "")
                for kind in (kinds.Cancel, kinds.Close, kinds.Yes)]

    @pytest.mark.parametrize("locale", available_locales())
    def test_they_are_those_of_the_language(self, qapp, locale: str) -> None:
        from app.main import translate_qt
        before = self._texts()
        translator = translate_qt(qapp, locale)
        try:
            assert translator is not None
            after = self._texts()
            assert (after == before) == (locale == "en")
            assert all(after)
        finally:
            qapp.removeTranslator(translator)
        assert self._texts() == before

    def test_a_language_qt_does_not_know_is_told(self, qapp, caplog) -> None:
        from app.main import translate_qt
        assert translate_qt(qapp, "xx") is None
        assert "'xx'" in caplog.text


_REAL_PLATFORM_PROBE = textwrap.dedent("""
    import sys
    sys.path.insert(0, {root!r})
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPalette
    from PySide6.QtWidgets import QApplication
    from app.main import configure_application
    app = QApplication([])
    # Simulate an OS dark theme on a scheme-following style.
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    app.setStyle("Fusion")
    app.processEvents()
    before = app.palette().color(QPalette.ColorRole.Window).lightnessF()
    configure_application(app)
    app.processEvents()
    after = app.palette().color(QPalette.ColorRole.Window).lightnessF()
    print(f"{{before:.3f}} {{after:.3f}}")
""")


@pytest.mark.skipif(sys.platform != "win32",
                    reason="real windows platform plugin required")
class TestRealPlatformPalette:

    def test_palette_is_light_after_configure_under_dark_scheme(self) -> None:
        env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
        env["QT_QPA_PLATFORM"] = "windows"
        res = subprocess.run(
            [sys.executable, "-c",
             _REAL_PLATFORM_PROBE.format(root=str(PROJECT_ROOT))],
            capture_output=True, text=True, env=env, timeout=120,
            cwd=str(PROJECT_ROOT),
        )
        if "no Qt platform plugin could be initialized" in res.stderr:
            pytest.skip("no desktop session for the windows platform plugin")
        assert res.returncode == 0, res.stderr
        before, after = (float(x) for x in res.stdout.split())
        # Precondition: the simulated dark scheme really darkened the
        # palette — otherwise the pin would pass on a style that ignores
        # schemes and prove nothing.
        assert before < 0.5, f"dark precondition not met: {before}"
        assert after > 0.5, f"palette still dark after configure: {after}"
