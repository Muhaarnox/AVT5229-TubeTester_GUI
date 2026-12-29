import logging
import logging.handlers
import os
import sys
from html import escape
from pathlib import Path
from typing import Any, Dict, Optional

from PySide6.QtCore import QEvent, QLibraryInfo, QLocale, QObject, QPoint, QThread, QTranslator
# the Qt namespace of QtGui is the one of QtCore plus the text helpers
from PySide6.QtGui import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QHeaderView,
    QMessageBox,
    QToolTip,
    QWidget,
)

# Initialise locale before any UI imports that call t()
import i18n_setup
from i18n_setup import t
from lm19.app_config import setting
from lm19.config import TOLD_BY_THE_WINDOW
from lm19.io_utils import RecordUnreadable, read_record

_cfg_path = Path(__file__).resolve().parent.parent / "config" / "app.json"


def _the_config() -> Dict[str, Any]:
    """``config/app.json``, for what is wanted before there is a window: the
    language and the log. What is wrong with the file the window says
    (``MainWindow.tell_of_the_config``)."""
    try:
        return read_record(_cfg_path)
    except RecordUnreadable:
        return {}


_locale = str(_the_config().get("locale") or "en")
i18n_setup.setup(_locale)

from app.ends_from_outside import EndsFromOutside
from app.main_window import MainWindow
from app.ui_theme import app_font
from app.unexpected import UnexpectedErrors, with_the_log
from app.stop_in_reach import StopInReach

log = logging.getLogger(__name__)


def _setup_logging() -> str:
    """Configure root logger: console + optional rotating file. Returned is
    why the file cannot be written, "" when it can: the log says it before
    anybody listens."""
    _app_root = Path(__file__).resolve().parent.parent
    cfg = _the_config()
    log_file = str(cfg.get("log_file") or "")
    # (a word that is no level the window names, ``tell_of_the_config``)
    level_of = logging.getLevelNamesMapping()
    log_level = level_of[setting("log_level", cfg.get("log_level"))]
    log_file_level = level_of.get(setting("log_file_level", cfg.get("log_file_level")), log_level)

    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Root logger level = minimum of console and file levels
    root = logging.getLogger()
    root.setLevel(min(log_level, log_file_level))

    # Console handler
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(log_level)
    console.setFormatter(fmt)
    root.addHandler(console)

    # File handler (rotating, 1 MB × 3 backups)
    if log_file:
        log_path = _app_root / log_file
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_h = logging.handlers.RotatingFileHandler(
                str(log_path), maxBytes=1_000_000, backupCount=3, encoding="utf-8",
            )
        except OSError as exc:
            said = f"The log is not written into a file: {log_path} ({exc})"
            logging.getLogger(__name__).warning(said)
            return said
        file_h.setLevel(log_file_level)
        file_h.setFormatter(fmt)
        root.addHandler(file_h)
    return ""


class _StartupWarningCollector(logging.Handler):
    """Collect WARNING+ records emitted while MainWindow constructs
    (config / calibration / lamp DB / tube_params loads) so they can be
    surfaced in the status-bar warning indicator — per the failure-visibility
    rule, the log alone is not a user-facing channel."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list = []

    def emit(self, record: logging.LogRecord) -> None:
        if not getattr(record, TOLD_BY_THE_WINDOW, False):
            self.messages.append(record.getMessage())


class WrappedToolTips(QObject):
    """Shows a tooltip written as plain text the way Qt shows rich
    text: wrapped. Plain text is drawn in one line per paragraph, and a
    tooltip that explains something ran across the whole screen."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.ToolTip or not isinstance(
                watched, QWidget):
            return False
        view = watched.parent()
        text = (_tooltip_of_a_cell(view, event.pos())
                if isinstance(view, QAbstractItemView) and watched is view.viewport()
                else watched.toolTip())
        if not text or Qt.mightBeRichText(text):
            return False
        QToolTip.showText(event.globalPos(), wrapped_tooltip(text), watched)
        return True


class WheelNeedsAClick(QObject):
    """The wheel turns a figure or a choice only in the field the user has
    clicked into; over any other it scrolls the page, as over the rest of it.

    Qt gives a field the focus by the wheel itself, before the field hears of
    it, and turns it: a notch over the heater voltage on the way down the page
    put 6.4 V on a cold tube, five more 6.9; over the list of tubes it changed
    the tube in the middle of its warm-up."""

    FIELDS = (QAbstractSpinBox, QComboBox)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind == QEvent.Type.Wheel:
            if isinstance(watched, self.FIELDS) and not watched.hasFocus():
                # (not taken: Qt hands it on to what the field lies on)
                event.ignore()
                return True
        elif kind == QEvent.Type.Polish and isinstance(watched, self.FIELDS):
            if watched.focusPolicy() == Qt.FocusPolicy.WheelFocus:
                watched.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        return False


class TabLeavesATable(QObject):
    """The Tab key goes from a table on to the next field, as from any other.
    Qt keeps it for the cells, which the arrows go through as well, and by the
    keyboard there was no way out of a table."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Polish and isinstance(watched, QAbstractItemView):
            watched.setTabKeyNavigation(False)
        return False


def _tooltip_of_a_cell(view: QAbstractItemView, pos: QPoint) -> str:
    """The tooltip under the cursor in a table, a tree or a list: their cells
    and headings have theirs in the model, and the view itself has none."""
    model, role = view.model(), Qt.ItemDataRole.ToolTipRole
    if model is None:
        return ""
    if isinstance(view, QHeaderView):
        section = view.logicalIndexAt(pos)
        told = (model.headerData(section, view.orientation(), role)
                if section >= 0 else None)
    else:
        index = view.indexAt(pos)
        told = index.data(role) if index.isValid() else None
    return told if isinstance(told, str) else ""


def wrapped_tooltip(text: str) -> str:
    """Plain tooltip text as rich text that says the same: its line
    breaks kept, its characters taken literally."""
    return "<qt>" + escape(text).replace("\n", "<br>") + "</qt>"


def configure_application(app: QApplication) -> None:
    """Application-wide look: font + a fixed LIGHT color scheme, figures with a
    point.

    The UI palette is designed light-only: table tints, validation
    backgrounds and HTML text colors in ``app/ui_theme.py`` are absolute
    values tuned for a light base. Styles that honour the OS color scheme
    (``windows11``, ``Fusion``) would otherwise swap the palette to dark
    under an OS dark theme and leave light text on light tints. Pinning
    the scheme keeps every widget on the palette the colors were made
    for, on every Windows version.

    The program writes a point in its texts, its plots and its files; Qt wrote
    the sign of the language of Windows into the fields and the tables, and
    "8,00 kΩ" stood beside "8.0 kΩ". (Typed, a comma is taken as well:
    ``widget_factory.NumberField``.)
    """
    QLocale.setDefault(QLocale.c())
    app.setFont(app_font())
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    # an object does not own the filters installed on it: the
    # application keeps these alive itself
    app.wrapped_tooltips = WrappedToolTips()
    app.wheel_needs_a_click = WheelNeedsAClick()
    app.tab_leaves_a_table = TabLeavesATable()
    for habit in (app.wrapped_tooltips, app.wheel_needs_a_click, app.tab_leaves_a_table):
        app.installEventFilter(habit)


def translate_qt(app: QApplication, locale: str) -> Optional[QTranslator]:
    """Qt's own words in the language of the interface: the buttons of its
    dialogs ("Cancel", "Close", "Yes") and what its windows say. The files
    come with Qt; a language it has none for keeps them in English (and
    ``None`` is returned)."""
    translator = QTranslator(app)
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load(f"qtbase_{locale.replace('-', '_')}", folder):
        app.installTranslator(translator)
        return translator
    logging.getLogger(__name__).warning(
        "Qt has no translation of its own words for locale %r in %s: the "
        "standard buttons stay in English", locale, folder)
    return None


def main() -> int:
    no_log = _setup_logging()
    app = QApplication(sys.argv)
    errors = UnexpectedErrors(app)
    errors.install()
    configure_application(app)
    translate_qt(app, _locale)
    collector = _StartupWarningCollector()
    logging.getLogger().addHandler(collector)
    try:
        window = MainWindow()
    except Exception as exc:
        # (the errors above are told by an event loop, and there is none yet)
        log.critical("The window cannot be built", exc_info=True)
        QMessageBox.critical(None, t("msg.Unexpected_title"), with_the_log(
            t("msg.Unexpected_at_start", error=f"{type(exc).__name__}: {exc}")))
        return 1
    finally:
        logging.getLogger().removeHandler(collector)
    errors.of_the_tester = window.what_stands_on_the_tester
    window.closed.connect(errors.put_away)
    StopInReach(app, window.something_is_on, window._on_reset_all_clicked)
    EndsFromOutside(app, is_on=window.something_is_on, stop=window.everything_goes_off,
                    by_the_wire=window.everything_off_by_the_wire)
    window.warning_indicator.tell_of_the_start([no_log, *collector.messages] if no_log else collector.messages)
    window.show()
    window.tell_of_the_config()
    code = app.exec()
    if any(thread.isRunning() for thread in window.findChildren(QThread)):
        # The fit of a model cannot be broken off, and the dialog that asked
        # for it is closed. The tester has been seen to and all is on the disk:
        # destroyed under way, such a thread aborts the process.
        log.info("The program ends over a fit that still goes on")
        logging.shutdown()
        os._exit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
