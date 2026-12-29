"""The "View" window: how the line plots are drawn, chosen live.

The controls of the look of the 2D, Transfer and Curves plots stand in a
window that stays open beside them: lines and markers, curve labels,
colours, grid and text size, legend, and the presets that set a whole
look in one click. Four things can go wrong apart from one another, and
each is pinned here on its own:

* the look as data (``lm19.plot_look``) — its vocabulary, its presets
  and what a settings file keeps of it;
* the window (``app.plot_style_dialog``) — what its controls read;
* the renderer — what a choice does to the three plots;
* the wiring — a choice made in the window reaches the renderer, and a
  settings file brings the choices back.
"""

from __future__ import annotations

import html
import inspect
import json
import logging
import re
from dataclasses import fields, replace
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import MagicMock

import pyqtgraph as pg
import pytest

from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGraphicsColorizeEffect,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
)

from app.main_window_builders import MainWindowBuilders
from app.plot_manager import PlotManager
from app.plot_style_dialog import (
    COLOR_MAPS,
    GRID_KEYS,
    LABEL_DETAIL_KEYS,
    LEGEND_CORNER_KEYS,
    PRESET_KEYS,
    TUBE_PALETTE_KEYS,
    PlotStyleDialog,
)
from app.plotting import PlotRenderer
from app.plotting.curve_labels import _SHARED_MARGIN_PX, labelled_title
from app.plotting.line_plot import SeriesShown
from app.plotting.plot_2d import SCAN_SYMBOL_SIZE
from app.plotting.legend import (
    LEGEND_GAP_PX,
    place_legend,
    series_captions,
    styled_legend,
)
from app.ui_theme import UI_FONT_FAMILY
from i18n_setup import t
from lm19 import plot_style
from lm19.app_config import AppConfig
from lm19.constants import TOPOLOGY_PENTODE
from lm19.label_formats import curve_end_label, slice_label
from lm19.plot_look import (
    CONFIG_LABEL,
    CONFIG_PREFIX,
    CORNER_BOTTOM_LEFT,
    CORNER_BOTTOM_RIGHT,
    CORNER_TOP_LEFT,
    CORNER_TOP_RIGHT,
    GRID_ALPHAS,
    GRID_LIGHT,
    GRID_NORMAL,
    GRID_OFF,
    GRID_STRONG,
    LABEL_DETAIL_NAMED,
    LABEL_DETAIL_NUMBER,
    LABEL_DETAIL_UNIT,
    LABEL_DETAILS,
    LEGEND_CORNERS,
    LOOK_PRESETS,
    MARKER_EVERY_MAX,
    PRESET_PRINT_BW,
    PRESET_PRINT_COLOR,
    PRESET_SCREEN,
    TUBE_PALETTE_COLOR_BLIND,
    TUBE_PALETTE_GREY,
    TUBE_PALETTE_STANDARD,
    TUBE_PALETTES,
    LookPreset,
    PlotLook,
    ViewDefaults,
    look_preset,
    view_defaults,
)
from lm19.plot_style import (
    DEFAULT_GRID_ALPHA,
    DEFAULT_LINE_WIDTH,
    LINE_WIDTH_MAX,
    LINE_WIDTH_MIN,
    MARKER_OUTLINE_WIDTH,
    SERIES_MARKERS,
    PLOT_FONT_PT,
    PLOT_FONT_PT_MAX,
    PLOT_FONT_PT_MIN,
    PLOT_TITLE_EXTRA_PT,
    PRINT_LINE_WIDTH,
    PRINT_MARKER_SIZE,
    PRINT_SCALE_KEPT_SHARE,
    SERIES_MARKER_SIZE,
    SERIES_MARKER_SIZE_MAX,
    SERIES_MARKER_SIZE_MIN,
    SERIES_PALETTE,
    SERIES_PEN_STYLE_COUNT,
    level_shades,
)
from tests._ui_probe import tooltip_complaints
from tests._operator_files import REAL_VIEW_CONFIG_PATH
from tests._main_window import main_window
from tests._plots import (
    AskedLabel, Drawings, OneCurve, asked_labels, curves_of, curves_on, lines_of, plot_manager, texts_on,
)

# ── module local constants ──
UG1_LEVELS_V = (-8.0, -6.0, -4.0)
# seven steps: a marker at every third point stands at three of them
UA_STEPS_V = (50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0)
SCREENS_V = (150.0, 200.0, 250.0)
TUBE_A, TUBE_B = 1, 2
LABELS = {TUBE_A: "run one", TUBE_B: "run two"}
TUBES = {TUBE_A: "EL84 E1", TUBE_B: "EL84 E2"}
MODES = {TUBE_A: TOPOLOGY_PENTODE, TUBE_B: TOPOLOGY_PENTODE}
MARKER_SIZE = 9
EVERY_THIRD = 3
OTHER_FONT_PT = 12
OTHER_WIDTH = 3.5
PERCENT = 100
# A look with every choice away from what the program starts with.
OTHER_LOOK = PlotLook(
    labels=False, label_detail=LABEL_DETAIL_NAMED, label_levels=False,
    marker_every=EVERY_THIRD, marker_hollow=True, scale_cut=True,
    tube_palette=TUBE_PALETTE_GREY, grid=GRID_STRONG,
    legend_corner=CORNER_BOTTOM_RIGHT, legend_names=True,
    font_pt=OTHER_FONT_PT, grey_preview=True)
CHOICES = tuple(item.name for item in fields(PlotLook))
# Defaults of the window with every one of them away from the program's.
OTHER_DEFAULTS = ViewDefaults(
    look=replace(OTHER_LOOK, grey_preview=False), line_width=OTHER_WIDTH,
    overlay_style=2, markers=True, marker_size=SERIES_MARKER_SIZE_MAX,
    colormap=COLOR_MAPS[2])
# a line thinner than that of a print
THIN_WIDTH = 1.0
# the one choice a settings file does not keep
NOT_KEPT = "grey_preview"
# the choices that are words, each with its vocabulary
VOCABULARIES = {
    "label_detail": LABEL_DETAILS,
    "tube_palette": tuple(TUBE_PALETTES),
    "grid": tuple(GRID_ALPHAS),
    "legend_corner": LEGEND_CORNERS,
}
# choice of the look -> the control of the window that holds it
CONTROLS = {
    "labels": "labels_cb",
    "label_detail": "label_detail",
    "label_levels": "label_levels_cb",
    "marker_every": "marker_every",
    "marker_hollow": "marker_hollow_cb",
    "scale_cut": "scale_cut_cb",
    "tube_palette": "tube_palette",
    "grid": "grid_combo",
    "legend_corner": "legend_corner",
    "legend_names": "legend_names_cb",
    "font_pt": "font_spin",
    "grey_preview": "grey_cb",
}
# the choice lists: the control, the i18n keys of its items
LISTS = {
    "label_detail": LABEL_DETAIL_KEYS,
    "tube_palette": TUBE_PALETTE_KEYS,
    "grid": GRID_KEYS,
    "legend_corner": LEGEND_CORNER_KEYS,
}
LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"
DEFAULT_LOCALE = "en"
I18N_KEY = re.compile(r'"((?:plot|tip)\.[A-Za-z0-9_]+)"')
# a window taller than this does not fit a laptop screen with its
# title bar and task bar
MAX_WINDOW_HEIGHT_PX = 600
PLOT_SIZE_PX = (900, 600)
NOT_A_WORD = "no such word"
# the shares of red, green and blue in the grey of a colour (the luma
# of a standard-definition picture), and a step of grey an eye tells
GREY_WEIGHTS = (0.299, 0.587, 0.114)
GREY_STEP_SEEN = 20.0


def _pentode(sid: int, gain: float = 1.0) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": screen, "series_id": sid,
             "ia": gain * (20.0 + ug1 * 2.0 + screen / 25.0 + ua / 100.0)}
            for screen in SCREENS_V for ug1 in UG1_LEVELS_V
            for ua in UA_STEPS_V]


TWO_TUBES = _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9)


@pytest.fixture(autouse=True)
def _the_config_of_the_project_is_left_alone():
    """The window has a button that writes a config file: no test of
    this file may let it reach the config of the project."""
    folder = Path(__file__).resolve().parents[1] / "config"
    before = {item.name: item.read_bytes()
              for item in sorted(folder.glob("*.json"))}
    yield
    assert {item.name: item.read_bytes()
            for item in sorted(folder.glob("*.json"))} == before


@pytest.fixture
def renderer(qapp: QApplication) -> PlotRenderer:
    plots = [pg.PlotWidget() for _ in range(4)]
    for plot in plots:
        plot.resize(*PLOT_SIZE_PX)
    built = PlotRenderer(plots[0], plots[1], pg.ImageItem(),
                         transfer_plot=plots[2], curves_plot=plots[3])
    built.configure_base()
    return built


@pytest.fixture
def dialog(qapp: QApplication) -> PlotStyleDialog:
    return PlotStyleDialog()


def _draw(renderer: PlotRenderer, points: List[Dict], *, families: bool,
          markers: bool = False, hidden: bool = False,
          colors: Optional[Dict[int, str]] = None,
          track: Optional[set] = None, first_style: int = 0) -> None:
    """The three line plots, drawn as the plot manager draws them."""
    renderer.track_sids = set(track or ())
    series = SeriesShown(labels=LABELS, tubes=TUBES, modes=MODES, following=set(track or ()), colors=colors,
                         families=families, pen_style=first_style, markers=markers, marker_size=MARKER_SIZE,
                         legend_hidden=hidden)
    renderer.render_plot_2d(points, series)
    renderer.render_transfer(points, series)
    renderer.render_curves(points, "Ia", "Ua", series)


def _line_plots(renderer: PlotRenderer) -> List[pg.PlotWidget]:
    return [renderer.plot, renderer.transfer_plot, renderer.curves_plot]


def _labels(renderer: PlotRenderer, plot: pg.PlotWidget) -> List[AskedLabel]:
    """Every curve label a plot is to have, placed or not."""
    return asked_labels(plot)


def _texts(renderer: PlotRenderer, plot: pg.PlotWidget) -> set:
    return {label.text for label in _labels(renderer, plot)}


def _every_third(curve: OneCurve) -> bool:
    """A curve carries one symbol size at every third point and none
    between."""
    sizes = curve.opts["symbolSize"]
    if not isinstance(sizes, list):
        return False
    shown = {size for index, size in enumerate(sizes)
             if index % EVERY_THIRD == 0}
    between = {size for index, size in enumerate(sizes)
               if index % EVERY_THIRD != 0}
    return len(shown) == 1 and min(shown) > 0 and between == {0}


def _live_curve(renderer: PlotRenderer, *, families: bool = False) -> OneCurve:
    """One curve of a running scan, drawn the way a scan draws it: the
    curve of the highest screen level, at the light end of the scale."""
    points = _pentode(0)
    ug1, screen = UG1_LEVELS_V[0], max(SCREENS_V)
    curve = [point for point in points
             if point["ug1"] == ug1 and point["ug2"] == screen]
    renderer.on_2d.start_anew()
    renderer.render_curve_incremental(
        curve, points, {"ug1": ug1, "ug2": screen}, families, set())
    (drawn,) = curves_on(renderer.plot)
    return drawn


def _plain(markup: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def _title(plot: pg.PlotWidget) -> str:
    return _plain(plot.getPlotItem().titleLabel.text)


def _legend_lines(plot: pg.PlotWidget) -> List[str]:
    return [_plain(label.text)
            for _sample, label in plot.getPlotItem().legend.items]


def _choose(dialog: PlotStyleDialog, choice: str, value: object) -> None:
    """Make a choice the way a user does: through its control."""
    control = getattr(dialog, CONTROLS[choice])
    if isinstance(control, QCheckBox):
        control.setChecked(value)
    elif isinstance(control, QComboBox):
        index = control.findData(value)
        assert index >= 0, (choice, value)
        control.setCurrentIndex(index)
    else:
        control.setValue(value)


def _listen(dialog: PlotStyleDialog) -> List[int]:
    said: List[int] = []
    dialog.changed.connect(lambda: said.append(1))
    return said


def _with(**choices: object) -> PlotLook:
    return replace(PlotLook(), **choices)


def _config(defaults: ViewDefaults = OTHER_DEFAULTS,
            **other: object) -> AppConfig:
    """An application config that asks for ``defaults`` — with the
    values of ``other`` in the place of some of them."""
    values = {CONFIG_PREFIX + name: value
              for name, value in defaults.look.to_settings().items()}
    values.update({CONFIG_PREFIX + item.name: getattr(defaults, item.name)
                   for item in fields(ViewDefaults) if item.name != "look"})
    values.update({CONFIG_PREFIX + name: value
                   for name, value in other.items()})
    return AppConfig(**values)


def _named(caplog: pytest.LogCaptureFixture, name: str) -> bool:
    """A warning names the file of the defaults and its key ``name``."""
    return any(f"{CONFIG_LABEL}.json" in record.getMessage()
               and f" {name} = " in record.getMessage()
               for record in caplog.records
               if record.levelno >= logging.WARNING)


def _grey_of(color) -> float:
    """The grey a black-and-white printer gives a colour, 0…255."""
    return sum(weight * channel for weight, channel
               in zip(GREY_WEIGHTS, color.getRgb()[:3]))


# ── the look as data ──────────────────────────────────────────────────

class TestTheLook:

    def test_the_other_look_differs_in_every_choice(self) -> None:
        """What the pins below lean on: a choice left at its default
        would make "it was read" and "it was dropped" look alike."""
        default = PlotLook()
        assert [name for name in CHOICES
                if getattr(OTHER_LOOK, name) == getattr(default, name)] == []

    def test_every_word_choice_has_its_vocabulary(self) -> None:
        default = PlotLook()
        words = {name for name in CHOICES
                 if isinstance(getattr(default, name), str)}
        assert words == set(VOCABULARIES)
        for name, vocabulary in VOCABULARIES.items():
            assert getattr(default, name) in vocabulary
            assert len(set(vocabulary)) == len(vocabulary) > 1

    def test_a_palette_per_word(self) -> None:
        assert PlotLook().palette() == list(SERIES_PALETTE)
        for word, colors in TUBE_PALETTES.items():
            assert _with(tube_palette=word).palette() == colors
        assert len({tuple(colors) for colors in TUBE_PALETTES.values()}) == (
            len(TUBE_PALETTES))

    def test_the_palette_handed_out_is_a_copy(self) -> None:
        look = PlotLook()
        look.palette().clear()
        assert look.palette() == list(SERIES_PALETTE)

    def test_the_grey_palette_has_no_colour_in_it(self) -> None:
        for color in TUBE_PALETTES[TUBE_PALETTE_GREY]:
            red, green, blue, _alpha = pg.mkColor(color).getRgb()
            assert red == green == blue, color
        assert any(len(set(pg.mkColor(color).getRgb()[:3])) > 1
                   for color in TUBE_PALETTES[TUBE_PALETTE_COLOR_BLIND])

    def test_only_the_standard_palette_follows_the_table(self) -> None:
        for word in TUBE_PALETTES:
            assert _with(tube_palette=word).tubes_follow_their_table() is (
                word == TUBE_PALETTE_STANDARD)

    def test_the_grid_grows_darker_word_by_word(self) -> None:
        alphas = [_with(grid=word).grid_alpha()
                  for word in (GRID_OFF, GRID_LIGHT, GRID_NORMAL,
                               GRID_STRONG)]
        assert alphas[0] is None
        assert 0.0 < alphas[1] < alphas[2] < alphas[3] <= 1.0
        assert alphas[2] == DEFAULT_GRID_ALPHA
        assert PlotLook().grid == GRID_NORMAL


class TestTheLookInASettingsFile:

    def test_all_of_it_is_kept_but_the_preview(self) -> None:
        kept = OTHER_LOOK.to_settings()
        assert set(kept) == set(CHOICES) - {NOT_KEPT}
        assert all(kept[name] == getattr(OTHER_LOOK, name) for name in kept)
        # ... as plain values a JSON file takes
        assert json.loads(json.dumps(kept)) == kept

    def test_a_look_comes_back_from_what_was_kept(self) -> None:
        assert PlotLook.from_settings(OTHER_LOOK.to_settings()) == replace(
            OTHER_LOOK, grey_preview=False)

    def test_the_preview_is_not_taken_from_a_file(self) -> None:
        """A window that opened grey would read as broken."""
        stored = {**OTHER_LOOK.to_settings(), NOT_KEPT: True}
        assert PlotLook.from_settings(stored).grey_preview is False

    @pytest.mark.parametrize("stored", [None, [], "look", 3])
    def test_what_is_not_a_look_gives_the_default(self, stored) -> None:
        assert PlotLook.from_settings(stored) == PlotLook()

    def test_a_missing_choice_keeps_its_default(self) -> None:
        assert PlotLook.from_settings({"grid": GRID_STRONG}) == _with(
            grid=GRID_STRONG)
        assert PlotLook.from_settings({}) == PlotLook()

    def test_an_unknown_key_is_ignored(self) -> None:
        stored = {**OTHER_LOOK.to_settings(), "of another version": 1}
        assert PlotLook.from_settings(stored) == replace(
            OTHER_LOOK, grey_preview=False)

    @pytest.mark.parametrize("name", sorted(set(CHOICES) - {NOT_KEPT}))
    def test_a_value_of_another_type_keeps_the_default(
            self, name: str) -> None:
        default = getattr(PlotLook(), name)
        # the neighbour type a loose check lets through: a flag for a
        # number, a number for a flag
        wrong = {bool: 1, int: True, str: 5}[type(default)]
        stored = {**OTHER_LOOK.to_settings(), name: wrong}
        look = PlotLook.from_settings(stored)
        assert getattr(look, name) == default
        assert type(getattr(look, name)) is type(default)
        # the other choices are read all the same
        for other in set(CHOICES) - {name, NOT_KEPT}:
            assert getattr(look, other) == getattr(OTHER_LOOK, other)

    @pytest.mark.parametrize("name", sorted(VOCABULARIES))
    def test_a_word_outside_its_vocabulary_keeps_the_default(
            self, name: str) -> None:
        stored = {**OTHER_LOOK.to_settings(), name: NOT_A_WORD}
        assert getattr(PlotLook.from_settings(stored), name) == getattr(
            PlotLook(), name)
        for word in VOCABULARIES[name]:
            stored[name] = word
            assert getattr(PlotLook.from_settings(stored), name) == word

    @pytest.mark.parametrize("name, low, high", [
        ("marker_every", 1, MARKER_EVERY_MAX),
        ("font_pt", PLOT_FONT_PT_MIN, PLOT_FONT_PT_MAX),
    ])
    def test_a_number_is_held_in_the_range_of_its_control(
            self, name: str, low: int, high: int) -> None:
        for stored, held in ((low - 1, low), (low, low), (high, high),
                             (high + 1, high)):
            assert getattr(PlotLook.from_settings({name: stored}),
                           name) == held

    def test_every_number_choice_has_its_range_pinned(self) -> None:
        default = PlotLook()
        numbers = {name for name in CHOICES
                   if type(getattr(default, name)) is int}
        assert numbers == {"marker_every", "font_pt"}


class TestTheDefaultsOfTheConfig:
    """The defaults of the "View" window come from a config file of
    their own, ``config/view.json`` (fields ``view_*`` of the
    application config)."""

    def test_a_config_that_says_nothing_gives_the_programs_own(self) -> None:
        assert view_defaults(AppConfig()) == ViewDefaults()
        assert ViewDefaults().look == PlotLook()

    def test_every_default_has_its_config_field(self) -> None:
        names = ({item.name for item in fields(PlotLook)} - {NOT_KEPT}) | (
            {item.name for item in fields(ViewDefaults)} - {"look"})
        in_config = {item.name for item in fields(AppConfig)
                     if item.name.startswith(CONFIG_PREFIX)}
        assert in_config == {CONFIG_PREFIX + name for name in names}

    def test_the_defaults_have_a_file_of_their_own(self) -> None:
        from lm19 import app_config

        for name in ViewDefaults().to_config():
            assert app_config.config_file_and_key(name) == (
                CONFIG_LABEL, name[len(CONFIG_PREFIX):])
        # the upper end of the current axis is no part of the look and
        # stays where it was
        assert app_config.config_file_and_key("plot_ia_max") == (
            "app", "plot_ia_max")
        real = REAL_VIEW_CONFIG_PATH()
        assert (real.parent.name, real.name) == (
            "config", f"{CONFIG_LABEL}.json")
        assert real.parent == LOCALES_DIR.parent / "config"

    def test_the_tests_are_pointed_away_from_the_file_of_the_operator(
            self) -> None:
        """The file is written when the operator saves a look: a suite
        that read it would pass or fail with what was saved."""
        from lm19 import app_config

        place = app_config.view_config_path()
        assert place != REAL_VIEW_CONFIG_PATH()
        assert not place.exists()
        assert view_defaults(app_config.load_app_config()) == ViewDefaults()

    def test_the_defaults_go_back_into_config_fields(self) -> None:
        values = OTHER_DEFAULTS.to_config()
        assert set(values) == {item.name for item in fields(AppConfig)
                               if item.name.startswith(CONFIG_PREFIX)}
        assert view_defaults(AppConfig(**values)) == OTHER_DEFAULTS
        assert CONFIG_PREFIX + NOT_KEPT not in values

    def test_the_other_defaults_differ_in_every_one(self) -> None:
        own = ViewDefaults()
        assert [item.name for item in fields(ViewDefaults)
                if getattr(OTHER_DEFAULTS, item.name)
                == getattr(own, item.name)] == []

    def test_the_config_gives_every_default(
            self, caplog: pytest.LogCaptureFixture) -> None:
        assert view_defaults(_config()) == OTHER_DEFAULTS
        # ... and a usable config is taken in silence
        assert [record for record in caplog.records
                if record.levelno >= logging.WARNING] == []

    @pytest.mark.parametrize("name", sorted(VOCABULARIES))
    def test_a_word_outside_its_vocabulary_is_not_used(
            self, name: str, caplog: pytest.LogCaptureFixture) -> None:
        got = view_defaults(_config(**{name: NOT_A_WORD}))
        assert getattr(got.look, name) == getattr(PlotLook(), name)
        # the rest of the config is taken all the same
        assert replace(got, look=replace(
            got.look, **{name: getattr(OTHER_DEFAULTS.look, name)})) == (
                OTHER_DEFAULTS)
        assert _named(caplog, name)
        assert any(NOT_A_WORD in record.getMessage()
                   for record in caplog.records)

    @pytest.mark.parametrize("name, bad", [
        ("line_width", LINE_WIDTH_MAX + 1.0),
        ("line_width", LINE_WIDTH_MIN / 2.0),
        ("overlay_style", SERIES_PEN_STYLE_COUNT),
        ("overlay_style", -1),
        ("marker_size", SERIES_MARKER_SIZE_MAX + 1),
        ("marker_size", SERIES_MARKER_SIZE_MIN - 1),
        ("colormap", NOT_A_WORD),
    ])
    def test_a_value_out_of_its_range_is_not_used(
            self, name: str, bad: object,
            caplog: pytest.LogCaptureFixture) -> None:
        got = view_defaults(_config(**{name: bad}))
        assert getattr(got, name) == getattr(ViewDefaults(), name)
        assert replace(got, **{name: getattr(OTHER_DEFAULTS, name)}) == (
            OTHER_DEFAULTS)
        assert _named(caplog, name)

    @pytest.mark.parametrize("name, low, high", [
        ("line_width", LINE_WIDTH_MIN, LINE_WIDTH_MAX),
        ("overlay_style", 0, SERIES_PEN_STYLE_COUNT - 1),
        ("marker_size", SERIES_MARKER_SIZE_MIN, SERIES_MARKER_SIZE_MAX),
    ])
    def test_the_ends_of_a_range_are_used(
            self, name: str, low: object, high: object,
            caplog: pytest.LogCaptureFixture) -> None:
        for value in (low, high):
            assert getattr(view_defaults(_config(**{name: value})),
                           name) == value
        assert not _named(caplog, name)

    def test_a_number_of_the_look_is_held_in_its_range_and_named(
            self, caplog: pytest.LogCaptureFixture) -> None:
        got = view_defaults(_config(font_pt=PLOT_FONT_PT_MAX + 5,
                                    marker_every=0))
        assert (got.look.font_pt, got.look.marker_every) == (
            PLOT_FONT_PT_MAX, 1)
        assert _named(caplog, "font_pt") and _named(caplog, "marker_every")

    def test_the_markers_switch_is_taken(self) -> None:
        for asked in (False, True):
            assert view_defaults(_config(markers=asked)).markers is asked

    def test_the_line_styles_counted_are_those_drawn(self) -> None:
        from app.plot_style_dialog import OVERLAY_PEN_GLYPHS
        from app.plotting.line_style import SERIES_PEN_STYLES

        assert SERIES_PEN_STYLE_COUNT == len(SERIES_PEN_STYLES) == len(
            OVERLAY_PEN_GLYPHS)

    def test_the_colour_maps_of_the_window_are_those_of_the_config(
            self) -> None:
        """The window offers the maps the config may name, all of them and
        no other: one of its own would be refused at the next start."""
        assert COLOR_MAPS == plot_style.COLOR_MAPS
        assert [view_defaults(_config(colormap=name)).colormap
                for name in COLOR_MAPS] == list(COLOR_MAPS)
        assert ViewDefaults().colormap == COLOR_MAPS[0]


class TestWhatAPrintTakesFromItsPreset:

    @pytest.mark.parametrize("name", LOOK_PRESETS)
    def test_the_colours_of_the_tubes_and_the_cut_of_the_scale(
            self, name: str) -> None:
        preset = look_preset(name)
        assert preset.for_print(OTHER_LOOK) == replace(
            OTHER_LOOK, scale_cut=preset.look.scale_cut,
            tube_palette=preset.look.tube_palette)

    def test_a_black_and_white_print_of_the_starting_look(self) -> None:
        printed = look_preset(PRESET_PRINT_BW).for_print(PlotLook())
        assert printed == _with(scale_cut=True,
                                tube_palette=TUBE_PALETTE_GREY)
        # the labels stay bare numbers: the user did not ask for units
        assert printed.label_detail == LABEL_DETAIL_NUMBER
        assert printed != look_preset(PRESET_PRINT_BW).over(PlotLook())


class TestThePresets:

    def test_the_screen_is_what_the_program_starts_with(self) -> None:
        assert look_preset(PRESET_SCREEN) == LookPreset(
            DEFAULT_LINE_WIDTH, False, SERIES_MARKER_SIZE, PlotLook())

    def test_a_colour_print(self) -> None:
        preset = look_preset(PRESET_PRINT_COLOR)
        assert (preset.line_width, preset.markers, preset.marker_size) == (
            PRINT_LINE_WIDTH, True, PRINT_MARKER_SIZE)
        assert preset.look == _with(label_detail=LABEL_DETAIL_UNIT)
        # thicker and larger than on the screen
        assert PRINT_LINE_WIDTH > DEFAULT_LINE_WIDTH
        assert SERIES_MARKER_SIZE < PRINT_MARKER_SIZE <= (
            SERIES_MARKER_SIZE_MAX)

    def test_a_black_and_white_print(self) -> None:
        preset = look_preset(PRESET_PRINT_BW)
        assert (preset.line_width, preset.markers, preset.marker_size) == (
            PRINT_LINE_WIDTH, True, PRINT_MARKER_SIZE)
        assert preset.look == _with(
            label_detail=LABEL_DETAIL_UNIT, scale_cut=True,
            tube_palette=TUBE_PALETTE_GREY)

    def test_every_preset_is_a_look_of_its_own(self) -> None:
        assert len({look_preset(name) for name in LOOK_PRESETS}) == (
            len(LOOK_PRESETS))

    def test_an_unknown_preset_is_an_error(self) -> None:
        with pytest.raises(ValueError):
            look_preset(NOT_A_WORD)


# ── the window ────────────────────────────────────────────────────────

class TestTheWindowShowsWhatTheProgramStartsWith:

    def test_its_controls_read_the_starting_look(
            self, dialog: PlotStyleDialog) -> None:
        """A list stands at its first word until told: the grid list
        read "off" while the plots were drawn with the usual grid."""
        assert dialog.look() == PlotLook()

    def test_the_controls_the_main_window_wires(
            self, dialog: PlotStyleDialog) -> None:
        assert dialog.line_width.value() == DEFAULT_LINE_WIDTH
        assert dialog.overlay_pen_style.currentIndex() == 0
        assert not dialog.markers_cb.isChecked()
        assert dialog.marker_size.value() == SERIES_MARKER_SIZE
        assert dialog.cmap_combo.currentText() == COLOR_MAPS[0]
        assert [dialog.cmap_combo.itemText(index)
                for index in range(dialog.cmap_combo.count())] == list(
                    COLOR_MAPS)
        assert not dialog.lock_cb.isChecked()

    def test_the_ranges_of_the_number_fields(
            self, dialog: PlotStyleDialog) -> None:
        assert (dialog.font_spin.minimum(), dialog.font_spin.maximum()) == (
            PLOT_FONT_PT_MIN, PLOT_FONT_PT_MAX)
        assert PLOT_FONT_PT_MIN < PLOT_FONT_PT < PLOT_FONT_PT_MAX
        assert (dialog.marker_every.minimum(),
                dialog.marker_every.maximum()) == (1, MARKER_EVERY_MAX)

    def test_it_fits_a_laptop_screen(self, dialog: PlotStyleDialog) -> None:
        """Its sections stand in two columns: one under another they
        made a window taller than the screen it is used on."""
        assert 0 < dialog.sizeHint().height() <= MAX_WINDOW_HEIGHT_PX


class TestTheWindowOpensWithTheDefaultsGiven:

    @staticmethod
    def _beside_the_look(dialog: PlotStyleDialog) -> tuple:
        return (dialog.line_width.value(),
                dialog.overlay_pen_style.currentIndex(),
                dialog.markers_cb.isChecked(), dialog.marker_size.value(),
                dialog.cmap_combo.currentText())

    WANTED = (OTHER_WIDTH, 2, True, SERIES_MARKER_SIZE_MAX, COLOR_MAPS[2])

    def test_its_controls_read_them(self, qapp: QApplication) -> None:
        dialog = PlotStyleDialog(defaults=OTHER_DEFAULTS)
        assert dialog.look() == OTHER_DEFAULTS.look
        assert self._beside_the_look(dialog) == self.WANTED
        # the size is live from the start where markers are asked for
        assert dialog.marker_size.isEnabled()

    def test_reset_returns_to_them(self, qapp: QApplication) -> None:
        dialog = PlotStyleDialog(defaults=OTHER_DEFAULTS)
        dialog.set_look(_with(grey_preview=True))
        dialog.line_width.setValue(DEFAULT_LINE_WIDTH)
        dialog.overlay_pen_style.setCurrentIndex(0)
        dialog.markers_cb.setChecked(False)
        dialog.marker_size.setValue(SERIES_MARKER_SIZE)
        dialog.cmap_combo.setCurrentIndex(0)
        said = _listen(dialog)
        dialog.reset_btn.click()
        assert dialog.look() == OTHER_DEFAULTS.look
        assert self._beside_the_look(dialog) == self.WANTED
        assert dialog.marker_size.isEnabled()
        assert len(said) == 1

    def test_a_window_given_none_resets_to_the_programs_own(
            self, dialog: PlotStyleDialog) -> None:
        dialog.set_look(OTHER_LOOK)
        dialog.reset_btn.click()
        assert dialog.look() == PlotLook()


class TestTheListsOfTheWindow:

    def test_there_is_a_list_for_every_word_choice(self) -> None:
        assert set(LISTS) == set(VOCABULARIES)

    @pytest.mark.parametrize("choice", sorted(LISTS))
    def test_a_list_offers_its_whole_vocabulary(
            self, dialog: PlotStyleDialog, choice: str) -> None:
        combo = getattr(dialog, CONTROLS[choice])
        vocabulary = list(VOCABULARIES[choice])
        assert [combo.itemData(index)
                for index in range(combo.count())] == vocabulary
        keys = LISTS[choice]
        assert set(keys) == set(vocabulary)
        texts = [combo.itemText(index) for index in range(combo.count())]
        assert texts == [t(keys[word]) for word in vocabulary]
        assert len(set(texts)) == len(texts)

    def test_a_button_per_preset(self, dialog: PlotStyleDialog) -> None:
        assert list(dialog.preset_buttons) == list(LOOK_PRESETS)
        assert set(PRESET_KEYS) == set(LOOK_PRESETS)
        for name, button in dialog.preset_buttons.items():
            label_key, tip_key = PRESET_KEYS[name]
            assert button.text() == t(label_key) != label_key
            assert button.toolTip() == t(tip_key) != tip_key

class TestTheHintsOfTheWindow:

    def test_every_control_has_a_hint(self, dialog: PlotStyleDialog) -> None:
        assert tooltip_complaints(dialog) == []

    def test_the_numbers_in_the_hints_come_from_their_source(
            self, dialog: PlotStyleDialog) -> None:
        font_tip = dialog.font_spin.toolTip()
        assert font_tip == t("tip.View_font", min=PLOT_FONT_PT_MIN,
                             max=PLOT_FONT_PT_MAX)
        assert str(PLOT_FONT_PT_MIN) in font_tip
        assert str(PLOT_FONT_PT_MAX) in font_tip
        share = round(PRINT_SCALE_KEPT_SHARE * PERCENT)
        cut_tip = dialog.scale_cut_cb.toolTip()
        assert cut_tip == t("tip.View_scale_cut", share=share)
        assert str(share) in cut_tip

    def test_the_close_button_speaks_the_language_of_the_program(
            self, qapp: QApplication) -> None:
        """A standard button of the toolkit stays in the language of
        the toolkit whatever the language of the program."""
        import i18n_setup

        words = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))[
                "plot"]["View_close"]
            for path in sorted(LOCALES_DIR.glob("*.json"))}
        default = words[DEFAULT_LOCALE]
        translated = {locale for locale, word in words.items()
                      if word != default}
        assert translated, "no locale tells the button from the default"
        shown = {}
        for locale in translated:
            with i18n_setup.locale_override(locale):
                shown[locale] = PlotStyleDialog().close_btn.text()
        assert shown == {locale: words[locale] for locale in translated}


class TestAChoiceMadeInTheWindow:

    def test_there_is_a_control_for_every_choice(self) -> None:
        assert set(CONTROLS) == set(CHOICES)
        assert len(set(CONTROLS.values())) == len(CONTROLS)

    @pytest.mark.parametrize("choice", CHOICES)
    def test_it_is_read_and_said_once(
            self, dialog: PlotStyleDialog, choice: str) -> None:
        said = _listen(dialog)
        value = getattr(OTHER_LOOK, choice)
        _choose(dialog, choice, value)
        assert dialog.look() == _with(**{choice: value})
        assert len(said) == 1

    def test_the_controls_the_main_window_wires_say_nothing(
            self, dialog: PlotStyleDialog) -> None:
        said = _listen(dialog)
        dialog.line_width.setValue(OTHER_WIDTH)
        dialog.overlay_pen_style.setCurrentIndex(1)
        dialog.markers_cb.setChecked(True)
        dialog.marker_size.setValue(SERIES_MARKER_SIZE_MAX)
        dialog.cmap_combo.setCurrentIndex(1)
        dialog.lock_cb.setChecked(True)
        dialog.legend_btn.click()
        assert said == []
        assert dialog.look() == PlotLook()

    def test_a_whole_look_is_put_and_said_once(
            self, dialog: PlotStyleDialog) -> None:
        said = _listen(dialog)
        dialog.set_look(OTHER_LOOK)
        assert dialog.look() == OTHER_LOOK
        assert len(said) == 1

    def test_what_a_label_says_is_live_only_with_labels(
            self, dialog: PlotStyleDialog) -> None:
        followers = (dialog.label_detail, dialog.label_levels_cb)
        assert all(control.isEnabled() for control in followers)
        dialog.labels_cb.setChecked(False)
        assert not any(control.isEnabled() for control in followers)
        dialog.labels_cb.setChecked(True)
        assert all(control.isEnabled() for control in followers)
        dialog.set_look(_with(labels=False))
        assert not any(control.isEnabled() for control in followers)

    def test_nor_are_they_with_the_labels_off_from_the_start(self, qapp: QApplication) -> None:
        """The defaults of the user may have them off: a switch that is not
        moved says nothing, and the choices under it were live."""
        dialog = PlotStyleDialog(defaults=ViewDefaults(look=_with(labels=False)))
        assert not dialog.labels_cb.isChecked()
        assert not dialog.label_detail.isEnabled() and not dialog.label_levels_cb.isEnabled()

    def test_hollow_is_live_only_with_the_markers(
            self, dialog: PlotStyleDialog) -> None:
        box = dialog.marker_hollow_cb
        assert not box.isEnabled()
        dialog.markers_cb.setChecked(True)
        assert box.isEnabled()
        dialog.markers_cb.setChecked(False)
        assert not box.isEnabled()
        # a preset moves the markers switch with its signal held
        dialog.preset_buttons[PRESET_PRINT_BW].click()
        assert dialog.markers_cb.isChecked() and box.isEnabled()
        dialog.preset_buttons[PRESET_SCREEN].click()
        assert not dialog.markers_cb.isChecked() and not box.isEnabled()

    def test_hollow_stands_in_the_row_of_the_markers(
            self, dialog: PlotStyleDialog) -> None:
        row = None
        for layout in dialog.findChildren(QHBoxLayout):
            if layout.indexOf(dialog.marker_hollow_cb) >= 0:
                row = layout
        assert row is not None
        assert [row.itemAt(index).widget() for index in range(3)] == [
            dialog.markers_cb, dialog.marker_size, dialog.marker_hollow_cb]

    def test_a_window_opened_with_markers_has_hollow_live(
            self, qapp: QApplication) -> None:
        opened = PlotStyleDialog(defaults=OTHER_DEFAULTS)
        assert opened.marker_hollow_cb.isEnabled()
        assert opened.marker_hollow_cb.isChecked()

    def test_no_button_takes_the_enter_key(
            self, dialog: PlotStyleDialog) -> None:
        """Enter in a number field of a dialog presses its default
        button: here it would press a preset."""
        buttons = dialog.findChildren(QPushButton)
        assert len(buttons) >= len(LOOK_PRESETS) + 3
        assert [button.text() for button in buttons
                if button.autoDefault() or button.isDefault()] == []

    def test_the_close_button_closes_it(
            self, dialog: PlotStyleDialog) -> None:
        dialog.show()
        assert not dialog.isHidden()
        dialog.close_btn.click()
        assert dialog.isHidden()


class TestThePresetButtons:

    @pytest.mark.parametrize("name", LOOK_PRESETS)
    def test_a_button_sets_its_own_look(
            self, dialog: PlotStyleDialog, name: str) -> None:
        preset = look_preset(name)
        dialog.set_look(OTHER_LOOK)
        dialog.line_width.setValue(OTHER_WIDTH)
        dialog.markers_cb.setChecked(not preset.markers)
        dialog.marker_size.setValue(SERIES_MARKER_SIZE_MIN)
        said = _listen(dialog)
        dialog.preset_buttons[name].click()
        assert dialog.line_width.value() == preset.line_width
        assert dialog.markers_cb.isChecked() is preset.markers
        assert dialog.marker_size.value() == preset.marker_size
        # the legend, the text size and the preview are not a preset's
        assert dialog.look() == replace(
            preset.look, marker_hollow=OTHER_LOOK.marker_hollow,
            legend_corner=OTHER_LOOK.legend_corner,
            legend_names=OTHER_LOOK.legend_names,
            font_pt=OTHER_LOOK.font_pt,
            grey_preview=OTHER_LOOK.grey_preview)
        assert len(said) == 1

    def test_reset_puts_every_choice_back(
            self, dialog: PlotStyleDialog) -> None:
        dialog.set_look(OTHER_LOOK)
        dialog.line_width.setValue(OTHER_WIDTH)
        dialog.overlay_pen_style.setCurrentIndex(2)
        dialog.cmap_combo.setCurrentIndex(2)
        dialog.lock_cb.setChecked(True)
        dialog.markers_cb.setChecked(True)
        dialog.marker_size.setValue(SERIES_MARKER_SIZE_MAX)
        said = _listen(dialog)
        dialog.reset_btn.click()
        assert dialog.look() == PlotLook()
        assert dialog.line_width.value() == DEFAULT_LINE_WIDTH
        assert dialog.overlay_pen_style.currentIndex() == 0
        assert dialog.cmap_combo.currentIndex() == 0
        assert not dialog.lock_cb.isChecked()
        assert not dialog.markers_cb.isChecked()
        assert dialog.marker_size.value() == SERIES_MARKER_SIZE
        assert len(said) == 1


# ── what a choice does to the plots ───────────────────────────────────

class TestTheRendererTakesALook:

    def test_it_starts_with_the_starting_look(
            self, renderer: PlotRenderer) -> None:
        assert renderer.look == PlotLook()
        assert renderer.style.palette == list(SERIES_PALETTE)

    def test_a_look_is_kept_with_its_palette(
            self, renderer: PlotRenderer) -> None:
        look = _with(tube_palette=TUBE_PALETTE_COLOR_BLIND)
        renderer.apply_look(look)
        assert renderer.look is look
        assert renderer.style.palette == TUBE_PALETTES[TUBE_PALETTE_COLOR_BLIND]

    def test_the_grid_the_text_and_the_preview_are_set_at_once(
            self, renderer: PlotRenderer) -> None:
        for name in ("set_line_grid", "set_line_font", "set_grey_preview"):
            setattr(renderer, name, MagicMock())
        renderer.apply_look(_with(grid=GRID_STRONG, font_pt=OTHER_FONT_PT,
                                  grey_preview=True))
        renderer.set_line_grid.assert_called_once_with(
            GRID_ALPHAS[GRID_STRONG])
        renderer.set_line_font.assert_called_once_with(OTHER_FONT_PT)
        renderer.set_grey_preview.assert_called_once_with(True)

    def test_the_text_is_rewritten_only_when_its_size_changes(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        renderer.set_line_font = MagicMock()
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT, grid=GRID_LIGHT))
        assert renderer.set_line_font.mock_calls == []
        renderer.apply_look(PlotLook())
        renderer.set_line_font.assert_called_once_with(PLOT_FONT_PT)

    def test_the_line_plots_are_the_three_of_lines(
            self, renderer: PlotRenderer) -> None:
        assert [shown.widget for shown in renderer.lines()] == _line_plots(renderer)

    def test_a_renderer_without_the_other_plots_has_one(
            self, qapp: QApplication) -> None:
        alone = PlotRenderer(pg.PlotWidget(), pg.PlotWidget(),
                             pg.ImageItem())
        assert [shown.widget for shown in alone.lines()] == [alone.plot]


class TestTheGrid:

    @staticmethod
    def _grid(plot: pg.PlotWidget) -> tuple:
        ctrl = plot.getPlotItem().ctrl
        return (ctrl.xGridCheck.isChecked(), ctrl.yGridCheck.isChecked(),
                plot.getAxis("bottom").grid, plot.getAxis("left").grid)

    @pytest.mark.parametrize("word", [GRID_LIGHT, GRID_NORMAL, GRID_STRONG])
    def test_a_grid_is_drawn_as_dark_as_its_word(
            self, renderer: PlotRenderer, word: str) -> None:
        renderer.apply_look(_with(grid=GRID_OFF))
        renderer.apply_look(_with(grid=word))
        opacity = int(GRID_ALPHAS[word] * 255)
        for plot in _line_plots(renderer):
            assert self._grid(plot) == (True, True, opacity, opacity)

    def test_no_grid_on_either_axis(self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(grid=GRID_OFF))
        for plot in _line_plots(renderer):
            assert self._grid(plot) == (False, False, False, False)

    def test_the_maps_keep_their_grid(self, renderer: PlotRenderer) -> None:
        before = self._grid(renderer.contour_plot)
        assert before[0] is True
        renderer.apply_look(_with(grid=GRID_OFF))
        assert self._grid(renderer.contour_plot) == before


class TestTheTextSize:

    def test_the_axes_are_written_in_it(
            self, renderer: PlotRenderer) -> None:
        colors = {plot: plot.getAxis("bottom").labelStyle["color"]
                  for plot in _line_plots(renderer)}
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        for plot in _line_plots(renderer):
            for name in ("bottom", "left"):
                axis = plot.getAxis(name)
                font = axis.style["tickFont"]
                assert font.pointSize() == OTHER_FONT_PT
                # an axis font without a family brings the painting of
                # the axis down
                assert font.family() == UI_FONT_FAMILY
                assert axis.labelStyle["font-size"] == f"{OTHER_FONT_PT}pt"
            # ... and the label of an axis keeps its colour
            assert plot.getAxis("bottom").labelStyle["color"] == colors[plot]

    def test_the_title_is_a_step_larger(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        titles = [_title(plot) for plot in _line_plots(renderer)]
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        size = f"{OTHER_FONT_PT + PLOT_TITLE_EXTRA_PT}pt"
        for plot, title in zip(_line_plots(renderer), titles):
            label = plot.getPlotItem().titleLabel
            assert label.opts["size"] == size
            assert _title(plot) == title != ""
        # a later drawing sets the title anew and keeps the size
        _draw(renderer, TWO_TUBES, families=False)
        assert [plot.getPlotItem().titleLabel.opts["size"]
                for plot in _line_plots(renderer)] == [size] * 3

    def test_the_maps_keep_their_text(self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        axis = renderer.contour_plot.getAxis("bottom")
        assert axis.style["tickFont"] is None
        assert "font-size" not in axis.labelStyle

    @staticmethod
    def _bars(renderer: PlotRenderer) -> List:
        return [shown.scale for shown in renderer.lines()]

    def _assert_bars_written(self, renderer: PlotRenderer,
                             size: int) -> None:
        bars = self._bars(renderer)
        assert len(bars) == 3 and all(bar.isVisible() for bar in bars)
        for bar in bars:
            assert bar.axis.style["tickFont"].pointSize() == size
            # the label of a scale stands on another axis than its
            # numbers
            label = bar.getAxis("left")
            assert label.labelText == t("plot.Ug2_V")
            assert label.labelStyle["font-size"] == f"{size}pt"

    def test_a_colour_scale_there_already_is_rewritten(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        widths = [bar.axis.fixedWidth for bar in self._bars(renderer)]
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        self._assert_bars_written(renderer, OTHER_FONT_PT)
        # larger numbers are given a wider axis
        for bar, width in zip(self._bars(renderer), widths):
            assert bar.axis.fixedWidth == round(
                width * OTHER_FONT_PT / PLOT_FONT_PT) > width

    def test_a_colour_scale_made_later_is_written_in_it(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        _draw(renderer, TWO_TUBES, families=False)
        self._assert_bars_written(renderer, OTHER_FONT_PT)

    def test_a_smaller_text_keeps_the_width_of_the_scale(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        widths = [bar.axis.fixedWidth for bar in self._bars(renderer)]
        renderer.apply_look(_with(font_pt=PLOT_FONT_PT_MIN))
        assert [bar.axis.fixedWidth
                for bar in self._bars(renderer)] == widths

    def test_the_curve_labels_and_the_legends_take_it(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        _draw(renderer, TWO_TUBES, families=True)
        for plot in _line_plots(renderer):
            layout = lines_of(renderer, plot).labels
            labels = layout.shown()
            assert labels
            # (their places are found for texts of that size)
            assert {label.face.font_pt for label in layout._looking()} == {OTHER_FONT_PT}
            assert {label.textItem.font().pointSize()
                    for label in labels} == {OTHER_FONT_PT}
            assert self._legend_sizes(plot) == {f"{OTHER_FONT_PT}pt"}

    @staticmethod
    def _legend_sizes(plot: pg.PlotWidget) -> set:
        """The text sizes the lines of a legend are written in."""
        legend = plot.getPlotItem().legend
        assert legend.items
        return {label.opts["size"] for _sample, label in legend.items}

    # a scan alone names its screen levels in a legend too
    @pytest.mark.parametrize("points, families", [
        (TWO_TUBES, False), (TWO_TUBES, True), (_pentode(0), True)],
                             ids=["two tubes", "two tubes by families", "a scan alone"])
    def test_the_legend_follows_every_change_of_the_size(
            self, renderer: PlotRenderer, points: List[Dict],
            families: bool) -> None:
        """A legend hands its size only to the lines added after it was
        set: set after them, each size showed one change late."""
        for size in (OTHER_FONT_PT, PLOT_FONT_PT_MIN, PLOT_FONT_PT_MAX):
            renderer.apply_look(_with(font_pt=size))
            _draw(renderer, points, families=families)
            for plot in _line_plots(renderer):
                assert self._legend_sizes(plot) == {f"{size}pt"}

    def test_the_starting_size_is_that_of_the_application(
            self, renderer: PlotRenderer) -> None:
        assert renderer.style.label_font_pt() is None
        renderer.apply_look(_with(font_pt=OTHER_FONT_PT))
        assert renderer.style.label_font_pt() == OTHER_FONT_PT


class TestThePreviewInGreys:

    def test_every_colour_is_taken_out_of_the_line_plots(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(grey_preview=True))
        for plot in _line_plots(renderer):
            effect = plot.getPlotItem().graphicsEffect()
            assert isinstance(effect, QGraphicsColorizeEffect)
            assert effect.strength() == 1.0
            red, green, blue, _alpha = effect.color().getRgb()
            assert red == green == blue
        assert renderer.contour_plot.getPlotItem().graphicsEffect() is None

    def test_asked_twice_it_is_one_effect(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(grey_preview=True))
        first = [plot.getPlotItem().graphicsEffect()
                 for plot in _line_plots(renderer)]
        renderer.apply_look(_with(grey_preview=True, grid=GRID_LIGHT))
        assert [plot.getPlotItem().graphicsEffect()
                for plot in _line_plots(renderer)] == first

    def test_the_colours_come_back(self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(grey_preview=True))
        renderer.apply_look(PlotLook())
        assert [plot.getPlotItem().graphicsEffect()
                for plot in _line_plots(renderer)] == [None] * 3


class TestThePreviewInGreysStaysOnTheScreen:

    def test_a_picture_for_a_report_is_taken_in_colours(
            self, renderer: PlotRenderer,
            monkeypatch: pytest.MonkeyPatch) -> None:
        import pyqtgraph.exporters as exporters

        from app.export_manager import render_plot_pixmap

        renderer.apply_look(_with(grey_preview=True))
        _draw(renderer, TWO_TUBES, families=False)
        item = renderer.plot.getPlotItem()
        effect = item.graphicsEffect()
        seen: List[bool] = []
        taken = exporters.ImageExporter.export

        def spied(self, *args, **kwargs):
            seen.append(effect.isEnabled())
            return taken(self, *args, **kwargs)

        monkeypatch.setattr(exporters.ImageExporter, "export", spied)
        assert not render_plot_pixmap(renderer.plot).isNull()
        # a plot is pictured until its layout holds still: once or more
        assert seen and not any(seen)
        # ... and the preview is back on the screen after
        assert item.graphicsEffect() is effect and effect.isEnabled()

    def test_the_preview_comes_back_when_the_taking_fails(
            self, renderer: PlotRenderer) -> None:
        from app.exports.pictures import _in_its_colours

        renderer.apply_look(_with(grey_preview=True))
        item = renderer.plot.getPlotItem()
        with pytest.raises(RuntimeError):
            with _in_its_colours(item):
                assert not item.graphicsEffect().isEnabled()
                raise RuntimeError("no picture")
        assert item.graphicsEffect().isEnabled()

    def test_a_plot_in_its_colours_is_left_alone(
            self, renderer: PlotRenderer) -> None:
        from app.exports.pictures import _in_its_colours

        item = renderer.plot.getPlotItem()
        with _in_its_colours(item):
            assert item.graphicsEffect() is None
        assert item.graphicsEffect() is None


class TestTheLineOfTheFirstTube:
    """The "Overlay" list: the line style of the first series shown
    from Compare. A tube must have one line on every plot — the legend
    of one plot must not contradict another."""

    SOLID, DASH, DOT = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine,
                        Qt.PenStyle.DotLine)

    @staticmethod
    def _styles(plot: pg.PlotWidget) -> set:
        return {item.opts["pen"].style() for item in curves_on(plot)}

    def test_two_tubes_take_it_and_the_next_on_every_plot(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False, first_style=1)
        for plot in _line_plots(renderer):
            assert self._styles(plot) == {self.DASH, self.DOT}
        _draw(renderer, TWO_TUBES, families=False)
        for plot in _line_plots(renderer):
            assert self._styles(plot) == {self.SOLID, self.DASH}

    def test_a_scan_stays_solid_beside_them_on_every_plot(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0) + _pentode(TUBE_A, gain=0.9),
              families=False, first_style=1)
        for plot in _line_plots(renderer):
            assert self._styles(plot) == {self.SOLID, self.DOT}


class TestTheColourScaleWithoutItsLightEnd:

    def test_the_whole_map_while_not_asked(
            self, renderer: PlotRenderer) -> None:
        assert renderer.style.ug2_cmap is renderer.style.cmap

    def test_the_cut_map_ends_where_the_share_does(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(scale_cut=True))
        whole, cut = renderer.style.cmap, renderer.style.ug2_cmap
        assert cut is not whole
        for stop, at in ((0.0, 0.0), (1.0, PRINT_SCALE_KEPT_SHARE),
                         (0.5, 0.5 * PRINT_SCALE_KEPT_SHARE)):
            got = cut.map(stop, mode="qcolor")
            want = whole.map(at, mode="qcolor")
            assert all(abs(one - two) <= 2 for one, two in zip(
                got.getRgb()[:3], want.getRgb()[:3])), stop
        # the top of the cut scale prints darker than the top of the
        # whole one
        assert _grey_of(cut.map(1.0, mode="qcolor")) < _grey_of(
            whole.map(1.0, mode="qcolor")) - GREY_STEP_SEEN

    def test_the_cut_map_is_made_once_per_map(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(scale_cut=True))
        first = renderer.style.ug2_cmap
        assert renderer.style.ug2_cmap is first
        renderer.style.cmap = pg.colormap.get(COLOR_MAPS[1])
        other = renderer.style.ug2_cmap
        assert other is not first
        assert other.map(1.0, mode="qcolor").name() != (
            first.map(1.0, mode="qcolor").name())

    def test_the_curves_and_the_scales_are_drawn_with_it(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(scale_cut=True))
        _draw(renderer, TWO_TUBES, families=False)
        top = renderer.style.ug2_cmap.map(1.0, mode="qcolor").name()
        whole_top = renderer.style.cmap.map(1.0, mode="qcolor").name()
        assert top != whole_top
        bars = [shown.scale for shown in renderer.lines()]
        assert len(bars) == 3
        for plot, bar in zip(_line_plots(renderer), bars):
            colors = {item.opts["pen"].color().name()
                      for item in curves_on(plot)}
            assert top in colors and whole_top not in colors
            assert bar.colorMap() is renderer.style.ug2_cmap

    def test_a_scan_alone_is_drawn_with_it(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(scale_cut=True))
        _draw(renderer, _pentode(0), families=False)
        top = renderer.style.ug2_cmap.map(1.0, mode="qcolor").name()
        colors = {item.opts["pen"].color().name()
                  for item in curves_on(renderer.plot)}
        assert top in colors
        assert renderer.style.cmap.map(1.0, mode="qcolor").name() not in colors
        assert renderer.on_2d.scale.colorMap() is renderer.style.ug2_cmap

    def test_a_curve_of_a_running_scan_is_drawn_with_it(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(scale_cut=True))
        curve = _live_curve(renderer)
        assert curve.opts["pen"].color().name() == (
            renderer.style.ug2_cmap.map(1.0, mode="qcolor").name())
        assert curve.opts["pen"].color().name() != (
            renderer.style.cmap.map(1.0, mode="qcolor").name())
        assert renderer.on_2d.scale.isVisible()
        assert renderer.on_2d.scale.colorMap() is renderer.style.ug2_cmap

    def test_another_colour_map_is_cut_too(
            self, renderer: PlotRenderer) -> None:
        """The scales follow the colour map list of the window."""
        renderer.apply_look(_with(scale_cut=True))
        _draw(renderer, TWO_TUBES, families=False)
        other = pg.colormap.get(COLOR_MAPS[1])
        renderer.update_heatmap_colorbars_cmap(other)
        assert renderer.style.cmap is other
        cut = renderer.style.ug2_cmap
        assert cut is not other
        bars = [shown.scale for shown in renderer.lines()]
        assert [bar.colorMap() for bar in bars] == [cut] * 3

    def test_no_scale_has_handles_to_drag(
            self, renderer: PlotRenderer) -> None:
        """A handle moves the scale away from the colours the curves
        are drawn in, and is printed in the picture of a report."""
        _draw(renderer, TWO_TUBES, families=False)
        bars = [shown.scale for shown in renderer.lines()]
        assert [bar.interactive for bar in bars] == [False] * 3

    def test_a_scale_made_before_takes_the_cut_map(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        renderer.apply_look(_with(scale_cut=True))
        _draw(renderer, TWO_TUBES, families=False)
        bars = [shown.scale for shown in renderer.lines()]
        assert [bar.colorMap() for bar in bars] == [renderer.style.ug2_cmap] * 3


class TestAMarkerAtEveryNthPoint:

    def test_one_size_for_all_while_not_asked(
            self, renderer: PlotRenderer) -> None:
        assert renderer.style.point_sizes(MARKER_SIZE, len(UA_STEPS_V)) == (
            MARKER_SIZE)

    def test_a_size_per_point_and_nothing_between(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        assert renderer.style.point_sizes(MARKER_SIZE, len(UA_STEPS_V)) == [
            MARKER_SIZE, 0, 0, MARKER_SIZE, 0, 0, MARKER_SIZE]

    def test_no_marker_stays_no_marker(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        assert renderer.style.point_sizes(0, len(UA_STEPS_V)) == 0

    def test_and_a_scan_whose_screen_follows_the_anode(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        _draw(renderer, _pentode(0), families=False, track={0})
        curves = curves_on(renderer.plot)
        assert curves and all(_every_third(curve) for curve in curves)

    @pytest.mark.parametrize("families", [False, True])
    @pytest.mark.parametrize("markers", [False, True])
    def test_and_a_scan_drawn_among_other_tubes(
            self, renderer: PlotRenderer, families: bool,
            markers: bool) -> None:
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        _draw(renderer, _pentode(0) + _pentode(TUBE_A, gain=0.9),
              families=families, markers=markers)
        for plot in _line_plots(renderer):
            curves = curves_on(plot)
            assert curves and all(_every_third(curve) for curve in curves)

    @pytest.mark.parametrize("families", [False, True])
    def test_and_a_tracking_scan_drawn_among_other_tubes(
            self, renderer: PlotRenderer, families: bool) -> None:
        """A scan whose screen follows the anode is drawn among other
        tubes on a path of its own."""
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        _draw(renderer, _pentode(0) + _pentode(TUBE_A, gain=0.9),
              families=families, track={0})
        scan = curves_of(renderer.on_2d.by_series.get(0, []))
        assert scan and all(_every_third(curve) for curve in scan)

    def test_and_a_curve_of_a_running_scan(
            self, renderer: PlotRenderer) -> None:
        assert not _every_third(_live_curve(renderer))
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        assert _every_third(_live_curve(renderer))

    def test_the_curves_of_the_three_plots_carry_them(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        _draw(renderer, TWO_TUBES, families=False, markers=True)
        for plot in _line_plots(renderer):
            curves = curves_on(plot)
            assert curves
            for curve in curves:
                count = len(curve.x)
                assert curve.opts["symbolSize"] == [
                    MARKER_SIZE if index % EVERY_THIRD == 0 else 0
                    for index in range(count)]

    def test_a_scan_alone_carries_them_too(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(marker_every=EVERY_THIRD))
        for families in (False, True):
            _draw(renderer, _pentode(0), families=families)
            sizes = {tuple(curve.opts["symbolSize"])
                     for curve in curves_on(renderer.plot)}
            assert sizes == {tuple(
                SCAN_SYMBOL_SIZE if index % EVERY_THIRD == 0 else 0
                for index in range(len(UA_STEPS_V)))}


class TestHollowMarkers:
    """The markers of the tubes may be drawn as outlines: the curve
    shows through them. One switch for all the tubes."""

    HOLLOW = _with(marker_hollow=True)
    COLOR = SERIES_PALETTE[2]

    @staticmethod
    def _is_hollow(curve) -> bool:
        """A curve carries outlines in its own colour, without a fill."""
        pen = pg.mkPen(curve.opts["symbolPen"])
        return (curve.opts["symbolBrush"] is None
                and pen.color().name() == curve.opts["pen"].color().name()
                and pen.widthF() == MARKER_OUTLINE_WIDTH)

    @staticmethod
    def _is_filled(curve) -> bool:
        brush = curve.opts["symbolBrush"]
        return (brush is not None and pg.mkBrush(brush).color().name()
                == curve.opts["pen"].color().name())

    @staticmethod
    def _samples(plot: pg.PlotWidget) -> List:
        """The scatter of every legend sample that carries a marker."""
        return [sample.item.scatter
                for sample, _label in plot.getPlotItem().legend.items
                if sample.item.opts.get("symbol") is not None]

    def test_filled_while_not_asked(self, renderer: PlotRenderer) -> None:
        assert renderer.style.symbol_paint(self.COLOR, True) == {
            "symbolBrush": self.COLOR}
        assert not renderer.style.hollow(True)

    def test_an_outline_in_the_colour_of_the_curve_when_asked(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(self.HOLLOW)
        paint = renderer.style.symbol_paint(self.COLOR, True)
        assert paint["symbolBrush"] is None
        assert paint["symbolPen"].color().name() == self.COLOR
        assert paint["symbolPen"].widthF() == MARKER_OUTLINE_WIDTH

    def test_the_plain_dots_of_the_points_stay_filled(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(self.HOLLOW)
        assert renderer.style.symbol_paint(self.COLOR, False) == {
            "symbolBrush": self.COLOR}

    @pytest.mark.parametrize("families", [False, True])
    def test_the_tubes_of_the_three_plots_carry_them(
            self, renderer: PlotRenderer, families: bool) -> None:
        renderer.apply_look(self.HOLLOW)
        _draw(renderer, TWO_TUBES, families=families, markers=True)
        for plot in _line_plots(renderer):
            curves = curves_on(plot)
            assert curves and all(self._is_hollow(curve)
                                  for curve in curves)
        # ... and filled again with the switch off
        renderer.apply_look(PlotLook())
        _draw(renderer, TWO_TUBES, families=families, markers=True)
        for plot in _line_plots(renderer):
            assert all(self._is_filled(curve) for curve in curves_on(plot))

    @pytest.mark.parametrize("families", [False, True])
    @pytest.mark.parametrize("track", [None, {0}])
    def test_a_scan_among_the_tubes_carries_them_too(
            self, renderer: PlotRenderer, families: bool, track) -> None:
        renderer.apply_look(self.HOLLOW)
        _draw(renderer, _pentode(0) + _pentode(TUBE_A, gain=0.9),
              families=families, markers=True, track=track)
        scan = curves_of(renderer.on_2d.by_series.get(0, []))
        assert scan and all(self._is_hollow(curve) for curve in scan)

    def test_without_tube_markers_nothing_is_hollow(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(self.HOLLOW)
        for points in (TWO_TUBES, _pentode(0)):
            _draw(renderer, points, families=False, markers=False)
            for plot in _line_plots(renderer):
                curves = curves_on(plot)
                assert curves and all(self._is_filled(curve)
                                      for curve in curves)

    def test_a_scan_alone_keeps_its_filled_dots(
            self, renderer: PlotRenderer) -> None:
        """Markers are of tubes shown together: a scan alone has its
        plain dots whatever the switches say."""
        renderer.apply_look(self.HOLLOW)
        _draw(renderer, _pentode(0), families=False, markers=True)
        curves = curves_on(renderer.plot)
        assert curves and all(self._is_filled(curve) for curve in curves)

    @pytest.mark.parametrize("families", [False, True])
    def test_the_legend_shows_the_markers_the_same_way(
            self, renderer: PlotRenderer, families: bool) -> None:
        renderer.apply_look(self.HOLLOW)
        _draw(renderer, TWO_TUBES, families=families, markers=True)
        for plot in _line_plots(renderer):
            samples = self._samples(plot)
            assert len(samples) == len(TUBES)
            for scatter in samples:
                assert scatter.opts["brush"].style() == (
                    Qt.BrushStyle.NoBrush)
                assert scatter.opts["pen"].widthF() == MARKER_OUTLINE_WIDTH
        renderer.apply_look(PlotLook())
        _draw(renderer, TWO_TUBES, families=families, markers=True)
        for plot in _line_plots(renderer):
            for scatter in self._samples(plot):
                assert scatter.opts["brush"].style() == (
                    Qt.BrushStyle.SolidPattern)
                assert scatter.opts["brush"].color().name() == (
                    scatter.opts["pen"].color().name())

    def test_the_legend_of_a_scan_among_tubes_too(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(self.HOLLOW)
        _draw(renderer, _pentode(0) + _pentode(TUBE_A, gain=0.9),
              families=False, markers=True)
        samples = self._samples(renderer.plot)
        assert len(samples) == 2
        assert all(scatter.opts["brush"].style() == Qt.BrushStyle.NoBrush
                   for scatter in samples)


class TestTheFifthMarker:
    """Four line styles and four marker shapes made the fifth tube look
    like the first: there is a fifth shape, a cross."""

    FIVE = (1, 2, 3, 4, 5)

    def test_five_shapes_and_the_cross_is_one_of_them(self) -> None:
        assert len(set(SERIES_MARKERS)) == len(SERIES_MARKERS) >= len(
            self.FIVE)
        assert "x" in SERIES_MARKERS

    def test_five_tubes_have_five_markers_on_every_plot(
            self, renderer: PlotRenderer) -> None:
        points = [point for sid in self.FIVE
                  for point in _pentode(sid, gain=1.0 - 0.05 * sid)]
        _draw(renderer, points, families=True, markers=True)
        wanted = set(SERIES_MARKERS[:len(self.FIVE)])
        for plot in _line_plots(renderer):
            assert {curve.opts["symbol"] for curve in curves_on(plot)} == wanted
        # tube by tube on the 2D plot: a shape each, in the order of the
        # legend
        for place, sid in enumerate(self.FIVE):
            shapes = {curve.opts["symbol"] for curve in curves_of(renderer.on_2d.by_series[sid])}
            assert shapes == {SERIES_MARKERS[place]}


class TestTheCurveLabels:

    def test_none_is_made_when_switched_off(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(labels=False))
        for points in (TWO_TUBES, _pentode(0)):
            for families in (False, True):
                _draw(renderer, points, families=families)
                for plot in _line_plots(renderer):
                    assert _labels(renderer, plot) == []
                assert texts_on(renderer.plot) == []

    def test_they_come_back_when_switched_on(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(labels=False))
        _draw(renderer, TWO_TUBES, families=False)
        renderer.apply_look(PlotLook())
        _draw(renderer, TWO_TUBES, families=False)
        for plot in _line_plots(renderer):
            assert _labels(renderer, plot)

    @pytest.mark.parametrize("detail", LABEL_DETAILS)
    def test_a_label_says_as_much_as_asked(
            self, renderer: PlotRenderer, detail: str) -> None:
        renderer.apply_look(_with(label_detail=detail))
        _draw(renderer, TWO_TUBES, families=False)
        grid = {curve_end_label(ug1, detail=detail)
                for ug1 in UG1_LEVELS_V}
        assert _texts(renderer, renderer.plot) == grid
        assert _texts(renderer, renderer.curves_plot) == grid
        assert _texts(renderer, renderer.transfer_plot) <= {
            slice_label(ua, detail) for ua in UA_STEPS_V}
        assert _texts(renderer, renderer.transfer_plot)

    def test_the_three_details_read_differently(self) -> None:
        ug1, ua = UG1_LEVELS_V[0], UA_STEPS_V[0]
        assert len({curve_end_label(ug1, detail=detail)
                    for detail in LABEL_DETAILS}) == len(LABEL_DETAILS)
        assert len({slice_label(ua, detail)
                    for detail in LABEL_DETAILS}) == len(LABEL_DETAILS)

    @pytest.mark.parametrize("detail", LABEL_DETAILS)
    def test_a_scan_alone_is_labelled_with_the_same_detail(
            self, renderer: PlotRenderer, detail: str) -> None:
        renderer.apply_look(_with(label_detail=detail))
        _draw(renderer, _pentode(0), families=False)
        assert _texts(renderer, renderer.plot) == {
            curve_end_label(ug1, detail=detail) for ug1 in UG1_LEVELS_V}

    def test_a_curve_of_a_running_scan_is_labelled_as_asked(
            self, renderer: PlotRenderer) -> None:
        for detail in LABEL_DETAILS:
            renderer.apply_look(_with(label_detail=detail,
                                      font_pt=OTHER_FONT_PT))
            _live_curve(renderer)
            (label,) = texts_on(renderer.plot)
            assert label.textItem.toPlainText() == curve_end_label(
                UG1_LEVELS_V[0], detail=detail)
            assert label.textItem.font().pointSize() == OTHER_FONT_PT

    def test_or_not_labelled_when_labels_are_off(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(labels=False))
        _live_curve(renderer)
        assert texts_on(renderer.plot) == []

    def test_the_top_curve_names_its_screen_level(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=True)
        top = max(UG1_LEVELS_V)
        assert {curve_end_label(top, screen) for screen in SCREENS_V} <= (
            _texts(renderer, renderer.plot))

    def test_or_does_not_where_the_look_says_so(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(label_levels=False))
        _draw(renderer, TWO_TUBES, families=True)
        assert _texts(renderer, renderer.plot) == {
            curve_end_label(ug1) for ug1 in UG1_LEVELS_V}


class TestTheTitleNote:
    """Bare numbers at the curves need a word on what they are."""

    @staticmethod
    def _titles(renderer: PlotRenderer) -> List[str]:
        return [_title(plot) for plot in _line_plots(renderer)]

    @staticmethod
    def _bare() -> List[str]:
        return [t("plot.Ia_vs_Ua"), t("plot.Ia_vs_Ug1"),
                t("plot.Curves_title")]

    @staticmethod
    def _noted() -> List[str]:
        return [labelled_title(t("plot.Ia_vs_Ua"), t("plot.Ug1_V")),
                labelled_title(t("plot.Ia_vs_Ug1"), t("plot.Ua_V")),
                labelled_title(t("plot.Curves_title"), t("plot.Ug1_V"))]

    @pytest.mark.parametrize("detail", [LABEL_DETAIL_NUMBER,
                                        LABEL_DETAIL_UNIT])
    def test_the_title_says_what_the_numbers_are(
            self, renderer: PlotRenderer, detail: str) -> None:
        renderer.apply_look(_with(label_detail=detail))
        _draw(renderer, TWO_TUBES, families=False)
        assert self._titles(renderer) == self._noted() != self._bare()

    def test_labels_that_name_themselves_need_no_note(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(label_detail=LABEL_DETAIL_NAMED))
        _draw(renderer, TWO_TUBES, families=False)
        assert self._titles(renderer) == self._bare()

    def test_no_labels_no_note(self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(labels=False))
        _draw(renderer, TWO_TUBES, families=False)
        assert self._titles(renderer) == self._bare()


class TestTheLegend:

    @staticmethod
    def _gaps(legend) -> Dict[str, float]:
        """How far a legend stands from the sides of its plot."""
        box = legend.parentItem().boundingRect()
        left, top = legend.pos().x(), legend.pos().y()
        return {"left": left, "top": top,
                "right": box.width() - left - legend.width(),
                "bottom": box.height() - top - legend.height()}

    @pytest.mark.parametrize("corner, sides", [
        (CORNER_TOP_LEFT, ("left", "top")),
        (CORNER_TOP_RIGHT, ("right", "top")),
        (CORNER_BOTTOM_LEFT, ("left", "bottom")),
        (CORNER_BOTTOM_RIGHT, ("right", "bottom")),
    ])
    def test_it_stands_in_the_corner_asked(
            self, renderer: PlotRenderer, corner: str, sides: tuple) -> None:
        renderer.apply_look(_with(legend_corner=corner))
        _draw(renderer, TWO_TUBES, families=False)
        for plot in _line_plots(renderer):
            legend = plot.getPlotItem().legend
            gaps = self._gaps(legend)
            for side in sides:
                assert gaps[side] == pytest.approx(LEGEND_GAP_PX, abs=1.0)
            # ... and far from the opposite sides
            assert all(gap > LEGEND_GAP_PX + 1.0
                       for side, gap in gaps.items() if side not in sides)

    def test_every_corner_of_the_vocabulary_is_pinned(self) -> None:
        assert set(LEGEND_CORNERS) == {
            CORNER_TOP_LEFT, CORNER_TOP_RIGHT, CORNER_BOTTOM_LEFT,
            CORNER_BOTTOM_RIGHT}

    def test_a_legend_the_user_dragged_stays_where_it_was_put(
            self, renderer: PlotRenderer) -> None:
        """A redraw asks for the corner the legend stands in already,
        and must not take it back there."""
        _draw(renderer, TWO_TUBES, families=False)
        legend = renderer.plot.getPlotItem().legend
        legend.anchor = MagicMock(wraps=legend.anchor)
        _draw(renderer, TWO_TUBES, families=False)
        assert legend.anchor.mock_calls == []
        renderer.apply_look(_with(legend_corner=CORNER_TOP_RIGHT))
        _draw(renderer, TWO_TUBES, families=False)
        assert legend.anchor.call_count == 1

    def test_nothing_to_place_is_no_error(self) -> None:
        # vacuity-ok: a plot without a legend is taken and left alone
        place_legend(None, CORNER_TOP_RIGHT)

    def test_a_legend_line_names_the_tube_alone(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        for plot in _line_plots(renderer):
            lines = _legend_lines(plot)
            assert len(lines) == len(TUBES)
            for sid, line in zip(sorted(TUBES), lines):
                assert line.startswith(TUBES[sid])
                assert LABELS[sid] not in line

    def test_or_the_measurement_too_where_asked(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(_with(legend_names=True))
        _draw(renderer, TWO_TUBES, families=False)
        for plot in _line_plots(renderer):
            for sid, line in zip(sorted(TUBES), _legend_lines(plot)):
                assert line.startswith(TUBES[sid])
                assert LABELS[sid] in line

    def test_a_legend_left_without_lines_is_not_shown(
            self, renderer: PlotRenderer) -> None:
        """An empty legend is a small empty frame on the plot, and on
        the picture a report takes of it."""
        _draw(renderer, TWO_TUBES, families=False)
        _draw(renderer, _pentode(0), families=False)
        for plot in _line_plots(renderer):
            legend = plot.getPlotItem().legend
            assert legend is not None and not legend.items
            assert not legend.isVisible()
        # ... and comes back with its lines
        _draw(renderer, TWO_TUBES, families=False)
        assert [plot.getPlotItem().legend.isVisible()
                for plot in _line_plots(renderer)] == [True] * 3

    def test_hidden_it_is_hidden_on_the_three_plots(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False, hidden=True)
        assert [plot.getPlotItem().legend.isVisible()
                for plot in _line_plots(renderer)] == [False] * 3
        _draw(renderer, TWO_TUBES, families=False, hidden=False)
        assert [plot.getPlotItem().legend.isVisible()
                for plot in _line_plots(renderer)] == [True] * 3


class TestTheLabelsKeepOffTheLegend:
    """A label under the legend cannot be read."""

    LOOK = _with(legend_corner=CORNER_TOP_RIGHT,
                 label_detail=LABEL_DETAIL_NAMED)

    @staticmethod
    def _holder(renderer: PlotRenderer, plot: pg.PlotWidget):
        return lines_of(renderer, plot).labels

    @staticmethod
    def _place(plot: pg.PlotWidget, label) -> QRectF:
        """The room a label takes, as its layout counts it."""
        at = plot.getPlotItem().getViewBox().mapViewToScene(label.pos())
        box = label.boundingRect()
        height = max(1.0, box.height() - 2 * _SHARED_MARGIN_PX)
        return QRectF(at.x(), at.y() - height / 2.0, box.width(), height)

    def _under(self, renderer: PlotRenderer, plot: pg.PlotWidget) -> int:
        """Labels shown that lie on the frame of the legend."""
        frame = plot.getPlotItem().legend.sceneBoundingRect()
        return sum(1 for label in self._holder(renderer, plot).shown()
                   if self._place(plot, label).intersects(frame))

    def test_no_label_is_shown_under_it(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(self.LOOK)
        _draw(renderer, TWO_TUBES, families=True)
        for plot in _line_plots(renderer):
            assert self._holder(renderer, plot).shown()
            assert self._under(renderer, plot) == 0
        # the drawing tells: laid out without the legend in mind, labels
        # of these plots do go under it
        covered = 0
        for plot in _line_plots(renderer):
            holder = self._holder(renderer, plot)
            holder._avoided = None
            holder.lay_out()
            covered += self._under(renderer, plot)
        assert covered > 0

    def test_a_hidden_legend_takes_no_room(
            self, renderer: PlotRenderer) -> None:
        renderer.apply_look(self.LOOK)
        _draw(renderer, TWO_TUBES, families=True, hidden=True)
        assert sum(self._under(renderer, plot)
                   for plot in _line_plots(renderer)) > 0

    def test_the_labels_are_told_of_the_legend_of_their_plot(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        for plot in _line_plots(renderer):
            assert self._holder(renderer, plot)._avoided is (
                plot.getPlotItem().legend)

    def test_a_legend_that_moves_asks_for_a_new_layout(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        holder = renderer.on_2d.labels
        legend = renderer.plot.getPlotItem().legend
        holder._timer.stop()
        legend.setPos(legend.pos().x() + 40.0, legend.pos().y() + 40.0)
        assert holder._timer.isActive()

    def test_a_legend_hidden_or_shown_asks_for_a_new_layout(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        holder = renderer.on_2d.labels
        legend = renderer.plot.getPlotItem().legend
        for shown in (False, True):
            holder._timer.stop()
            legend.setVisible(shown)
            assert holder._timer.isActive()

    def test_the_same_legend_is_taken_note_of_once(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, TWO_TUBES, families=False)
        holder = renderer.on_2d.labels
        legend = renderer.plot.getPlotItem().legend
        holder._timer.stop()
        holder.avoid(legend)
        assert not holder._timer.isActive()
        holder.avoid(None)
        assert holder._avoided is None and holder._timer.isActive()


class TestTheNameOfTheMeasurementInALegend:

    def test_it_follows_every_tube_where_asked(self) -> None:
        captions = series_captions(MODES, TUBES, LABELS, names_always=True)
        assert captions.marks == LABELS

    def test_twins_alone_carry_it_otherwise(self) -> None:
        assert series_captions(MODES, TUBES, LABELS).marks == {}

    def test_a_name_that_repeats_the_tube_adds_nothing(self) -> None:
        names = {TUBE_A: TUBES[TUBE_A], TUBE_B: ""}
        assert series_captions(MODES, TUBES, names,
                               names_always=True).marks == {}

    def test_a_series_without_a_tube_is_its_name_already(self) -> None:
        captions = series_captions(MODES, {TUBE_A: ""}, LABELS,
                                   names_always=True)
        assert captions.marks == {}

    def test_twins_keep_their_numbered_marks(self) -> None:
        one_lamp = {TUBE_A: TUBES[TUBE_A], TUBE_B: TUBES[TUBE_A]}
        same_name = {TUBE_A: LABELS[TUBE_A], TUBE_B: LABELS[TUBE_A]}
        asked = series_captions(MODES, one_lamp, same_name,
                                names_always=True).marks
        assert asked == series_captions(MODES, one_lamp, same_name).marks
        assert asked[TUBE_A] != asked[TUBE_B]


class TestThePaletteOfTheTubes:

    @pytest.mark.parametrize("word", sorted(TUBE_PALETTES))
    def test_tubes_in_the_family_mode_take_its_colours(
            self, renderer: PlotRenderer, word: str) -> None:
        renderer.apply_look(_with(tube_palette=word))
        _draw(renderer, TWO_TUBES, families=True)
        palette = TUBE_PALETTES[word]
        shades = {shade for base in palette[:2]
                  for shade in level_shades(base, len(SCREENS_V))}
        for plot in _line_plots(renderer):
            assert {item.opts["pen"].color().name()
                    for item in curves_on(plot)} == shades


# ── the wiring ────────────────────────────────────────────────────────

class _LampFilter:
    """The list of the lamps as the plot manager asks it."""

    def __init__(self, checked: list, total: int, hidden: bool) -> None:
        self._checked, self._total, self._hidden = checked, total, hidden

    def all_values(self) -> list:
        return list(range(self._total))

    def checked_values(self) -> list:
        return self._checked

    def isHidden(self) -> bool:
        return self._hidden

    def isVisible(self) -> bool:
        # as on a tab that is not the one shown
        return False


class TestTheLampFilterHoldsOffItsTab:
    """The plots are redrawn while another tab is shown — by the
    "View" window, by a report: the lamps the user unticked must not
    come back."""

    @staticmethod
    def _manager(lamps: Optional[_LampFilter]) -> PlotManager:
        return plot_manager({} if lamps is None else {"lamp_display_combo": lamps},
                            points=list(TWO_TUBES))

    def test_an_unticked_lamp_stays_off_the_plots(self) -> None:
        manager = self._manager(_LampFilter([TUBE_A], 2, hidden=False))
        shown = manager._get_display_points()
        assert {point["series_id"] for point in shown} == {TUBE_A}
        assert 0 < len(shown) < len(TWO_TUBES)

    def test_a_hidden_list_filters_nothing(self) -> None:
        manager = self._manager(_LampFilter([TUBE_A], 2, hidden=True))
        assert manager._get_display_points() == TWO_TUBES

    def test_no_list_filters_nothing(self) -> None:
        assert self._manager(None)._get_display_points() == TWO_TUBES


class TestTheManagerHandsTheLookOver:

    @staticmethod
    def _manager(dialog: Optional[PlotStyleDialog]) -> PlotManager:
        return plot_manager({} if dialog is None else {"plot_style_dialog": dialog})

    def test_the_look_of_the_window_goes_to_the_renderer(
            self, dialog: PlotStyleDialog) -> None:
        dialog.set_look(OTHER_LOOK)
        manager = self._manager(dialog)
        manager.render_line_plots = MagicMock()
        manager.apply_look()
        manager.renderer.apply_look.assert_called_once_with(OTHER_LOOK)
        manager.render_line_plots.assert_called_once_with()

    def test_the_plots_are_redrawn_after_the_look_is_taken(
            self, dialog: PlotStyleDialog) -> None:
        manager = self._manager(dialog)
        done: List[str] = []
        manager.renderer.apply_look = lambda look: done.append("look")
        manager.render_line_plots = lambda: done.append("drawn")
        manager.apply_look()
        assert done == ["look", "drawn"]

    def test_without_a_window_the_look_is_the_starting_one(self) -> None:
        manager = self._manager(None)
        manager.render_line_plots = MagicMock()
        manager.apply_look()
        manager.renderer.apply_look.assert_called_once_with(PlotLook())

    @pytest.mark.parametrize("word", sorted(TUBE_PALETTES))
    def test_the_colours_of_the_table_go_with_the_standard_palette(
            self, word: str) -> None:
        manager = self._manager(None)
        manager.renderer.look = _with(tube_palette=word)
        manager.series_colors = {TUBE_A: SERIES_PALETTE[3]}
        wanted = (manager.series_colors
                  if word == TUBE_PALETTE_STANDARD else None)
        assert manager._tube_colors_given() is wanted


class TestTheWindowInTheMainWindow:

    def test_the_button_opens_it(self, window) -> None:
        dialog = window.plot_style_dialog
        assert dialog.isHidden()
        window.plot_style_btn.click()
        assert not dialog.isHidden()
        assert window.plot_mgr.w["plot_style_dialog"] is dialog
        assert dialog.parent() is window

    def test_a_choice_reaches_the_renderer(self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        taken = MagicMock(wraps=manager.renderer.apply_look)
        manager.renderer.apply_look = taken
        drawn = MagicMock(wraps=manager.render_line_plots)
        manager.render_line_plots = drawn
        _choose(window.plot_style_dialog, "grid", GRID_STRONG)
        taken.assert_called_once_with(_with(grid=GRID_STRONG))
        assert drawn.call_count == 1
        assert manager.renderer.look.grid == GRID_STRONG

    def test_a_preset_reaches_the_plots_whole(self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        window.plot_style_dialog.preset_buttons[PRESET_PRINT_BW].click()
        preset = look_preset(PRESET_PRINT_BW)
        assert manager.renderer.look == preset.look
        assert manager.renderer.style.palette == TUBE_PALETTES[TUBE_PALETTE_GREY]
        assert window.plot_line_width.value() == preset.line_width
        assert window.series_markers_cb.isChecked()
        assert window.series_marker_size.value() == preset.marker_size

    @staticmethod
    def _drawings(window) -> Drawings:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        return Drawings(manager.renderer)

    @pytest.mark.parametrize("name", [PRESET_PRINT_COLOR, PRESET_PRINT_BW])
    def test_a_preset_redraws_the_plots_once(self, window, name) -> None:
        """A preset moves the width, the markers and their size, each
        of which redraws the plots when moved alone."""
        drawn = self._drawings(window)
        dialog = window.plot_style_dialog
        dialog.preset_buttons[name].click()
        assert drawn.counts() == [1] * 3
        # ... with what the preset set
        preset = look_preset(name)
        series = drawn.series()[0]
        assert (series.line_width, series.markers, series.marker_size) == (
            preset.line_width, preset.markers, preset.marker_size)
        # the size follows its checkbox though its signal was held
        assert dialog.marker_size.isEnabled() is preset.markers
        # ... and the controls speak for themselves again after
        window.plot_line_width.setValue(OTHER_WIDTH)
        assert drawn.counts() == [2] * 3

    def test_a_reset_redraws_the_plots_once(self, window) -> None:
        dialog = window.plot_style_dialog
        dialog.preset_buttons[PRESET_PRINT_BW].click()
        dialog.overlay_pen_style.setCurrentIndex(2)
        drawn = self._drawings(window)
        dialog.reset_btn.click()
        assert drawn.counts() == [1] * 3
        series = drawn.series()[0]
        assert (series.line_width, series.markers, series.pen_style) == (DEFAULT_LINE_WIDTH, False, 0)
        assert not dialog.marker_size.isEnabled()

    def test_a_reset_shows_a_hidden_legend_again(self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        manager.render_line_plots()
        window.legend_toggle_btn.click()
        assert manager.legend_hidden
        window.plot_style_dialog.reset_btn.click()
        assert not manager.legend_hidden
        assert window.legend_toggle_btn.text() == t("plot.Hide_legend")
        assert [plot.getPlotItem().legend.isVisible()
                for plot in _line_plots(manager.renderer)] == [True] * 3
        # a legend that is shown stays shown
        window.plot_style_dialog.reset_btn.click()
        assert not manager.legend_hidden

    def test_the_colours_of_the_table_are_dropped_with_another_palette(
            self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        manager.series_colors = {TUBE_A: SERIES_PALETTE[3],
                                 TUBE_B: SERIES_PALETTE[4]}
        drawn = Drawings(manager.renderer)
        _choose(window.plot_style_dialog, "tube_palette",
                TUBE_PALETTE_COLOR_BLIND)
        assert [series.colors for series in drawn.series()] == [None] * 3
        _choose(window.plot_style_dialog, "tube_palette",
                TUBE_PALETTE_STANDARD)
        assert [series.colors for series in drawn.series()] == [manager.series_colors] * 3

    def test_the_legend_switch_acts_on_the_three_plots(self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        manager.render_line_plots()
        legends = [plot.getPlotItem().legend
                   for plot in _line_plots(manager.renderer)]
        assert len(legends) == 3 and all(
            legend is not None and legend.isVisible() for legend in legends)
        window.legend_toggle_btn.click()
        assert [legend.isVisible() for legend in legends] == [False] * 3
        assert window.legend_toggle_btn.text() == t("plot.Show_legend")
        # a redraw keeps them hidden ...
        manager.render_line_plots()
        assert [plot.getPlotItem().legend.isVisible()
                for plot in _line_plots(manager.renderer)] == [False] * 3
        # ... until they are switched on again
        window.legend_toggle_btn.click()
        assert [plot.getPlotItem().legend.isVisible()
                for plot in _line_plots(manager.renderer)] == [True] * 3
        assert window.legend_toggle_btn.text() == t("plot.Hide_legend")

    def test_the_switch_does_not_show_a_legend_without_lines(
            self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        manager.render_line_plots()
        # a scan alone in the colour mode leaves the legends empty
        manager.points = _pentode(0)
        window.ug2_mode_color.setChecked(True)
        manager.render_line_plots()
        legends = [plot.getPlotItem().legend
                   for plot in _line_plots(manager.renderer)]
        assert all(legend is not None and not legend.items
                   for legend in legends)
        window.legend_toggle_btn.click()
        window.legend_toggle_btn.click()
        assert not manager.legend_hidden
        assert [legend.isVisible() for legend in legends] == [False] * 3

    def test_the_legend_state_goes_into_every_drawing(self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        manager.legend_hidden = True
        drawn = Drawings(manager.renderer)
        manager.render_line_plots()
        assert [series.legend_hidden for series in drawn.series()] == [True] * 3


class TestAPresetLaidOverALook:

    @pytest.mark.parametrize("name", LOOK_PRESETS)
    def test_the_legend_the_text_and_the_preview_stay(
            self, name: str) -> None:
        preset = look_preset(name)
        assert preset.over(OTHER_LOOK) == replace(
            preset.look, marker_hollow=OTHER_LOOK.marker_hollow,
            legend_corner=OTHER_LOOK.legend_corner,
            legend_names=OTHER_LOOK.legend_names,
            font_pt=OTHER_LOOK.font_pt,
            grey_preview=OTHER_LOOK.grey_preview)

    def test_over_the_starting_look_a_preset_is_its_own_look(self) -> None:
        for name in LOOK_PRESETS:
            assert look_preset(name).over(PlotLook()) == (
                look_preset(name).look)


class TestTheLookOfAPrintedReport:
    """A report may be drawn for a black-and-white printer: the plots
    take the look of that print while their pictures are taken, and the
    look the user set comes back."""

    # a look of the user with every choice a print leaves alone moved
    USER_LOOK = _with(
        labels=False, label_detail=LABEL_DETAIL_NAMED, label_levels=False,
        marker_every=EVERY_THIRD, grid=GRID_LIGHT,
        legend_corner=CORNER_TOP_RIGHT, legend_names=True,
        font_pt=OTHER_FONT_PT)

    def _window_with_tubes(self, window, width: float = OTHER_WIDTH,
                           size: int = SERIES_MARKER_SIZE_MIN):
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        window.plot_style_dialog.set_look(self.USER_LOOK)
        window.plot_line_width.setValue(width)
        window.series_marker_size.setValue(size)
        return manager, Drawings(manager.renderer)

    @staticmethod
    def _drawn_with(drawn: Drawings) -> List[tuple]:
        """Width, markers and marker size of the last drawing of each
        of the three plots."""
        return [(series.line_width, series.markers, series.marker_size) for series in drawn.series()]

    def test_the_plots_are_drawn_for_the_print_inside(self, window) -> None:
        manager, drawn = self._window_with_tubes(window)
        preset = look_preset(PRESET_PRINT_BW)
        with manager.print_look():
            # only what a print needs is the preset's: the rest of the
            # look is the user's
            assert manager.renderer.look == replace(
                self.USER_LOOK, scale_cut=True,
                tube_palette=TUBE_PALETTE_GREY)
            assert manager.renderer.style.palette == (
                TUBE_PALETTES[TUBE_PALETTE_GREY])
            assert drawn.counts() == [1] * 3
            # the user's line is thicker than that of the print and
            # stays; the markers are smaller and grow
            assert OTHER_WIDTH > preset.line_width
            assert SERIES_MARKER_SIZE_MIN < preset.marker_size
            assert self._drawn_with(drawn) == [
                (OTHER_WIDTH, True, preset.marker_size)] * 3

    def test_a_print_is_not_thinner_than_its_preset(self, window) -> None:
        manager, drawn = self._window_with_tubes(
            window, width=THIN_WIDTH, size=SERIES_MARKER_SIZE_MAX)
        preset = look_preset(PRESET_PRINT_BW)
        assert THIN_WIDTH < preset.line_width
        assert SERIES_MARKER_SIZE_MAX > preset.marker_size
        with manager.print_look():
            assert self._drawn_with(drawn) == [
                (preset.line_width, True, SERIES_MARKER_SIZE_MAX)] * 3
        assert self._drawn_with(drawn) == [
            (THIN_WIDTH, False, SERIES_MARKER_SIZE_MAX)] * 3

    def test_and_as_the_user_set_them_after(self, window) -> None:
        manager, drawn = self._window_with_tubes(window)
        with manager.print_look():
            pass
        assert manager.renderer.look == self.USER_LOOK
        assert manager.renderer.style.palette == list(SERIES_PALETTE)
        assert drawn.counts() == [2] * 3
        assert self._drawn_with(drawn) == [
            (OTHER_WIDTH, False, SERIES_MARKER_SIZE_MIN)] * 3

    def test_the_controls_of_the_window_are_not_moved(self, window) -> None:
        manager, _drawn = self._window_with_tubes(window)
        said = _listen(window.plot_style_dialog)
        with manager.print_look():
            assert window.plot_style_dialog.look() == self.USER_LOOK
            assert window.plot_line_width.value() == OTHER_WIDTH
            assert not window.series_markers_cb.isChecked()
        assert said == []

    def test_the_look_comes_back_when_the_taking_fails(self, window) -> None:
        manager, drawn = self._window_with_tubes(window)
        with pytest.raises(RuntimeError):
            with manager.print_look():
                raise RuntimeError("no picture")
        assert manager.renderer.look == self.USER_LOOK
        assert self._drawn_with(drawn) == [
            (OTHER_WIDTH, False, SERIES_MARKER_SIZE_MIN)] * 3

    def test_the_main_window_offers_it_to_the_report(
            self, window, monkeypatch: pytest.MonkeyPatch) -> None:
        asked: Dict = {}
        monkeypatch.setattr("app.plots_export.export_pdf",
                            lambda **kwargs: asked.update(kwargs))
        window.exports.pdf()
        assert asked["print_look"] == window.plot_mgr.print_look

    def test_a_manager_never_asked_draws_as_the_user_set(self) -> None:
        manager = plot_manager()
        assert manager._drawn_for_print is None
        assert manager._series_markers_asked() is False
        assert manager._series_marker_size() == SERIES_MARKER_SIZE


class TestTheProgramStartsWithTheDefaultsOfItsConfig:

    @pytest.fixture
    def configured(self, qapp: QApplication, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("app.main_window.load_app_config", lambda: _config())
        with main_window() as built:
            yield built

    def test_the_window_opens_with_them(self, configured) -> None:
        dialog = configured.plot_style_dialog
        assert dialog.look() == OTHER_DEFAULTS.look
        assert (configured.plot_line_width.value(),
                configured.overlay_pen_style.currentIndex(),
                configured.series_markers_cb.isChecked(),
                configured.series_marker_size.value(),
                configured.heatmap_cmap_combo.currentText()) == (
                    OTHER_WIDTH, 2, True, SERIES_MARKER_SIZE_MAX,
                    COLOR_MAPS[2])

    def test_the_plots_start_with_them_before_anything_is_drawn(
            self, configured) -> None:
        renderer = configured.plot_renderer
        assert renderer.look == OTHER_DEFAULTS.look
        assert renderer.style.palette == TUBE_PALETTES[TUBE_PALETTE_GREY]
        opacity = int(GRID_ALPHAS[OTHER_DEFAULTS.look.grid] * 255)
        assert renderer.plot.getAxis("bottom").grid == opacity
        # the colour map of the config is the one the plots are drawn in
        middle = renderer.style.cmap.map(0.5, mode="qcolor").name()
        assert middle == pg.colormap.get(COLOR_MAPS[2]).map(
            0.5, mode="qcolor").name()
        assert middle != pg.colormap.get(COLOR_MAPS[0]).map(
            0.5, mode="qcolor").name()

    def test_the_first_drawing_uses_them(self, configured) -> None:
        manager = configured.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        drawn = Drawings(manager.renderer)
        manager.render_line_plots()
        series = drawn.series()[0]
        assert (series.line_width, series.pen_style, series.markers, series.marker_size) == (
            OTHER_WIDTH, 2, True, SERIES_MARKER_SIZE_MAX)

    def test_reset_returns_to_them_in_the_program(self, configured) -> None:
        dialog = configured.plot_style_dialog
        dialog.preset_buttons[PRESET_SCREEN].click()
        assert configured.plot_renderer.look != OTHER_DEFAULTS.look
        dialog.reset_btn.click()
        assert configured.plot_renderer.look == OTHER_DEFAULTS.look
        assert configured.plot_line_width.value() == OTHER_WIDTH

    def test_a_program_whose_config_says_nothing_starts_with_its_own(
            self, window) -> None:
        assert window.plot_renderer.look == PlotLook()
        assert window.plot_style_dialog.look() == PlotLook()


class TestTheMovedControlsKeepTheirWiring:
    """The controls the plot panel used to hold stand in the window now
    and do what they did."""

    MOVED = ("plot_line_width", "overlay_pen_style", "series_markers_cb",
             "series_marker_size", "heatmap_cmap_combo", "heatmap_lock_cb",
             "legend_toggle_btn")

    @staticmethod
    def _wiring(window) -> Dict[str, tuple]:
        """Name on the main window -> how a user moves the control, and
        the method of the plots that must be called for it."""
        manager, renderer = window.plot_mgr, window.plot_renderer
        return {
            # the width and the line of the first tube are read by
            # the three plots of lines: all three are redrawn
            "plot_line_width": (
                lambda: window.plot_line_width.setValue(OTHER_WIDTH),
                manager, "render_line_plots"),
            "overlay_pen_style": (
                lambda: window.overlay_pen_style.setCurrentIndex(1),
                manager, "render_line_plots"),
            "series_markers_cb": (
                lambda: window.series_markers_cb.setChecked(True),
                manager, "render_line_plots"),
            "series_marker_size": (
                lambda: window.series_marker_size.setValue(
                    SERIES_MARKER_SIZE_MAX),
                manager, "render_line_plots"),
            "heatmap_cmap_combo": (
                lambda: window.heatmap_cmap_combo.setCurrentIndex(1),
                renderer, "update_heatmap_colorbars_cmap"),
            "heatmap_lock_cb": (
                lambda: window.heatmap_lock_cb.setChecked(True),
                renderer, "set_heatmap_scale_locked"),
            "legend_toggle_btn": (
                lambda: window.legend_toggle_btn.click(),
                manager, "toggle_legend"),
        }

    def test_every_moved_control_is_pinned(self, window) -> None:
        """The list is read off the builder that moves them."""
        source = inspect.getsource(
            MainWindowBuilders._build_plot_style_dialog)
        moved = set(re.findall(r"self\.(\w+) = dialog\.\w+", source))
        assert moved == set(self.MOVED) == set(self._wiring(window))
        for name in moved:
            assert window.plot_style_dialog.isAncestorOf(
                getattr(window, name)), name

    @pytest.mark.parametrize("name", MOVED)
    def test_moving_it_does_what_it_did_in_the_panel(
            self, window, name: str) -> None:
        act, owner, method = self._wiring(window)[name]
        called = MagicMock()
        setattr(owner, method, called)
        act()
        assert called.call_count == 1

    def test_the_line_of_the_first_tube_goes_into_every_drawing(
            self, window) -> None:
        manager = window.plot_mgr
        manager.points = list(TWO_TUBES)
        manager.series_labels = dict(LABELS)
        drawn = Drawings(manager.renderer)
        window.overlay_pen_style.setCurrentIndex(2)
        assert [series.pen_style for series in drawn.series()] == [2] * 3

    def test_a_manager_without_the_list_draws_the_first_style(self) -> None:
        manager = plot_manager()
        assert manager._overlay_style() == 0

    def test_a_number_being_typed_is_one_choice(self, window) -> None:
        dialog = window.plot_style_dialog
        for spin in (dialog.line_width, dialog.marker_size,
                     dialog.marker_every, dialog.font_spin):
            assert spin.keyboardTracking() is False

    def test_the_renderer_of_the_window_is_the_one_of_its_manager(
            self, window) -> None:
        assert window.plot_renderer is window.plot_mgr.renderer


class TestTheScanSettingsFileCarriesNoLook:
    """"Save scan settings…" keeps the settings of a scan for a tube.
    How the plots are drawn is no part of them: the look lives in the
    "View" window and in its own file."""

    @staticmethod
    def _save(window, path: Path, monkeypatch: pytest.MonkeyPatch) -> Dict:
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *args, **kwargs: (str(path), ""))
        window.settings_file.save()
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _load(window, plot: Dict, path: Path,
              monkeypatch: pytest.MonkeyPatch) -> None:
        path.write_text(json.dumps({"plot": plot}), encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *args, **kwargs: (str(path), ""))
        monkeypatch.setattr(
            "app.scan_settings_file.QMessageBox", MagicMock())
        window.settings_file.load()

    @staticmethod
    def _move_the_window(window) -> None:
        dialog = window.plot_style_dialog
        dialog.set_look(OTHER_LOOK)
        dialog.line_width.setValue(OTHER_DEFAULTS.line_width)
        dialog.overlay_pen_style.setCurrentIndex(
            OTHER_DEFAULTS.overlay_style)
        dialog.markers_cb.setChecked(OTHER_DEFAULTS.markers)
        dialog.marker_size.setValue(OTHER_DEFAULTS.marker_size)
        dialog.cmap_combo.setCurrentIndex(
            COLOR_MAPS.index(OTHER_DEFAULTS.colormap))

    def test_nothing_of_the_look_is_saved(
            self, window, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._move_the_window(window)
        path = tmp_path / "settings.json"
        saved = self._save(window, path, monkeypatch)
        assert set(saved["plot"]) == {"ia_max", "ug2_mode", "ug2_calc"}
        written = path.read_text(encoding="utf-8")
        keys = [name[len(CONFIG_PREFIX):]
                for name in ViewDefaults().to_config()] + ["look"]
        assert [key for key in keys if f'"{key}"' in written] == []

    def test_a_file_that_carries_a_look_does_not_move_the_window(
            self, window, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A file saved by an earlier version, or edited by hand."""
        self._move_the_window(window)
        dialog = window.plot_style_dialog
        self._load(window, {
            "look": PlotLook().to_settings(), "markers": False,
            "marker_size": SERIES_MARKER_SIZE, "overlay_style": 0,
            "colormap": COLOR_MAPS[0], "line_width": DEFAULT_LINE_WIDTH,
        }, tmp_path / "settings.json", monkeypatch)
        assert dialog.current_defaults() == OTHER_DEFAULTS

    def test_the_settings_of_the_scan_are_saved_and_come_back(
            self, window, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        window.ia_max_input.setValue(77.0)
        path = tmp_path / "settings.json"
        saved = self._save(window, path, monkeypatch)
        assert saved["plot"]["ia_max"] == 77.0
        self._load(window, {"ia_max": 55.0}, path, monkeypatch)
        assert window.ia_max_input.value() == 55.0


class TestTheDefaultsWrittenToTheirFile:
    """``config/view.json`` is the one config file the program writes."""

    @pytest.fixture
    def project(self, monkeypatch: pytest.MonkeyPatch,
                tmp_path: Path) -> Path:
        """A project root of its own for the config module."""
        from lm19 import app_config

        root = tmp_path / "project"
        module = root / "lm19" / "app_config.py"
        module.parent.mkdir(parents=True)
        module.write_text("# stands in for the module path\n",
                          encoding="utf-8")
        monkeypatch.setattr(app_config, "__file__", str(module))
        # the real path function: these tests are about where the file
        # of the look is written
        monkeypatch.setattr(app_config, "view_config_path",
                            REAL_VIEW_CONFIG_PATH)
        (root / "config").mkdir()
        # before anything is written: the path function reads the module
        # path when it is called, so the file is this project's, not the
        # operator's
        assert root in app_config.view_config_path().parents
        return root

    @staticmethod
    def _stored(values: Dict) -> Dict:
        return {name[len(CONFIG_PREFIX):]: value
                for name, value in values.items()}

    def test_they_are_written_to_their_file_alone(
            self, project: Path) -> None:
        from lm19 import app_config

        folder = project / "config"
        general = folder / "app.json"
        general.write_text('{"plot_ia_max": 77.0}\n', encoding="utf-8")
        before = general.read_bytes()
        values = OTHER_DEFAULTS.to_config()
        written = app_config.save_view_settings(values)
        assert written == folder / f"{CONFIG_LABEL}.json"
        assert written == app_config.view_config_path()
        raw = written.read_bytes()
        assert json.loads(raw.decode("utf-8")) == self._stored(values)
        assert b"\r" not in raw and raw.endswith(b"\n")
        # the general config is read only
        assert general.read_bytes() == before
        assert sorted(item.name for item in folder.iterdir()) == [
            "app.json", f"{CONFIG_LABEL}.json"]

    def test_the_program_starts_with_what_was_written(
            self, project: Path) -> None:
        from lm19 import app_config

        app_config.save_view_settings(OTHER_DEFAULTS.to_config())
        assert view_defaults(app_config.load_app_config()) == OTHER_DEFAULTS

    def test_keys_that_are_not_given_stay(self, project: Path) -> None:
        from lm19 import app_config

        target = project / "config" / f"{CONFIG_LABEL}.json"
        target.write_text(json.dumps(
            {"grid": GRID_LIGHT, "font_pt": OTHER_FONT_PT, "by_hand": 1}),
            encoding="utf-8")
        app_config.save_view_settings({CONFIG_PREFIX + "grid": GRID_STRONG})
        assert json.loads(target.read_text(encoding="utf-8")) == {
            "grid": GRID_STRONG, "font_pt": OTHER_FONT_PT, "by_hand": 1}

    @pytest.mark.parametrize("name", [
        "plot_ia_max", "scan_comm_retries", "no_such_field"])
    def test_a_field_of_another_file_is_refused(
            self, project: Path, name: str) -> None:
        from lm19 import app_config

        with pytest.raises(ValueError):
            app_config.save_view_settings(
                {CONFIG_PREFIX + "grid": GRID_STRONG, name: 1})
        assert list((project / "config").iterdir()) == []

    @pytest.mark.parametrize("content", ["[1, 2]\n", "{broken"])
    def test_a_file_that_is_no_object_is_not_overwritten(
            self, project: Path, content: str) -> None:
        from lm19 import app_config

        target = project / "config" / f"{CONFIG_LABEL}.json"
        target.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            app_config.save_view_settings(OTHER_DEFAULTS.to_config())
        assert target.read_text(encoding="utf-8") == content

    def test_a_file_not_written_yet_is_no_fault(
            self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from lm19 import app_config

        warned: List[str] = []
        monkeypatch.setattr(app_config, "_warn_config", warned.append)
        config = app_config.load_app_config()
        assert view_defaults(config) == ViewDefaults()
        # the files the program does not write are missed aloud ...
        assert any("app.json" in message for message in warned)
        # ... the one it writes itself is not
        assert [message for message in warned
                if f"{CONFIG_LABEL}.json" in message] == []


class TestTheWindowAsksForItsDefaultsToBeSaved:

    def test_the_button_only_asks(self, dialog: PlotStyleDialog) -> None:
        asked: List[int] = []
        dialog.defaults_wanted.connect(lambda: asked.append(1))
        button = dialog.save_defaults_btn
        assert button.text() == t("plot.View_save_defaults") != (
            "plot.View_save_defaults")
        button.click()
        assert asked == [1]
        assert dialog.look() == PlotLook()

    def test_the_controls_are_read_as_defaults(
            self, dialog: PlotStyleDialog) -> None:
        dialog.set_look(OTHER_LOOK)
        dialog.line_width.setValue(OTHER_DEFAULTS.line_width)
        dialog.overlay_pen_style.setCurrentIndex(
            OTHER_DEFAULTS.overlay_style)
        dialog.markers_cb.setChecked(OTHER_DEFAULTS.markers)
        dialog.marker_size.setValue(OTHER_DEFAULTS.marker_size)
        dialog.cmap_combo.setCurrentIndex(
            COLOR_MAPS.index(OTHER_DEFAULTS.colormap))
        # the preview in greys is on, and is no default
        assert dialog.look().grey_preview
        assert dialog.current_defaults() == OTHER_DEFAULTS

    def test_reset_returns_to_the_defaults_taken_last(
            self, dialog: PlotStyleDialog) -> None:
        dialog.set_defaults(OTHER_DEFAULTS)
        # taking defaults moves no control
        assert dialog.current_defaults() == ViewDefaults()
        dialog.reset_btn.click()
        assert dialog.current_defaults() == OTHER_DEFAULTS

    def test_every_locale_has_the_texts_of_the_button(self) -> None:
        for path in sorted(LOCALES_DIR.glob("*.json")):
            texts = json.loads(path.read_text(encoding="utf-8"))
            assert texts["plot"]["View_save_defaults_ask"].strip()
            assert "%{error}" in texts["plot"]["View_save_defaults_failed"]
            # the hint names the file that is written
            assert f"{CONFIG_LABEL}.json" in texts["tip"][
                "View_save_defaults"], path.name


class TestTheDefaultsButtonInTheProgram:

    @pytest.fixture
    def written(self, monkeypatch: pytest.MonkeyPatch) -> List[Dict]:
        """What the program asked to be written; no file is touched."""
        calls: List[Dict] = []
        monkeypatch.setattr(
            "app.main_window_builders.save_view_settings",
            lambda values: calls.append(dict(values)))
        return calls

    @staticmethod
    def _answer(monkeypatch: pytest.MonkeyPatch, answer) -> List[tuple]:
        asked: List[tuple] = []

        def question(*args, **kwargs):
            asked.append(args)
            return answer

        monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
        return asked

    @staticmethod
    def _move_the_window(window) -> None:
        TestTheScanSettingsFileCarriesNoLook._move_the_window(window)

    def test_a_confirmed_click_writes_the_choices(
            self, window, written: List[Dict],
            monkeypatch: pytest.MonkeyPatch) -> None:
        asked = self._answer(monkeypatch, QMessageBox.StandardButton.Yes)
        self._move_the_window(window)
        dialog = window.plot_style_dialog
        dialog.save_defaults_btn.click()
        assert len(asked) == 1
        assert asked[0][2] == t("plot.View_save_defaults_ask")
        assert written == [OTHER_DEFAULTS.to_config()]
        # the running program has them as its defaults from now on
        assert view_defaults(window.app_config) == OTHER_DEFAULTS
        dialog.preset_buttons[PRESET_SCREEN].click()
        dialog.reset_btn.click()
        assert dialog.current_defaults() == OTHER_DEFAULTS

    def test_a_click_not_confirmed_writes_nothing(
            self, window, written: List[Dict],
            monkeypatch: pytest.MonkeyPatch) -> None:
        self._answer(monkeypatch, QMessageBox.StandardButton.No)
        self._move_the_window(window)
        dialog = window.plot_style_dialog
        dialog.save_defaults_btn.click()
        assert written == []
        assert view_defaults(window.app_config) == ViewDefaults()
        dialog.reset_btn.click()
        assert dialog.current_defaults() == ViewDefaults()

    @pytest.mark.parametrize("fault", [
        OSError("the file is read-only"),
        ValueError("the file holds no object")])
    def test_a_file_that_cannot_be_written_is_told_of(
            self, window, monkeypatch: pytest.MonkeyPatch,
            fault: Exception) -> None:
        self._answer(monkeypatch, QMessageBox.StandardButton.Yes)

        def failing(values: Dict) -> None:
            raise fault

        monkeypatch.setattr(
            "app.main_window_builders.save_view_settings", failing)
        told: List[tuple] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            staticmethod(lambda *args, **kwargs: told.append(args)))
        self._move_the_window(window)
        dialog = window.plot_style_dialog
        dialog.save_defaults_btn.click()
        assert len(told) == 1
        assert told[0][2] == t("plot.View_save_defaults_failed",
                               error=str(fault))
        assert str(fault) in told[0][2]
        # the defaults of the program are what they were
        assert view_defaults(window.app_config) == ViewDefaults()
        dialog.reset_btn.click()
        assert dialog.current_defaults() == ViewDefaults()


class TestALegendThatIsStyledOnce:

    def test_placing_goes_through_the_styled_legend(
            self, renderer: PlotRenderer) -> None:
        """The legend the look places is the one the plot carries."""
        _draw(renderer, TWO_TUBES, families=False)
        item = renderer.plot.getPlotItem()
        assert styled_legend(item) is item.legend
        assert item.legend.placed_corner == CORNER_TOP_LEFT
