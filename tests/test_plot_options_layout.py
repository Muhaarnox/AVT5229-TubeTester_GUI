"""Layout pins for the Measure tab's "Plot options" group.

The group is four rows built by separate ``_build_plot_row_*`` methods,
so a control can be constructed, wired and still never reach a layout —
invisible, with every unit pin on it still green. These pins derive the
placement from the group's own widget tree and assert it against the
intended per-row composition.

Row semantics: 0 = which data, 1 = what is plotted and in which axes,
2 = limit overlays, 3 = working line + drawing style.
"""

import inspect
import re

import pytest
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QPushButton,
    QRadioButton,
    QWidget,
)

from app.main_window_builders import MainWindowBuilders
from i18n_setup import t
from tests._main_window import main_window

pytestmark = [pytest.mark.smoke_ui]


# ── Module local constants ──

# Interactive widget types the group is built from; captions (plain
# QLabel) carry no state and are deliberately not tracked.
_CONTROL_TYPES = (QCheckBox, QComboBox, QPushButton, QRadioButton,
                  QAbstractSpinBox)

# Intended composition, one entry per row of the group.
_ROWS = (
    {"lamp_display_combo", "ug2_display_combo", "lamp_calc_combo",
     "ug2_calc_combo", "clear_plot_btn"},
    {"ug2_mode_series", "ug2_mode_color", "ia_max_input",
     "ia_max_auto_btn", "ua_auto_btn"},
    {"pa_max_cb", "pa_max_input", "pg2_max_cb", "pg2_max_input",
     "ua_max_cb", "ua_max_input", "ia_max_limit_cb",
     "ia_max_limit_input", "model_btn"},
    {"load_line_cb", "ra_sweep_btn", "plot_style_btn"},
)

# How the plots are drawn is tuned in the "View" window: these controls
# stand there and in no row of the group.
_VIEW_WINDOW_CONTROLS = (
    "plot_line_width", "overlay_pen_style", "series_markers_cb",
    "series_marker_size", "heatmap_cmap_combo", "heatmap_lock_cb",
    "legend_toggle_btn",
)

# Crowding budget for a single row. Row 1 once held 10 controls and read
# as a wall; the drawing-style block moved to row 3. Raising this number
# is a UI decision, not a refactor side effect.
_MAX_CONTROLS_PER_ROW = 9

# The row builders themselves are the source of truth for what the group
# creates — a hand-kept list would only repeat the author's blind spots.
_ROW_BUILDERS = tuple(sorted(
    name for name in dir(MainWindowBuilders)
    if name.startswith("_build_plot_row_")))
_SELF_ASSIGN = re.compile(r"self\.(\w+)\s*=\s*(?!=)")


@pytest.fixture(scope="module")
def window(qapp):
    with main_window() as built:
        yield built


def _plot_options_box(window) -> QGroupBox:
    title = t('plot.Plot_options')
    for box in window.findChildren(QGroupBox):
        if box.title() == title:
            return box
    raise AssertionError(f"no group box titled {title!r}")


def _names_by_id(window) -> dict:
    """Widget id → attribute name it is reachable through."""
    return {id(v): k for k, v in vars(window).items()
            if isinstance(v, QWidget)}


def _row_control_names(window, row_index: int) -> set:
    box = _plot_options_box(window)
    row = box.layout().itemAt(row_index).layout()
    assert row is not None, f"row {row_index} is not a layout"
    names = _names_by_id(window)
    out = set()
    for i in range(row.count()):
        w = row.itemAt(i).widget()
        if isinstance(w, _CONTROL_TYPES):
            assert id(w) in names, (
                f"row {row_index} holds an interactive widget that is not "
                f"reachable as a window attribute: {w!r}")
            out.add(names[id(w)])
    return out


class TestPlotOptionsRows:

    def test_group_has_the_expected_row_count(self, window):
        assert _plot_options_box(window).layout().count() == len(_ROWS)

    @pytest.mark.parametrize("index", range(len(_ROWS)))
    def test_row_composition(self, window, index):
        assert _row_control_names(window, index) == _ROWS[index]

    def test_one_expectation_per_row_builder(self, window):
        """_ROWS must track the builders — a fifth row added without an
        entry here would go unpinned."""
        assert len(_ROW_BUILDERS) == len(_ROWS)

    def test_every_control_is_placed_exactly_once(self, window):
        """Source of truth is the builders' own ``self.x = ...`` lines, not
        the group's widget tree: a control that is built and wired but never
        added to a layout has no parent, so it would not show up in the tree
        at all — and every unit pin on it still passes."""
        built = set()
        for meth in _ROW_BUILDERS:
            src = inspect.getsource(getattr(MainWindowBuilders, meth))
            for name in _SELF_ASSIGN.findall(src):
                if isinstance(getattr(window, name, None), _CONTROL_TYPES):
                    built.add(name)
        assert built, "no controls found in the row builders"
        placed: list = []
        for index in range(len(_ROWS)):
            placed.extend(_row_control_names(window, index))
        assert sorted(placed) == sorted(set(placed)), "control placed twice"
        assert built == set(placed)

    def test_no_row_is_overcrowded(self, window):
        """The complaint that started this layout: one row carried the
        whole group while the last one held two controls. Counted on the
        rows the window builds."""
        count = _plot_options_box(window).layout().count()
        built = [_row_control_names(window, i) for i in range(count)]
        assert all(built)
        too_full = {i: len(names) for i, names in enumerate(built)
                    if len(names) > _MAX_CONTROLS_PER_ROW}
        assert too_full == {}

    def test_the_drawing_controls_live_in_the_view_window(self, window):
        """Width, line style, markers, palette, legend switch answer
        "how it is drawn": they stand in the window the button of the
        last row opens, and the group keeps what selects the data."""
        dialog = window.plot_style_dialog
        in_rows = set()
        for index in range(len(_ROWS)):
            in_rows |= _row_control_names(window, index)
        for name in _VIEW_WINDOW_CONTROLS:
            control = getattr(window, name)
            assert dialog.isAncestorOf(control), name
            assert name not in in_rows
        assert "plot_style_btn" in _row_control_names(window, len(_ROWS) - 1)
