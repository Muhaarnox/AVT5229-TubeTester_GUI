"""The "View" window: the look of the line plots, tuned live.

A window that stays open beside the plots. It holds the controls of
how the 2D, Transfer and Curves plots are drawn — line width, markers,
curve labels, colours, grid, text size, legend — and the presets that
set a whole look in one click (the screen, a colour print, a
black-and-white print). The window only holds the controls and says
what they read (:meth:`PlotStyleDialog.look`); the main window wires
them to the plots.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import Dict, Iterator, Optional

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.widget_factory import make_double_spinbox, make_int_spinbox
from i18n_setup import t
from lm19.plot_look import (
    CORNER_BOTTOM_LEFT,
    CORNER_BOTTOM_RIGHT,
    CORNER_TOP_LEFT,
    CORNER_TOP_RIGHT,
    GRID_LIGHT,
    GRID_NORMAL,
    GRID_OFF,
    GRID_STRONG,
    LABEL_DETAIL_NAMED,
    LABEL_DETAIL_NUMBER,
    LABEL_DETAIL_UNIT,
    LOOK_PRESETS,
    MARKER_EVERY_MAX,
    PRESET_PRINT_BW,
    PRESET_PRINT_COLOR,
    PRESET_SCREEN,
    TUBE_PALETTE_COLOR_BLIND,
    TUBE_PALETTE_GREY,
    TUBE_PALETTE_STANDARD,
    LookPreset,
    PlotLook,
    ViewDefaults,
    look_preset,
)
from lm19.plot_style import (
    COLOR_MAPS,
    LINE_WIDTH_MAX,
    LINE_WIDTH_MIN,
    PLOT_FONT_PT_MAX,
    PLOT_FONT_PT_MIN,
    PRINT_SCALE_KEPT_SHARE,
    SERIES_MARKER_SIZE_MAX,
    SERIES_MARKER_SIZE_MIN,
)
from lm19.constants import PERCENT

# ── module local constants ──
# i18n keys of the items of the choice lists, in the order shown.
LABEL_DETAIL_KEYS = {
    LABEL_DETAIL_NUMBER: "plot.View_detail_number",
    LABEL_DETAIL_UNIT: "plot.View_detail_unit",
    LABEL_DETAIL_NAMED: "plot.View_detail_named",
}
TUBE_PALETTE_KEYS = {
    TUBE_PALETTE_STANDARD: "plot.View_palette_standard",
    TUBE_PALETTE_COLOR_BLIND: "plot.View_palette_color_blind",
    TUBE_PALETTE_GREY: "plot.View_palette_grey",
}
GRID_KEYS = {
    GRID_OFF: "plot.View_grid_off",
    GRID_LIGHT: "plot.View_grid_light",
    GRID_NORMAL: "plot.View_grid_normal",
    GRID_STRONG: "plot.View_grid_strong",
}
LEGEND_CORNER_KEYS = {
    CORNER_TOP_LEFT: "plot.View_corner_top_left",
    CORNER_TOP_RIGHT: "plot.View_corner_top_right",
    CORNER_BOTTOM_LEFT: "plot.View_corner_bottom_left",
    CORNER_BOTTOM_RIGHT: "plot.View_corner_bottom_right",
}
PRESET_KEYS = {
    PRESET_SCREEN: ("plot.View_preset_screen", "tip.View_preset_screen"),
    PRESET_PRINT_COLOR: ("plot.View_preset_print_color",
                         "tip.View_preset_print_color"),
    PRESET_PRINT_BW: ("plot.View_preset_print_bw",
                      "tip.View_preset_print_bw"),
}
OVERLAY_PEN_GLYPHS = ("—", "- -", "···", "-·-")
_LINE_WIDTH_STEP = 0.5
_SPIN_W = 62
_COMBO_W = 170


def _choice(keys: Dict[str, str], tip_key: str) -> QComboBox:
    """A list of the words of a vocabulary, each item carrying its
    word."""
    combo = QComboBox()
    for word, key in keys.items():
        combo.addItem(t(key), word)
    combo.setMinimumWidth(_COMBO_W)
    combo.setToolTip(t(tip_key))
    return combo


def _check(label_key: str, tip_key: str, checked: bool,
           **tip_args: object) -> QCheckBox:
    box = QCheckBox(t(label_key))
    box.setChecked(checked)
    box.setToolTip(t(tip_key, **tip_args))
    return box


class PlotStyleDialog(QDialog):
    """The controls of the look of the line plots.

    ``changed`` — a choice of the look was made (one signal for a
    preset or a reset, however many controls it moved). The controls
    the plot panel used to hold — line width, the line of the first
    tube, markers and their size, the colour map and the lock of the
    map scales, the legend switch — say nothing through ``changed``:
    the main window wires them as it always did.
    """

    changed = Signal()
    # every choice was put back to what the program starts with
    was_reset = Signal()
    # the choices are asked to be made the defaults of the program
    defaults_wanted = Signal()

    def __init__(self, parent: Optional[QWidget] = None,
                 defaults: Optional[ViewDefaults] = None) -> None:
        """``defaults`` — what the window opens with and its reset
        returns to (the defaults of the config); the program's own
        where none are given."""
        super().__init__(parent)
        self.setWindowTitle(t("plot.View_title"))
        self._quiet = False
        self._defaults = defaults or ViewDefaults()
        defaults = self._defaults.look
        layout = QVBoxLayout(self)
        layout.addWidget(self._build_presets())
        # two columns: the window stands beside the plots, and a tall
        # one would not fit a laptop screen
        columns = QHBoxLayout()
        left, right = QVBoxLayout(), QVBoxLayout()
        left.addWidget(self._build_lines(defaults))
        left.addWidget(self._build_labels(defaults))
        left.addStretch(1)
        right.addWidget(self._build_colours(defaults))
        right.addWidget(self._build_grid_and_text(defaults))
        right.addWidget(self._build_legend(defaults))
        right.addStretch(1)
        columns.addLayout(left)
        columns.addLayout(right)
        layout.addLayout(columns)
        self.grey_cb = _check("plot.View_grey", "tip.View_grey",
                              defaults.grey_preview)
        layout.addWidget(self.grey_cb)
        layout.addLayout(self._build_buttons())
        # a number being typed is one choice, not one per digit
        for spin in (self.line_width, self.marker_size, self.marker_every,
                     self.font_spin):
            spin.setKeyboardTracking(False)
        # the lists stand at their first word until told: start them
        # from the look the program starts with
        self._put(defaults)
        for box in (self.labels_cb, self.label_levels_cb, self.scale_cut_cb,
                    self.legend_names_cb, self.grey_cb,
                    self.marker_hollow_cb):
            box.toggled.connect(self._say_changed)
        for combo in (self.label_detail, self.tube_palette, self.grid_combo,
                      self.legend_corner):
            combo.currentIndexChanged.connect(self._say_changed)
        for spin in (self.marker_every, self.font_spin):
            spin.valueChanged.connect(self._say_changed)
        self.labels_cb.toggled.connect(self._follow_the_labels_switch)
        # (a switch that stands where the program starts with says nothing)
        self._follow_the_labels_switch(self.labels_cb.isChecked())

    # ── the sections ──

    def _build_presets(self) -> QGroupBox:
        box = QGroupBox(t("plot.View_presets"))
        row = QHBoxLayout(box)
        self.preset_buttons: Dict[str, QPushButton] = {}
        for name in LOOK_PRESETS:
            label_key, tip_key = PRESET_KEYS[name]
            button = QPushButton(t(label_key))
            button.setToolTip(t(tip_key))
            button.setAutoDefault(False)
            button.clicked.connect(
                lambda _checked=False, name=name: self.apply_preset(name))
            self.preset_buttons[name] = button
            row.addWidget(button)
        row.addStretch(1)
        return box

    def _build_lines(self, defaults: PlotLook) -> QGroupBox:
        box = QGroupBox(t("plot.View_lines"))
        form = QFormLayout(box)
        self.line_width = make_double_spinbox(
            min_val=LINE_WIDTH_MIN, max_val=LINE_WIDTH_MAX,
            value=self._defaults.line_width, step=_LINE_WIDTH_STEP,
            fixed_width=_SPIN_W, tooltip_key="tip.Line_width")
        form.addRow(t("plot.Line"), self.line_width)
        self.overlay_pen_style = QComboBox()
        self.overlay_pen_style.addItems(list(OVERLAY_PEN_GLYPHS))
        self.overlay_pen_style.setCurrentIndex(self._defaults.overlay_style)
        self.overlay_pen_style.setFixedWidth(_SPIN_W)
        self.overlay_pen_style.setToolTip(t("tip.Overlay_style"))
        form.addRow(t("plot.Overlay_style"), self.overlay_pen_style)
        self.markers_cb = _check("plot.Series_markers", "tip.Series_markers",
                                 self._defaults.markers)
        # the size stands at its checkbox, without a label of its own,
        # and is live only with it
        self.marker_size = make_int_spinbox(
            min_val=SERIES_MARKER_SIZE_MIN, max_val=SERIES_MARKER_SIZE_MAX,
            value=self._defaults.marker_size, fixed_width=_SPIN_W)
        self.marker_size.setToolTip(t(
            "tip.Series_marker_size", min=SERIES_MARKER_SIZE_MIN,
            max=SERIES_MARKER_SIZE_MAX))
        self.marker_size.setEnabled(self._defaults.markers)
        self.markers_cb.toggled.connect(self.marker_size.setEnabled)
        # hollow or filled is said of the markers of the tubes, and is
        # live only with them, as their size is
        self.marker_hollow_cb = _check(
            "plot.View_marker_hollow", "tip.View_marker_hollow",
            defaults.marker_hollow)
        self.marker_hollow_cb.setEnabled(self._defaults.markers)
        self.markers_cb.toggled.connect(self.marker_hollow_cb.setEnabled)
        markers = QHBoxLayout()
        markers.addWidget(self.markers_cb)
        markers.addWidget(self.marker_size)
        markers.addWidget(self.marker_hollow_cb)
        markers.addStretch(1)
        form.addRow(markers)
        self.marker_every = make_int_spinbox(
            min_val=1, max_val=MARKER_EVERY_MAX, value=defaults.marker_every,
            fixed_width=_SPIN_W, tooltip_key="tip.View_marker_every")
        form.addRow(t("plot.View_marker_every"), self.marker_every)
        return box

    def _build_labels(self, defaults: PlotLook) -> QGroupBox:
        box = QGroupBox(t("plot.View_labels"))
        form = QFormLayout(box)
        self.labels_cb = _check("plot.View_labels_show",
                                "tip.View_labels_show", defaults.labels)
        form.addRow(self.labels_cb)
        self.label_detail = _choice(LABEL_DETAIL_KEYS,
                                    "tip.View_label_detail")
        form.addRow(t("plot.View_label_detail"), self.label_detail)
        self.label_levels_cb = _check(
            "plot.View_label_levels", "tip.View_label_levels",
            defaults.label_levels)
        form.addRow(self.label_levels_cb)
        return box

    def _build_colours(self, defaults: PlotLook) -> QGroupBox:
        box = QGroupBox(t("plot.View_colours"))
        form = QFormLayout(box)
        self.tube_palette = _choice(TUBE_PALETTE_KEYS,
                                    "tip.View_tube_palette")
        form.addRow(t("plot.View_tube_palette"), self.tube_palette)
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(list(COLOR_MAPS))
        self.cmap_combo.setCurrentIndex(
            COLOR_MAPS.index(self._defaults.colormap))
        self.cmap_combo.setMinimumWidth(_COMBO_W)
        self.cmap_combo.setToolTip(t("tip.Heatmap_colormap"))
        form.addRow(t("plot.Heatmap_colormap"), self.cmap_combo)
        self.scale_cut_cb = _check(
            "plot.View_scale_cut", "tip.View_scale_cut", defaults.scale_cut,
            share=round(PRINT_SCALE_KEPT_SHARE * PERCENT))
        form.addRow(self.scale_cut_cb)
        self.lock_cb = _check("plot.Heatmap_lock", "tip.Heatmap_lock", False)
        form.addRow(self.lock_cb)
        return box

    def _build_grid_and_text(self, defaults: PlotLook) -> QGroupBox:
        box = QGroupBox(t("plot.View_grid_text"))
        form = QFormLayout(box)
        self.grid_combo = _choice(GRID_KEYS, "tip.View_grid")
        form.addRow(t("plot.View_grid"), self.grid_combo)
        self.font_spin = make_int_spinbox(
            min_val=PLOT_FONT_PT_MIN, max_val=PLOT_FONT_PT_MAX,
            value=defaults.font_pt, fixed_width=_SPIN_W)
        self.font_spin.setToolTip(t(
            "tip.View_font", min=PLOT_FONT_PT_MIN, max=PLOT_FONT_PT_MAX))
        form.addRow(t("plot.View_font"), self.font_spin)
        return box

    def _build_legend(self, defaults: PlotLook) -> QGroupBox:
        box = QGroupBox(t("plot.View_legend"))
        form = QFormLayout(box)
        self.legend_btn = QPushButton(t("plot.Hide_legend"))
        self.legend_btn.setToolTip(t("tip.Legend_toggle"))
        self.legend_btn.setAutoDefault(False)
        form.addRow(self.legend_btn)
        self.legend_corner = _choice(LEGEND_CORNER_KEYS,
                                     "tip.View_legend_corner")
        form.addRow(t("plot.View_legend_corner"), self.legend_corner)
        self.legend_names_cb = _check(
            "plot.View_legend_names", "tip.View_legend_names",
            defaults.legend_names)
        form.addRow(self.legend_names_cb)
        return box

    def _build_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.reset_btn = QPushButton(t("plot.View_reset"))
        self.reset_btn.setToolTip(t("tip.View_reset"))
        self.reset_btn.setAutoDefault(False)
        self.reset_btn.clicked.connect(self.reset)
        row.addWidget(self.reset_btn)
        # the window only asks: the file is written by its owner
        self.save_defaults_btn = QPushButton(t("plot.View_save_defaults"))
        self.save_defaults_btn.setToolTip(t("tip.View_save_defaults"))
        self.save_defaults_btn.setAutoDefault(False)
        self.save_defaults_btn.clicked.connect(self.defaults_wanted)
        row.addWidget(self.save_defaults_btn)
        row.addStretch(1)
        # a button of its own, not a standard one: the standard buttons
        # of the toolkit do not follow the language of the program
        self.close_btn = QPushButton(t("plot.View_close"))
        self.close_btn.setToolTip(t("tip.View_close"))
        self.close_btn.setAutoDefault(False)
        self.close_btn.clicked.connect(self.close)
        row.addWidget(self.close_btn)
        return row

    # ── what the controls read ──

    def look(self) -> PlotLook:
        """The look the controls of the window read now."""
        return PlotLook(
            labels=self.labels_cb.isChecked(),
            label_detail=self.label_detail.currentData(),
            label_levels=self.label_levels_cb.isChecked(),
            marker_every=self.marker_every.value(),
            marker_hollow=self.marker_hollow_cb.isChecked(),
            scale_cut=self.scale_cut_cb.isChecked(),
            tube_palette=self.tube_palette.currentData(),
            grid=self.grid_combo.currentData(),
            legend_corner=self.legend_corner.currentData(),
            legend_names=self.legend_names_cb.isChecked(),
            font_pt=self.font_spin.value(),
            grey_preview=self.grey_cb.isChecked(),
        )

    def current_defaults(self) -> ViewDefaults:
        """What the controls read now, as defaults: the look without
        its preview in greys, and the controls beside the look."""
        return ViewDefaults(
            look=replace(self.look(), grey_preview=False),
            line_width=self.line_width.value(),
            overlay_style=self.overlay_pen_style.currentIndex(),
            markers=self.markers_cb.isChecked(),
            marker_size=self.marker_size.value(),
            colormap=self.cmap_combo.currentText(),
        )

    def set_defaults(self, defaults: ViewDefaults) -> None:
        """Take new defaults: the reset returns to them from now on.
        The controls are left as they are."""
        self._defaults = defaults

    def set_look(self, look: PlotLook) -> None:
        """Put the controls where ``look`` says; ``changed`` is said
        once."""
        self._put(look)
        self.changed.emit()

    def _put(self, look: PlotLook) -> None:
        """Put the controls where ``look`` says, saying nothing."""
        self._quiet = True
        try:
            self.labels_cb.setChecked(look.labels)
            self.label_detail.setCurrentIndex(
                self.label_detail.findData(look.label_detail))
            self.label_levels_cb.setChecked(look.label_levels)
            self.marker_every.setValue(look.marker_every)
            self.marker_hollow_cb.setChecked(look.marker_hollow)
            self.scale_cut_cb.setChecked(look.scale_cut)
            self.tube_palette.setCurrentIndex(
                self.tube_palette.findData(look.tube_palette))
            self.grid_combo.setCurrentIndex(
                self.grid_combo.findData(look.grid))
            self.legend_corner.setCurrentIndex(
                self.legend_corner.findData(look.legend_corner))
            self.legend_names_cb.setChecked(look.legend_names)
            self.font_spin.setValue(look.font_pt)
            self.grey_cb.setChecked(look.grey_preview)
        finally:
            self._quiet = False

    def apply_preset(self, name: str) -> None:
        """Set the look of a preset: the choices of this window it
        names and, of the controls the main window wires, the line
        width and the markers. What a preset does not speak of — the
        legend, the text size, the preview in greys — stays."""
        preset: LookPreset = look_preset(name)
        shown = self.look()
        with self._as_one_change():
            self.line_width.setValue(preset.line_width)
            self.markers_cb.setChecked(preset.markers)
            self.marker_size.setValue(preset.marker_size)
        self.set_look(preset.over(shown))

    def reset(self) -> None:
        """Every choice of the window back to what the program starts
        with: its own defaults, or those the config gives."""
        start = self._defaults
        self.cmap_combo.setCurrentIndex(COLOR_MAPS.index(start.colormap))
        self.lock_cb.setChecked(False)
        with self._as_one_change():
            self.overlay_pen_style.setCurrentIndex(start.overlay_style)
            self.line_width.setValue(start.line_width)
            self.markers_cb.setChecked(start.markers)
            self.marker_size.setValue(start.marker_size)
        self.set_look(start.look)
        self.was_reset.emit()

    @contextmanager
    def _as_one_change(self) -> Iterator[None]:
        """Move the controls the main window wires without each of them
        redrawing the plots on its own: the ``changed`` that follows
        redraws them once, with all of them read."""
        held = [QSignalBlocker(control) for control in (
            self.line_width, self.overlay_pen_style, self.markers_cb, self.marker_size)]
        try:
            yield
        finally:
            for blocker in held:
                blocker.unblock()
            # the size and the fill follow their checkbox by a signal
            # that was held
            self.marker_size.setEnabled(self.markers_cb.isChecked())
            self.marker_hollow_cb.setEnabled(self.markers_cb.isChecked())

    def _say_changed(self, *_args: object) -> None:
        if not self._quiet:
            self.changed.emit()

    def _follow_the_labels_switch(self, shown: bool) -> None:
        """What a label says matters only while labels are shown."""
        self.label_detail.setEnabled(shown)
        self.label_levels_cb.setEnabled(shown)
