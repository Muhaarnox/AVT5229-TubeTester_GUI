"""A text that sends to a button calls it as it is called on the button, in every
language; one thing has one word; and what the narrow places show fits there.

The Russian window sent to "Compare -> Show on main plot", "File -> Import" and
"Apply All", which it has not; "Track Ua" was called two ways; and the bar of a
scan showed two thirds of "HW error - reset on device".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import pytest

from app.main_window import MainWindow
from i18n_setup import available_locales, translator_for
from tests._main_window import main_window
from i18n_setup import locale_override

LOCALES = sorted(available_locales())
LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"

# a text, and the buttons, the tabs and the menus it names
NAMES = [
    ("amp.pp_no_tube_b", ("tab.Compare", "compare.Show_on_main_plot", "menu.File", "menu.Import")),
    ("amp.pp_tube_b_tip", ("tab.Compare", "menu.File", "menu.Import")),
    ("manual.Heater_reason_setpoint_zero", ("manual.Apply_All",)),
    ("health.ctx_Load_to_manual", ("tab.Manual",)),
    ("report.Cert_basis_compare", ("tab.Compare",)),
    ("tip.Overlay_style", ("tab.Compare",)),
    ("tip.View_tube_palette", ("tab.Compare",)),
    ("tip.Tab_Amplifier", ("amp.auto_q",)),
    ("tip.Op_calculator", ("amp.auto_q", "tab.Amplifier")),
    ("tip.Ra_sweep", ("plot.Load_line_label",)),
    ("amp.opt_warn_dft_no_model_fallback", ("amp.hd_dft",)),
    ("amp.opt_warn_min_thd_no_power_floor", ("amp.opt_balanced",)),
    ("tip.Health_filter_verdict", ("quality.Strong", "quality.Good", "quality.Weak", "quality.Replace")),
    ("tip.Health_col_ref", ("health.RefMode_datasheet", "health.RefMode_type", "health.RefMode_personal")),
]


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.parametrize("text, named", NAMES, ids=[text for text, _ in NAMES])
def test_a_text_names_a_button_as_it_is_called(locale: str, text: str, named: Tuple[str, ...]) -> None:
    say = translator_for(locale)
    assert [key for key in named if say(key).strip(" .:") not in say(text)] == []


@pytest.mark.parametrize("english, key", [("Chebyshev", "amp.hd_chebyshev"), ("Balanced", "amp.opt_balanced")])
def test_a_method_and_a_goal_have_their_own_names(english: str, key: str) -> None:
    """"Take the goal "Balanced"" - and the list beside it has another word."""
    left = {locale: [f"{section}.{name}" for section, texts in json.loads(
        (LOCALES_DIR / f"{locale}.json").read_text(encoding="utf-8")).items()
        for name, text in texts.items() if isinstance(text, str) and english in text]
        for locale in LOCALES if translator_for(locale)(key) != english}
    assert left and not any(left.values()), left


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.parametrize("text", ["conn.Emergency_stop", "tip.Reset_all"])
def test_a_stop_says_how_to_go_on(locale: str, text: str) -> None:
    """The window is locked till it is connected anew, and nothing said so. (A
    verb goes by its stem: "connect", "connected".)"""
    say = translator_for(locale)
    assert [key for key in ("conn.Disconnect", "conn.Connect")
            if say(key)[:5].casefold() not in say(text).casefold()] == []


@pytest.mark.parametrize("locale", LOCALES)
@pytest.mark.parametrize("one, other", [("compare.Track_Ua", "health.Ug2_track_ua")])
def test_one_thing_has_one_word(locale: str, one: str, other: str) -> None:
    say = translator_for(locale)
    assert say(one) == say(other)


@pytest.mark.parametrize("key", [
    "health.Baseline_none", "health.Type_ref", "health.Lamp_ID", "health.col_Lamp_ID", "health.Index_line",
    "health.phase_op", "health.phase_uh80", "msg.Hw_error_reset", "amp.class_a_percent",
    "health.Protect_kind_pa", "cal.Wiz_fit_out_of_bounds"])
def test_nothing_of_it_is_left_in_english(key: str) -> None:
    english = translator_for("en")(key)
    # ("% of Pout": the name of a power is one in every language, "of" is not)
    left = [locale for locale in LOCALES if locale != "en" and (
        translator_for(locale)(key) == english or " of " in translator_for(locale)(key))]
    assert left == []


@pytest.mark.smoke_ui
@pytest.mark.timeout(30)
@pytest.mark.parametrize("locale", LOCALES)
class TestWhatTheNarrowPlacesShow:

    @pytest.fixture
    def opened(self, qapp, locale: str):
        """The window in that language, as large as it opens."""
        with locale_override(locale), main_window() as window:
            window.show()
            yield window

    def test_the_bar_of_a_scan(self, opened: MainWindow, locale: str) -> None:
        say, bar = translator_for(locale), opened.scan_progress_bar
        for key in ("msg.Hw_error_reset", "msg.Heater_restoring", "action.Scan_cut_short"):
            text = say(key).replace("%p", "100")
            assert 0 < bar.fontMetrics().horizontalAdvance(text) <= bar.minimumWidth(), text

    def test_the_selectors_of_the_plots_lie_beside_their_labels(self, opened: MainWindow, locale: str) -> None:
        """The lists were held wider than the row had room for, and lay under
        the labels with their arrows."""
        row = [opened._source_label, opened.lamp_display_combo, opened._ug2_display_label,
               opened.ug2_display_combo, opened._calc_lamp_label, opened.lamp_calc_combo,
               opened._ug2_calc_label, opened.ug2_calc_combo, opened.clear_plot_btn]
        for left, right in zip(row, row[1:]):
            assert left.geometry().right() < right.geometry().left(), (left.geometry(), right.geometry())
