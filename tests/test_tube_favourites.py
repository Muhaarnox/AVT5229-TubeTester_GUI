"""The favourite tubes of the reference: the star of the card, the rows
that have one, and the list kept in config/view.json.

The file is the one the "View" window writes its defaults to: each writer
must leave the keys of the other alone.
"""
from __future__ import annotations

import dataclasses
import json
import logging
from typing import List

import pytest
from PySide6.QtCore import Qt

import app.tube_browser as tb
from app.tube_browser import COL_MARK, COLUMNS, TubeBrowser
from app.tube_card_text import STAR_OFF, STAR_ON
from i18n_setup import t
from lm19 import app_config
from lm19.app_config import (
    FAVOURITE_TUBES_KEY,
    load_favourite_tubes,
    save_favourite_tubes,
    save_view_settings,
)
from lm19.plot_look import CONFIG_PREFIX
from tests._tube_fixtures import world_data

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture()
def browser(tmp_path):
    widget = TubeBrowser(world_data(tmp_path))
    yield widget
    widget.close()


def _stored() -> dict:
    return json.loads(app_config.view_config_path().read_text(encoding="utf-8"))


def _mark_texts(browser: TubeBrowser) -> dict:
    column = [c.code for c in COLUMNS].index(COL_MARK)
    return {key: browser.table.item(row, column).text()
            for row, key in enumerate(browser.shown_keys())}


class TestTheFile:

    def test_there_are_none_before_the_first_star(self, monkeypatch) -> None:
        warned: List[str] = []
        monkeypatch.setattr(app_config, "_warn_config", warned.append)
        assert load_favourite_tubes() == [] and warned == []

    def test_they_come_back_in_the_order_given_each_once(self) -> None:
        save_favourite_tubes(["6SN7", "EL84", "6SN7"])
        assert _stored()[FAVOURITE_TUBES_KEY] == ["6SN7", "EL84"]
        assert load_favourite_tubes() == ["6SN7", "EL84"]

    def test_the_two_writers_of_the_file_leave_each_other_alone(self) -> None:
        save_view_settings({CONFIG_PREFIX + "font_pt": 11})
        save_favourite_tubes(["EL84"])
        save_view_settings({CONFIG_PREFIX + "grid": "light"})
        assert _stored() == {"font_pt": 11, FAVOURITE_TUBES_KEY: ["EL84"], "grid": "light"}

    def test_the_program_starts_with_the_key_in_the_file(self, caplog) -> None:
        """The key of the favourites is no field of the config: the loader
        reads the rest of the file around it and says nothing of it."""
        save_view_settings({CONFIG_PREFIX + "font_pt": 11})
        save_favourite_tubes(["EL84"])
        with caplog.at_level(logging.WARNING):
            config = app_config.load_app_config()
        assert config.view_font_pt == 11
        assert not [record for record in caplog.records
                    if FAVOURITE_TUBES_KEY in record.getMessage()]

    @pytest.mark.parametrize("stored", ["EL84", {"EL84": 1}, ["EL84", 6550], None])
    def test_a_list_of_another_shape_is_none_and_said(self, stored, monkeypatch) -> None:
        warned: List[str] = []
        monkeypatch.setattr(app_config, "_warn_config", warned.append)
        path = app_config.view_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({FAVOURITE_TUBES_KEY: stored}), encoding="utf-8")
        assert load_favourite_tubes() == []
        assert len(warned) == 1 and FAVOURITE_TUBES_KEY in warned[0]


class TestTheStarOfTheCard:

    def test_it_says_whether_the_row_selected_is_a_favourite(self, browser) -> None:
        browser.set_favourite("EL84", True)
        browser.select_key("EL84")
        star = browser.card.w.star_button
        assert star.isChecked() and star.text() == STAR_ON
        browser.select_key("6SC7")
        assert not star.isChecked() and star.text() == STAR_OFF

    def test_a_click_gives_the_star_and_keeps_it(self, browser) -> None:
        browser.select_key("EL84")
        browser.card.w.star_button.click()
        assert browser.favourites() == ["EL84"] == load_favourite_tubes()
        assert browser.card.w.star_button.text() == STAR_ON
        marks = _mark_texts(browser)
        assert marks.pop("EL84") == STAR_ON and set(marks.values()) == {""}

    def test_a_second_click_takes_it_back(self, browser) -> None:
        for key in ("EL84", "6SC7"):
            browser.set_favourite(key, True)
        browser.select_key("EL84")
        browser.card.w.star_button.click()
        assert browser.favourites() == ["6SC7"] == load_favourite_tubes()
        assert browser.card.w.star_button.text() == STAR_OFF
        assert _mark_texts(browser)["EL84"] == ""

    def test_the_card_is_not_filled_again(self, browser, monkeypatch) -> None:
        """Filling it would drop the scans ticked on its overlay page."""
        browser.select_key("EL84")
        filled: List[object] = []
        monkeypatch.setattr(browser.card, "set_record", filled.append)
        browser.card.w.star_button.click()
        assert filled == [] and browser.favourites() == ["EL84"]

    def test_a_search_leaves_the_stars_in_the_table(self, browser) -> None:
        browser.set_favourite("EL84", True)
        browser.set_search_text("el")
        marks = _mark_texts(browser)
        assert marks.pop("EL84") == STAR_ON and set(marks.values()) <= {""}

    def test_the_star_is_no_tick_for_the_comparison(self, browser) -> None:
        browser.set_favourite("EL84", True)
        assert browser.marks() == []
        column = [c.code for c in COLUMNS].index(COL_MARK)
        row = browser.shown_keys().index("EL84")
        assert browser.table.item(row, column).checkState() == Qt.CheckState.Unchecked

    @pytest.mark.parametrize("on, kept", [
        (True, ["6SC7", "ECC83", "EL84"]), (False, ["6SC7", "ECC83"])])
    def test_the_star_given_in_another_window_stays(
            self, browser, tmp_path, on: bool, kept: List[str]) -> None:
        """The picker of the simulator window opens over the reference tab,
        which read its list before."""
        browser.set_favourite("6SC7", True)
        browser.set_favourite("EL84", not on)
        picker = TubeBrowser(dataclasses.replace(
            world_data(tmp_path), favourites=tuple(load_favourite_tubes())))
        try:
            picker.set_favourite("ECC83", True)
        finally:
            picker.close()
        browser.set_favourite("EL84", on)
        assert load_favourite_tubes() == kept == browser.favourites()
        assert {key for key, text in _mark_texts(browser).items()
                if text == STAR_ON} == set(kept)

    def test_what_could_not_be_written_is_said_and_taken_back(
            self, browser, monkeypatch) -> None:
        said: List[tuple] = []
        monkeypatch.setattr(tb.QMessageBox, "warning",
                            lambda parent, title, text: said.append((title, text)))

        def fail(tubes):
            raise OSError("the disk is full")

        monkeypatch.setattr(tb, "save_favourite_tubes", fail)
        browser.select_key("EL84")
        browser.card.w.star_button.click()
        assert said == [(t("tubes.star_title"),
                         t("tubes.star_not_saved", error="the disk is full"))]
        assert browser.favourites() == []
        assert browser.card.w.star_button.text() == STAR_OFF
        assert not browser.card.w.star_button.isChecked()
        assert _mark_texts(browser)["EL84"] == ""


class TestOnlyFavourites:

    def test_the_box_keeps_the_rows_with_a_star(self, browser) -> None:
        for key in ("EL84", "ECC83"):
            browser.set_favourite(key, True)
        everything = browser.shown_keys()
        browser.favourites_check.setChecked(True)
        assert sorted(browser.shown_keys()) == ["ECC83", "EL84"]
        browser.favourites_check.setChecked(False)
        assert browser.shown_keys() == everything

    def test_a_star_taken_back_takes_the_row_away(self, browser) -> None:
        for key in ("EL84", "ECC83"):
            browser.set_favourite(key, True)
        browser.favourites_check.setChecked(True)
        browser.select_key("EL84")
        browser.card.w.star_button.click()
        assert browser.shown_keys() == ["ECC83"]
        # the card is of the row that is left, and has its star
        assert browser.card.record().key == "ECC83"
        assert browser.card.w.star_button.text() == STAR_ON

    def test_new_rows_bring_the_list_of_the_file(self, browser, tmp_path) -> None:
        """Two windows show the reference; each reads the list again when
        it is opened."""
        browser.select_key("EL84")
        browser.set_data(dataclasses.replace(world_data(tmp_path), favourites=("EL84",)))
        assert browser.favourites() == ["EL84"]
        assert _mark_texts(browser)["EL84"] == STAR_ON
        assert browser.card.w.star_button.text() == STAR_ON


def test_the_rows_are_loaded_with_the_list_of_the_file() -> None:

    save_favourite_tubes(["KT88"])
    assert tb.load_reference_data().favourites == ("KT88",)
