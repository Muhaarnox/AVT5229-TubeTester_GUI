"""A CSV column is read in the unit it is written in.

The header of a column may name its unit — "Ia (A)". The importer threw
the unit away with the parentheses and read every current as milliamps:
a file in amps came in a thousand times too small, with no question and
no warning. The unit is now read off the header, shown under the column
in the import dialog — where it can be set for a header that names none
— and applied by the parser.
"""

from __future__ import annotations

from typing import Dict, List

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

import app.import_controller as import_controller
from app.import_dialog import CsvImportDialog
from i18n_setup import t
from lm19 import csv_import
from lm19.csv_import import (
    UNIT_AMP,
    UNIT_KILOVOLT,
    UNIT_MICROAMP,
    UNIT_MILLIAMP,
    UNIT_MILLIVOLT,
    UNIT_VOLT,
    VALID_KEYS,
    detect_columns,
    detect_units,
    parse_csv,
    unit_scale,
    units_for,
    units_not_known,
)

# a point of a small power tube, as the program keeps it
UA_V, UG1_V, UG2_V, IA_MA, IG2_MA, UH_V, IH_A = (
    250.0, -7.5, 240.0, 48.0, 5.5, 6.3, 0.76)
GREEK_MU = chr(0x3BC)
# the letters of the units typed on the keyboard of another alphabet
NATIVE_V, NATIVE_A, NATIVE_MILLI, NATIVE_K = map(chr, (0x412, 0x410, 0x43C, 0x43A))


def _csv(headers: List[str], row: List[float]) -> str:
    return ",".join(headers) + "\n" + ",".join(repr(v) for v in row) + "\n"


class TestTheUnitsOfAQuantity:

    def test_every_quantity_of_a_point_has_its_units(self) -> None:
        for key in VALID_KEYS:
            assert units_for(key), key

    def test_the_first_unit_is_the_one_a_point_is_kept_in(self) -> None:
        for key in VALID_KEYS:
            assert unit_scale(key, units_for(key)[0]) == 1.0, key
        assert units_for("ua")[0] == UNIT_VOLT
        assert units_for("ia")[0] == UNIT_MILLIAMP
        assert units_for("ih")[0] == UNIT_AMP

    @pytest.mark.parametrize("key, unit, scale", [
        ("ia", UNIT_AMP, 1e3), ("ia", UNIT_MICROAMP, 1e-3),
        ("ig2", UNIT_AMP, 1e3), ("ih", UNIT_MILLIAMP, 1e-3),
        ("ua", UNIT_KILOVOLT, 1e3), ("ug1", UNIT_MILLIVOLT, 1e-3),
    ])
    def test_a_unit_scales_to_the_unit_of_the_point(
        self, key: str, unit: str, scale: float,
    ) -> None:
        assert unit_scale(key, unit) == scale

    def test_a_unit_of_another_quantity_is_not_offered(self) -> None:
        assert UNIT_AMP not in units_for("ua")
        assert UNIT_VOLT not in units_for("ia")
        assert UNIT_MICROAMP not in units_for("ih")
        with pytest.raises(KeyError):
            unit_scale("ua", UNIT_AMP)


class TestTheUnitNamedByAHeader:

    def test_the_unit_in_parentheses_is_read(self) -> None:
        headers = ["Ua (V)", "Ug1 (mV)", "Ia (A)", "Ig2 (uA)", "Ih (mA)",
                   "Uh (kV)"]
        assert detect_units(headers) == {
            0: UNIT_VOLT, 1: UNIT_MILLIVOLT, 2: UNIT_AMP, 3: UNIT_MICROAMP,
            4: UNIT_MILLIAMP, 5: UNIT_KILOVOLT}

    def test_brackets_and_spaces_read_the_same(self) -> None:
        assert detect_units(["Ia [A]", "Ia ( mA )", "Ia(A)"]) == {
            0: UNIT_AMP, 1: UNIT_MILLIAMP, 2: UNIT_AMP}

    def test_both_micro_signs_are_microamps(self) -> None:
        assert detect_units([f"Ia ({UNIT_MICROAMP})",
                             f"Ia ({GREEK_MU}A)"]) == {
            0: UNIT_MICROAMP, 1: UNIT_MICROAMP}

    def test_a_header_without_a_unit_names_none(self) -> None:
        assert detect_units(["Ua", "Ia", "Ia (anode)", "Ia ()"]) == {}

    @pytest.mark.parametrize("header, key, unit", [
        (f"Ia ({NATIVE_A})", "ia", UNIT_AMP), (f"Ia [{NATIVE_MILLI}{NATIVE_A}]", "ia", UNIT_MILLIAMP),
        (f"Ia ({NATIVE_MILLI}{NATIVE_K}{NATIVE_A})", "ia", UNIT_MICROAMP),
        (f"Ua, {NATIVE_V}", "ua", UNIT_VOLT), ("Ia, mA", "ia", UNIT_MILLIAMP), ("Ia, A", "ia", UNIT_AMP),
        ("Ia (Amps)", "ia", UNIT_AMP), ("Ia (milliamperes)", "ia", UNIT_MILLIAMP), ("Ua (volt)", "ua", UNIT_VOLT)])
    def test_in_another_alphabet_after_a_comma_or_by_its_name(self, header: str, key: str, unit: str) -> None:
        """They named none, and a file in amps came in as one in milliamps."""
        assert detect_units([header]) == {0: unit} and detect_columns([header]) == {0: key}
        assert units_not_known([header]) == {}

    def test_what_is_none_is_told_from_no_unit_at_all(self) -> None:
        assert units_not_known(["Ia (xA)", "Ua (V)", "Ug1", "Ia, left", "Ih ()"]) == {0: "xA"}

    def test_milli_is_not_mega(self) -> None:
        assert detect_units(["Ia (MA)"]) == {}

    def test_a_bracketed_unit_does_not_hide_the_column(self) -> None:
        assert detect_columns(["Ua [V]", "Ia [A]", "Vg (V)"]) == {
            0: "ua", 1: "ia", 2: "ug1"}


class TestTheParserReadsTheColumnInItsUnit:

    HEADERS = ["Ua", "Ug1", "Ug2", "Ia", "Ig2", "Uh", "Ih"]
    MAPPING = dict(enumerate(VALID_KEYS))

    def test_no_unit_given_is_the_unit_of_the_point(self) -> None:
        row = [UA_V, UG1_V, UG2_V, IA_MA, IG2_MA, UH_V, IH_A]
        point = parse_csv(_csv(self.HEADERS, row), self.MAPPING)[0]
        assert [point[key] for key in VALID_KEYS] == row

    def test_a_file_in_amps_comes_in_as_milliamps(self) -> None:
        row = [UA_V, UG1_V, UG2_V, IA_MA / 1e3, IG2_MA / 1e3, UH_V, IH_A]
        point = parse_csv(_csv(self.HEADERS, row), self.MAPPING,
                          units={3: UNIT_AMP, 4: UNIT_AMP})[0]
        assert point["ia"] == pytest.approx(IA_MA)
        assert point["ig2"] == pytest.approx(IG2_MA)
        # the columns not named keep their unit
        assert (point["ua"], point["ih"]) == (UA_V, IH_A)

    def test_each_column_takes_its_own_unit(self) -> None:
        row = [UA_V / 1e3, UG1_V * 1e3, UG2_V, IA_MA * 1e3, IG2_MA, UH_V,
               IH_A * 1e3]
        point = parse_csv(
            _csv(self.HEADERS, row), self.MAPPING,
            units={0: UNIT_KILOVOLT, 1: UNIT_MILLIVOLT, 3: UNIT_MICROAMP,
                   6: UNIT_MILLIAMP})[0]
        assert [point[key] for key in VALID_KEYS] == pytest.approx(
            [UA_V, UG1_V, UG2_V, IA_MA, IG2_MA, UH_V, IH_A])

    def test_a_unit_of_a_column_left_out_does_nothing(self) -> None:
        row = [UA_V, UG1_V, UG2_V, IA_MA, IG2_MA, UH_V, IH_A]
        mapping = {0: "ua", 1: "ug1", 3: "ia"}
        point = parse_csv(_csv(self.HEADERS, row), mapping,
                          units={3: UNIT_MILLIAMP, 4: UNIT_AMP})[0]
        assert point["ia"] == IA_MA and "ig2" not in point


def _dialog(text: str) -> CsvImportDialog:
    return CsvImportDialog(None, text=text)


class TestTheDialogShowsAndSetsTheUnit:

    IN_AMPS = _csv(["Ua (V)", "Ug1 (V)", "Ia (A)", "Ih (mA)", "note"],
                   [UA_V, UG1_V, IA_MA / 1e3, IH_A * 1e3, 1.0])
    BARE = _csv(["Ua", "Ug1", "Ia"], [UA_V, UG1_V, IA_MA / 1e3])

    def test_the_unit_of_the_header_stands_under_its_column(
        self, qapp,
    ) -> None:
        dialog = _dialog(self.IN_AMPS)
        try:
            assert dialog.column_mapping == {
                0: "ua", 1: "ug1", 2: "ia", 3: "ih"}
            assert dialog.column_units == {
                0: UNIT_VOLT, 1: UNIT_VOLT, 2: UNIT_AMP, 3: UNIT_MILLIAMP}
        finally:
            dialog.close()

    def test_a_header_without_units_gets_the_units_of_a_point(
        self, qapp,
    ) -> None:
        dialog = _dialog(self.BARE)
        try:
            assert dialog.column_units == {
                0: UNIT_VOLT, 1: UNIT_VOLT, 2: UNIT_MILLIAMP}
        finally:
            dialog.close()

    def test_a_unit_nobody_knows_is_asked_about(self, qapp) -> None:
        dialog = _dialog(_csv(["Ua (V)", "Ug1 (V)", "Ia (xA)"], [UA_V, UG1_V, IA_MA]))
        try:
            assert not dialog.unit_note.isHidden()
            assert t("import.Unit_not_known", column=t("common.Ia"), text="xA",
                     unit=UNIT_MILLIAMP) in dialog.unit_note.text()
            dialog._mapping_combos[2].setCurrentIndex(0)        # ... unless the column is left out
            assert dialog.column_mapping == {0: "ua", 1: "ug1"} and dialog.unit_note.isHidden()
        finally:
            dialog.close()

    def test_a_quantity_given_to_two_columns_is_told(self, qapp) -> None:
        """The last of them was read, and nobody said so."""
        dialog = _dialog(self.BARE)
        try:
            assert dialog.unit_note.isHidden()
            combo = dialog._mapping_combos[1]
            combo.setCurrentIndex(combo.findData("ia"))
            assert not dialog.unit_note.isHidden()
            assert t("import.Columns_of_one_quantity", quantity=t("common.Ia"), columns=", ".join(
                t("import.Col_n", index=column) for column in (1, 2))) in dialog.unit_note.text()
            point = parse_csv(self.BARE, dialog.column_mapping, dialog.separator, units=dialog.column_units)
            assert point == []                  # (and the grid is read from nowhere)
            combo.setCurrentIndex(combo.findData("ug1"))
            assert dialog.unit_note.isHidden()
        finally:
            dialog.close()

    def test_of_two_columns_the_last_with_a_figure_is_read(self) -> None:
        text = "Ua,Ug1,Ia,Ia\n100,-5,10,\n150,-5,12,22\n200,-5,,14\n"
        points = parse_csv(text, {0: "ua", 1: "ug1", 2: "ia", 3: "ia"})
        assert [point["ia"] for point in points] == [10.0, 22.0, 14.0]

    def test_every_column_has_a_unit_list_with_the_units_of_its_quantity(
        self, qapp,
    ) -> None:
        dialog = _dialog(self.IN_AMPS)
        try:
            assert len(dialog._unit_combos) == len(dialog._mapping_combos)
            for column, key in dialog.column_mapping.items():
                combo = dialog._unit_combos[column]
                offered = tuple(combo.itemData(i)
                                for i in range(combo.count()))
                assert offered == units_for(key)
                assert combo.isEnabled()
                assert combo.toolTip() == t("tip.Csv_unit")
                assert dialog._mapping_combos[column].toolTip() == t(
                    "tip.Csv_column")
        finally:
            dialog.close()

    def test_a_column_left_out_has_no_unit(self, qapp) -> None:
        dialog = _dialog(self.IN_AMPS)
        try:
            skipped = dialog._unit_combos[4]
            assert skipped.count() == 0 and not skipped.isEnabled()
            assert 4 not in dialog.column_units
        finally:
            dialog.close()

    def test_the_user_sets_the_unit_the_header_did_not_name(
        self, qapp,
    ) -> None:
        dialog = _dialog(self.BARE)
        try:
            combo = dialog._unit_combos[2]
            combo.setCurrentIndex(combo.findData(UNIT_AMP))
            assert dialog.column_units[2] == UNIT_AMP
            point = parse_csv(self.BARE, dialog.column_mapping,
                              dialog.separator, units=dialog.column_units)[0]
            assert point["ia"] == pytest.approx(IA_MA)
        finally:
            dialog.close()

    def test_mapping_a_column_anew_offers_the_units_of_the_new_quantity(
        self, qapp,
    ) -> None:
        dialog = _dialog(self.IN_AMPS)
        try:
            mapping, units = dialog._mapping_combos[2], dialog._unit_combos[2]
            # amps are a unit of the heater current too: the header stays
            mapping.setCurrentIndex(mapping.findData("ih"))
            assert dialog.column_units[2] == UNIT_AMP
            assert units.count() == len(units_for("ih"))
            # ... but not of a voltage: the unit of a point is taken
            mapping.setCurrentIndex(mapping.findData("ug2"))
            assert dialog.column_units[2] == UNIT_VOLT
            mapping.setCurrentIndex(mapping.findData(dialog._SKIP_TOKEN))
            assert 2 not in dialog.column_units and units.count() == 0
        finally:
            dialog.close()

    def test_another_separator_reads_the_units_again(self, qapp) -> None:
        text = self.IN_AMPS.replace(",", ";")
        dialog = _dialog(text)
        try:
            dialog.rb_semi.setChecked(True)
            QApplication.processEvents()
            assert dialog.column_units[2] == UNIT_AMP
            assert len(dialog._unit_combos) == 5
            # the lists of the reading before are gone from the dialog
            assert dialog.units_layout.count() == 5
            assert dialog.mapping_layout.count() == 5
        finally:
            dialog.close()


class TestTheImportTakesTheUnitsOfTheDialog:

    def test_the_parser_is_given_them(self, qapp, tmp_path, monkeypatch) -> None:
        path = tmp_path / "amps.csv"
        path.write_text(TestTheDialogShowsAndSetsTheUnit.IN_AMPS,
                        encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *a, **k: (str(path), ""))
        monkeypatch.setattr(
            CsvImportDialog, "exec",
            lambda dialog: CsvImportDialog.DialogCode.Accepted)
        seen: Dict[str, object] = {}

        def parse(text, mapping, separator, **kwargs) -> List[Dict]:
            seen.update(kwargs, mapping=mapping)
            return csv_import.parse_csv(text, mapping, separator, **kwargs)

        monkeypatch.setattr(import_controller, "parse_csv", parse)
        monkeypatch.setattr(
            import_controller.ImportMetaDialog, "exec",
            lambda dialog: import_controller.ImportMetaDialog
            .DialogCode.Rejected)
        controller = import_controller.ImportController(
            None, None, None, lambda: [])
        controller.import_csv()
        assert seen["units"] == {
            0: UNIT_VOLT, 1: UNIT_VOLT, 2: UNIT_AMP, 3: UNIT_MILLIAMP}
        assert seen["mapping"] == {0: "ua", 1: "ug1", 2: "ia", 3: "ih"}


class TestAFieldInQuotes:
    """The multi-measurement export puts a name that holds the separator in
    quotes: the preview of the dialog shows it in its own column, and the
    columns after it where they are."""

    NAMED = 'Series;Ua;Ug1;Ia\n"EL84; run 2";250.0;-7.30;48.000\n'

    def test_the_preview_keeps_the_columns(self, qapp) -> None:
        dialog = _dialog(self.NAMED)
        row = [dialog.preview_table.item(1, column).text() for column in range(4)]
        assert row == ["EL84; run 2", "250.0", "-7.30", "48.000"]
        assert dialog.column_mapping == {1: "ua", 2: "ug1", 3: "ia"}
