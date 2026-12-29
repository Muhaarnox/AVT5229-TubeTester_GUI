"""Finding a tube by any of its names, in any spelling.

Each test is built so one plausible wrong implementation fails it: a
search without compatibility folding misses a full-width query, without
case folding misses a lower-case one, without the transliteration table
misses the Latin spelling of a name written in another script, without
the look-alike table misses the same name typed with look-alike Latin
letters, a type-only search misses every other name, and a reversed rank
puts a hit on another name before a hit on the tube's own type.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pytest

from lm19.tube_catalog import SearchTables
from lm19.tube_search import fold, is_type_hit, search, search_keys

# letters of another script, built from code points (sources stay ASCII)
EN, ES, PE = chr(0x43D), chr(0x441), chr(0x43F)
EN_UP, ES_UP, PE_UP = chr(0x41D), chr(0x421), chr(0x41F)
TABLES = SearchTables(transliteration={EN: "n", ES: "s", PE: "p"},
                      lookalike={EN: "h", ES: "c"})
NO_TABLES = SearchTables({}, {})

SOVIET_6N8S = "6" + EN_UP + "8" + ES_UP           # written in its own script
SOVIET_6P14P = "6" + PE_UP + "14" + PE_UP
HAN_NAME = chr(0x66D9) + chr(0x5149)               # a name in a third script


def _wide(text: str) -> str:
    return "".join(chr(0xFF00 + ord(c) - 0x20) if c != " " else c for c in text)


@dataclass(frozen=True)
class Row:
    key: str
    names: Tuple[str, ...] = ()


class TestFold:
    def test_width_case_and_separators_fold_away(self):
        assert fold(_wide("EL84")) == "el84"
        assert fold("el-84") == fold("EL 84") == fold("E.L.8.4") == "el84"

    def test_letters_of_any_script_are_kept(self):
        assert fold(SOVIET_6N8S) == "6" + EN + "8" + ES
        assert fold(HAN_NAME) == HAN_NAME

    def test_nothing_left_is_empty(self):
        assert fold(" - . ") == ""


class TestKeys:
    def test_a_name_gets_its_transliterated_and_look_alike_keys(self):
        keys = search_keys(SOVIET_6N8S, TABLES)
        assert keys == {"6" + EN + "8" + ES, "6n8s", "6h8c"}

    def test_a_latin_name_has_one_key(self):
        assert search_keys("6N8S", TABLES) == {"6n8s"}

    def test_without_tables_only_the_folded_text_remains(self):
        assert search_keys(SOVIET_6N8S, NO_TABLES) == {"6" + EN + "8" + ES}

    def test_an_empty_text_has_no_key(self):
        assert search_keys("--", TABLES) == frozenset()


class TestFindByAnyName:
    ROWS = (Row("6SN7", ("6SN7GT", SOVIET_6N8S, "6N8P")),
            Row("EL84", ("6BQ5", SOVIET_6P14P)),
            Row("6P14X"),
            Row("XEL84"),
            Row("ECC99", (HAN_NAME,)))

    def _keys(self, query: str):
        return [self.ROWS[h.index].key for h in search(self.ROWS, query, TABLES)]

    def test_the_latin_spelling_finds_the_name_in_its_own_script(self):
        assert self._keys("6n8s") == ["6SN7"]

    def test_look_alike_latin_letters_find_it_too(self):
        assert self._keys("6H8C") == ["6SN7"]

    def test_the_name_in_its_own_script_finds_the_latin_spelling(self):
        hits = search(self.ROWS, "6" + EN + "8P", TABLES)
        assert [self.ROWS[h.index].key for h in hits] == ["6SN7"]
        assert hits[0].found_by == "6N8P"

    def test_a_full_width_lower_case_query_is_the_same_query(self):
        assert self._keys(_wide("el84")) == ["EL84", "XEL84"]

    def test_a_name_in_a_third_script_is_found_as_written(self):
        hits = search(self.ROWS, HAN_NAME, TABLES)
        assert [self.ROWS[h.index].key for h in hits] == ["ECC99"]
        assert hits[0].found_by == HAN_NAME

    def test_another_name_is_reported_as_what_was_matched(self):
        hits = search(self.ROWS, "6bq5", TABLES)
        assert len(hits) == 1 and hits[0].found_by == "6BQ5"
        assert not is_type_hit(hits[0])


class TestRanking:
    ROWS = (Row("EL84", (SOVIET_6P14P,)),
            Row("6P14X"),
            Row("XEL84"),
            Row("EL8"))

    def _keys(self, query: str):
        return [self.ROWS[h.index].key for h in search(self.ROWS, query, TABLES)]

    def test_a_type_hit_comes_before_a_hit_on_another_name(self):
        # EL84 is listed first, yet 6P14X matches on its own type
        assert self._keys("6p14") == ["6P14X", "EL84"]

    def test_any_type_hit_comes_before_an_exact_hit_on_another_name(self):
        # the query is EL84's other name exactly, and only the start of a type
        rows = (Row("EL84", (SOVIET_6P14P,)), Row("6P14P-EV"))
        hits = search(rows, "6p14p", TABLES)
        assert [rows[h.index].key for h in hits] == ["6P14P-EV", "EL84"]

    def test_exact_before_prefix_before_anywhere(self):
        assert self._keys("el8") == ["EL8", "EL84", "XEL84"]

    def test_an_empty_query_keeps_every_row_in_its_order(self):
        assert self._keys("  ") == ["EL84", "6P14X", "XEL84", "EL8"]
        assert all(is_type_hit(h) for h in search(self.ROWS, "", TABLES))

    def test_a_query_that_matches_nothing_finds_nothing(self):
        assert search(self.ROWS, "KT88", TABLES) == []


@pytest.mark.parametrize("query", ["6n8s", "6H8C", _wide("6N8S")])
def test_every_spelling_of_one_name_finds_the_same_row(query):
    rows = (Row("A", (SOVIET_6N8S,)), Row("B", ("6N9S",)))
    assert [rows[h.index].key for h in search(rows, query, TABLES)] == ["A"]
