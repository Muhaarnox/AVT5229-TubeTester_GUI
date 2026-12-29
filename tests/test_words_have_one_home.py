"""Three guards that look for repeats by themselves, with no list of words.

``test_conventions_guards.py`` holds the vocabularies it was told of; a new
one is not among them on the day it appears. These find it:

* a sign written in two modules — the next warning mark, to be given one
  constant before it is spelled five ways; a sign that has a meaning stays
  in its homes, however it is spelled (a string, ``chr()``, a sum of them);
* a word one module writes and another compares with. The two have agreed on
  it, and from then on a slip of either leads into another branch without a
  sound: with a constant it would be an error. (The slip itself these do not
  see: a word misspelt is a word of one module.)
* a word that has a constant and is written out all the same: whoever looks
  for the users of the constant will not find this one.

What they find today is listed below, each with the reason it stands. The
lists can only get shorter: a new find is to be given a constant, and what is
not found any more is to be struck off.

Not looked at: the key something is looked up by (a wrong one finds nothing,
and keys have guards of their own), the pieces of a longer text, the lists
named in capitals — the registries themselves. Nor a word two modules have
given a constant each: the same letters mostly mean two things there
("triode" is a connection and a kind of tube).
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, FrozenSet, Iterator, List, Mapping, Optional, Set, Tuple

import pytest

from lm19.app_config import AppConfig
from tests import _source_cache
from lm19.health import EMISSION_MODE_SINGLE, EMISSION_MODES
from lm19.tube_matching import (
    GROUP_RULE_LEAST_SPREAD,
    GROUP_RULES,
    MATCH_USE_LATEST,
    MATCH_USES,
    MATCHING_PROTOCOL_STRICT,
    MATCHING_PROTOCOLS,
    PAIR_ALGORITHM_GREEDY,
    PAIR_ALGORITHM_OPTIMAL,
    PAIR_ALGORITHMS,
    SECTION_MODES,
    SECTIONS_BOTH,
)

pytestmark = pytest.mark.timeout(_source_cache.SCAN_TIMEOUT_S)

FOLDERS = ("app", "lm19")

# ── what may be found, and why ──────────────────────────────────────────

# Marks of punctuation between or after other words: alone in any module.
PUNCTUATION = frozenset({
    "\N{EM DASH}",                          # a pause between two parts
    "\N{EN DASH}",                          # from - to
    "\N{HORIZONTAL ELLIPSIS}",              # a text cut short
    "\N{PLUS-MINUS SIGN}",                  # give or take
})
# A sign the screen shows that means one thing, and the modules that spell
# it: anywhere in a text, alone in one (the spaces around it do not count),
# or as the whole text. The constants live in the first of them.
INSIDE, ALONE, WHOLE = "inside", "alone", "whole"
LABELS = "lm19/label_formats.py"
SIGN_HOMES: Dict[str, Tuple[str, FrozenSet[str]]] = {
    # a warning; its texts in the locales carry their own
    "\N{WARNING SIGN}": (INSIDE, frozenset({LABELS})),
    # no value, a dash without spaces (with them it is punctuation); the
    # sample of a solid line in the View window
    "\N{EM DASH}": (WHOLE, frozenset({LABELS, "app/plot_style_dialog.py"})),
    # between the parts of a line; a wider one of the labels of curves
    "\N{MIDDLE DOT}": (ALONE, frozenset({
        LABELS, "app/plotting/curve_labels.py"})),
    # a group of a match; the dot of the legend of a pinout
    "\N{BLACK CIRCLE}": (INSIDE, frozenset({
        "app/match_panel.py", "app/pinout_view.py"})),
    # the first group of a match; the point an optimizer chose; a
    # favourite tube of the reference
    "\N{BLACK STAR}": (INSIDE, frozenset({
        "app/match_panel.py", "app/optimizer_top_n_dialog.py",
        "app/tube_card_text.py"})),
    # the true minus of a number
    "\N{MINUS SIGN}": (ALONE, frozenset({LABELS})),
    # a step of a test that is done; a model the export can write
    "\N{CHECK MARK}": (ALONE, frozenset({
        "app/health_steps.py", "app/model_dialog.py"})),
}

# The quantities read off the tester: the keys of a point, and their letters
# as a text or a column of a file. They are the format of the data, known to
# everything here, not a vocabulary two modules made up between them. As names
# of the protocol they are held by
# ``test_conventions_guards.py::TestTheNamesOfTheTesterHaveOneHome``.
QUANTITIES = frozenset({
    "Ua", "Ug1", "Ug2", "Uh", "Ih", "Ia", "Ig2", "mA",
    "ua", "ug1", "ug2", "uh", "ih", "ia", "ig2",
    "Pa", "Pig2", "Gm", "Rp", "Ia/Ig2", "mu", "ra",
})

# A word that means something else where it stands: {word: {module: what}}.
COMPARED_AS_ANOTHER_WORD: Dict[str, Dict[str, str]] = {
    "T": {"lm19/tube_params.py": "the letter of a section in a tube's name"},
    "P": {"lm19/tube_params.py": "the letter of a section in a tube's name"},
    "thd": {"app/amp_results_text.py": "the key of a row of its own table"},
    "name": {"app/compare_report.py": "what to tell two tubes apart by"},
}
WRITTEN_AS_ANOTHER_WORD: Dict[str, Dict[str, str]] = {
    # a default of a configuration key: the configuration is read before
    # anything that needs numpy, and the registries live behind it; that each
    # is a word of its registry is checked below
    EMISSION_MODE_SINGLE: {
        "lm19/app_config.py": "health_emission_mode_default"},
    MATCH_USE_LATEST: {"lm19/app_config.py": "health_matching_use"},
    SECTIONS_BOTH: {"lm19/app_config.py": "health_matching_anode"},
    PAIR_ALGORITHM_GREEDY: {
        "lm19/app_config.py": "health_matching_algorithm"},
    MATCHING_PROTOCOL_STRICT: {
        "lm19/app_config.py": "health_matching_protocol"},
    PAIR_ALGORITHM_OPTIMAL: {
        "lm19/app_config.py": "compare_matching_algorithm"},
    GROUP_RULE_LEAST_SPREAD: {
        "lm19/app_config.py": "health_matching_group_rule compare_matching_group_rule"},
    # files, folders and the fields of a card
    "health": {"lm19/health.py": "what made the record",
               "lm19/health_measurements.py": "a file name of last resort",
               "app/health_history_table.py": "a file name of last resort"},
    "scan": {"app/report_options_dialog.py": "whose options are remembered"},
    "type": {"lm19/health_refs.py": "a folder",
             "lm19/config.py": "a field of the card of a tube"},
    "step": {"lm19/config.py": "a field of a range in the card of a tube"},
    "personal": {"lm19/health_refs.py": "a folder"},
    "measurements": {"lm19/data_paths.py": "a folder"},
    "measurement": {"lm19/measurements.py": "a file name of last resort"},
    "srk": {"lm19/amplifier/stage_params.py": "where gm and ra come from"},
    "unknown": {"lm19/io_utils.py": "a file name of last resort"},
    "tube": {"lm19/spice_export/__init__.py": "the name of a nameless model"},
    "manual": {"app/saved_by_hand.py": "what made the record"},
    "computed": {"lm19/tube_catalog.py": "a field of a mode of the catalogue"},
    "external": {"lm19/tube_catalog.py": "a field of a tube of the catalogue"},
    # words of one module about its own affairs
    "series": {"app/plot_manager.py": "the part of the manager a name is of"},
    "measured": {"app/plot_manager.py": "a name of that part"},
    "gap": {"app/report.py": "an empty line of the page"},
    "number": {"app/compare_report.py": "what to tell two tubes apart by"},
    "screen": {"lm19/ltspice_asc.py": "a place of the schematic"},
    "read": {"lm19/simulator/protocol_sim.py": "what a faulty port fails at"},
    "g2": {"lm19/ltspice_verify.py": "a net of its own netlist"},
    # no figure, no reason: in a log and in the English of a report
    "none": {"app/amplifier_controller.py": "nothing to name in a log line",
             "lm19/scan/runner.py": "nothing to name in a log line"},
}

DEFAULTS_AND_THEIR_REGISTRIES = {
    "health_emission_mode_default": EMISSION_MODES,
    "health_matching_use": MATCH_USES,
    "health_matching_anode": SECTION_MODES,
    "health_matching_algorithm": PAIR_ALGORITHMS,
    "health_matching_protocol": MATCHING_PROTOCOLS,
    "health_matching_group_rule": GROUP_RULES,
    "compare_matching_algorithm": PAIR_ALGORITHMS,
    "compare_matching_group_rule": GROUP_RULES,
}


# ── how a module uses its strings ───────────────────────────────────────

# What these look for is a key; what comes after it - the value to go on with
# when there is none - is written like any other. {name: place of the key}
LOOKED_UP_BY = {"get": 0, "pop": 0, "setdefault": 0, "getattr": 1,
                "setattr": 1}
# What these are given is a key or a text, not a word of a vocabulary.
KEYED = frozenset({
    "hasattr", "delattr",
    "attrgetter", "itemgetter", "t", "tr", "_t", "format_label",
    "debug", "info", "warning", "error", "exception", "getLogger",
    "join", "split", "partition", "rpartition", "replace", "strip", "lstrip",
    "rstrip", "startswith", "endswith", "count", "find", "index",
    "encode", "decode", "setObjectName",
})
COLLECTIONS = (ast.Tuple, ast.List, ast.Set)
# at least one letter: a digit may stand first, and a hyphen inside
WORD = re.compile(r"(?=.*[A-Za-z])[A-Za-z0-9][A-Za-z0-9_\-]*")

COMPARED, WRITTEN, OTHER = "compared", "written", "other"


@dataclass
class _Words:
    """Where the words of some modules are compared, written and given a
    constant: {word: modules}; a private constant is its module's own."""

    compared: Dict[str, Set[str]] = field(
        default_factory=lambda: defaultdict(set))
    written: Dict[str, Set[str]] = field(
        default_factory=lambda: defaultdict(set))
    listed: Dict[str, Set[str]] = field(
        default_factory=lambda: defaultdict(set))
    signs: Dict[str, Set[str]] = field(
        default_factory=lambda: defaultdict(set))
    has_a_constant: Set[str] = field(default_factory=set)
    has_a_private_one: Dict[str, Set[str]] = field(
        default_factory=lambda: defaultdict(set))

    def agreed_on(self) -> Dict[str, Set[str]]:
        """Compared in one module and written in another -> where it is
        compared."""
        found = {}
        for word, there in self.compared.items():
            if WORD.fullmatch(word):
                writers = (self.written.get(word, set())
                           | self.listed.get(word, set()))
                apart = {module for module in there if writers - {module}}
                if apart:
                    found[word] = apart
        return found

    def written_out(self) -> Dict[str, Set[str]]:
        """A word with a constant -> the modules that spell it."""
        found = {}
        for word in self.has_a_constant | set(self.has_a_private_one):
            if len(word) < 2 or " " in word or word.startswith("#"):
                continue                    # a letter, a text, a colour
            modules = (self.compared.get(word, set())
                       | self.written.get(word, set())
                       | self.listed.get(word, set()))
            if word not in self.has_a_constant:
                modules = modules & self.has_a_private_one[word]
            if modules:
                found[word] = modules
        return found

    def signs_of_two(self) -> Dict[str, Set[str]]:
        return {sign: modules for sign, modules in self.signs.items()
                if len(modules) > 1}


def _text_of(node: ast.AST) -> Optional[str]:
    """The text an expression spells out of literals alone: a string, ``chr()``
    of a number, and sums of those -- the ways the code writes a sign that is
    not ASCII. Anything else is no text."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "chr" and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, int)):
        return chr(node.args[0].value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text_of(node.left), _text_of(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _texts(tree: ast.AST) -> Iterator[Tuple[ast.AST, str]]:
    """Every text of a tree but its docstrings: a sum is one text, its parts
    are not looked at again."""
    stands_in = {child: node for node in ast.walk(tree)
                 for child in ast.iter_child_nodes(node)}
    parts = {id(part) for node in ast.walk(tree)
             if isinstance(node, ast.BinOp) and _text_of(node) is not None
             for part in ast.walk(node) if part is not node}
    for node in ast.walk(tree):
        text = _text_of(node)
        if (text is not None and id(node) not in parts
                and not isinstance(stands_in.get(node), ast.Expr)):
            yield node, text


def _is_a_sign(text: str) -> bool:
    sign = text.strip()
    return bool(sign) and not sign.isascii() and not any(c.isalnum() for c in sign)


def _spells(text: str, sign: str, how: str) -> bool:
    """Whether *text* spells *sign*: inside it, alone in it, or as the whole
    of it."""
    if how == INSIDE:
        return sign in text
    return (text.strip() if how == ALONE else text) == sign


def _lines_spelling(tree: ast.AST, sign: str, how: str) -> List[int]:
    return [node.lineno for node, text in _texts(tree) if _spells(text, sign, how)]


@lru_cache(maxsize=None)
def _texts_at(rel: str) -> Tuple[str, ...]:
    """The texts of a file of the program, found once for every sign."""
    return tuple(text for _node, text in _texts(_source_cache.tree(rel)))


def _named_in_capitals(node: ast.AST) -> bool:
    targets = (node.targets if isinstance(node, ast.Assign)
               else [node.target] if isinstance(node, ast.AnnAssign) else [])
    return any(isinstance(target, ast.Name)
               and (target.id.isupper() or target.id == "__all__")
               for target in targets)


def _use(node: ast.Constant, stands_in: Mapping[ast.AST, ast.AST]) -> str:
    """What a module does with a string: compares something with it, writes
    it, or neither of the two. A collection does what is done with it."""
    at: ast.AST = node
    holder = stands_in.get(node)
    while isinstance(holder, COLLECTIONS):
        at, holder = holder, stands_in.get(holder)
    if isinstance(holder, ast.Compare):
        looked_up = (at is holder.left
                     and isinstance(holder.ops[0], (ast.In, ast.NotIn)))
        return OTHER if looked_up else COMPARED
    if isinstance(holder, ast.MatchValue):
        return COMPARED
    if isinstance(holder, (ast.Expr, ast.JoinedStr, ast.FormattedValue,
                           ast.Subscript)):
        return OTHER
    if isinstance(holder, ast.Dict) and at in holder.keys:
        return OTHER
    if _named_in_capitals(holder):
        return OTHER
    if isinstance(holder, ast.Call):
        called = getattr(holder.func, "attr", getattr(holder.func, "id", ""))
        if called in LOOKED_UP_BY:
            key = LOOKED_UP_BY[called]
            return OTHER if at in holder.args[key:key + 1] else WRITTEN
        if called in KEYED:
            return OTHER
    return WRITTEN


def _words_of(sources: Mapping[str, str | ast.Module]) -> _Words:
    words = _Words()
    for module, source in sources.items():
        tree = ast.parse(source) if isinstance(source, str) else source
        stands_in = {child: node for node in ast.walk(tree)
                     for child in ast.iter_child_nodes(node)}
        for node in tree.body:
            value = getattr(node, "value", None)
            if (_named_in_capitals(node) and isinstance(value, ast.Constant)
                    and isinstance(value.value, str)):
                for name in (node.targets if isinstance(node, ast.Assign)
                             else [node.target]):
                    if name.id.startswith("_"):
                        words.has_a_private_one[value.value].add(module)
                    else:
                        words.has_a_constant.add(value.value)
        for _node, text in _texts(tree):
            if _is_a_sign(text):
                words.signs[text.strip()].add(module)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant)
                    and isinstance(node.value, str)):
                continue
            use = _use(node, stands_in)
            if use == COMPARED:
                words.compared[node.value].add(module)
            elif use == WRITTEN:
                alone = not isinstance(stands_in.get(node), COLLECTIONS)
                (words.written if alone else words.listed)[
                    node.value].add(module)
    return words


def _homes_of(sign: str, how: str) -> Set[str]:
    return {rel for rel in _source_cache.files(*FOLDERS)
            if any(_spells(text, sign, how) for text in _texts_at(rel))}


@pytest.fixture(scope="module")
def words() -> _Words:
    return _words_of({rel: _source_cache.tree(rel) for rel in _source_cache.files(*FOLDERS)})


def _pairs(found: Mapping[str, Set[str] | Mapping[str, str]],
           ) -> Set[Tuple[str, str]]:
    return {(word, module) for word, modules in found.items()
            for module in modules}


# ── the guards ──────────────────────────────────────────────────────────

class TestTheProgram:

    def test_a_sign_is_written_in_one_module(self, words: _Words) -> None:
        found = words.signs_of_two()
        unknown = {sign: sorted(modules) for sign, modules in found.items()
                   if sign not in SIGN_HOMES and sign not in PUNCTUATION}
        assert not unknown, "give the sign a constant (lm19/label_formats.py)"
        spare = PUNCTUATION - set(found)
        assert not spare, f"strike {sorted(spare)} off the list"

    @pytest.mark.parametrize("sign", sorted(SIGN_HOMES))
    def test_a_sign_has_its_homes(self, sign: str) -> None:
        how, homes = SIGN_HOMES[sign]
        assert _homes_of(sign, how) == homes, sign

    def test_a_word_two_modules_agree_on_is_a_constant(
            self, words: _Words) -> None:
        found = _pairs({word: modules for word, modules
                        in words.agreed_on().items()
                        if word not in QUANTITIES})
        listed = _pairs(COMPARED_AS_ANOTHER_WORD)
        assert not found - listed, (
            "one module writes the word, this one compares with it: give it "
            "a constant, or say here what else it means")
        assert not listed - found, "strike it off the list"

    def test_a_word_with_a_constant_is_not_written_out(
            self, words: _Words) -> None:
        found = _pairs({word: modules for word, modules
                        in words.written_out().items()
                        if word not in QUANTITIES})
        listed = _pairs(WRITTEN_AS_ANOTHER_WORD)
        assert not found - listed, (
            "the word has a constant: use it, or say here what else it means")
        assert not listed - found, "strike it off the list"

    def test_a_quantity_is_one_of_those_found(self, words: _Words) -> None:
        """The list of what is let through holds nothing to spare: a name
        nobody writes would let a new word of that spelling by."""
        found = set(words.agreed_on()) | set(words.written_out())
        assert QUANTITIES <= found, QUANTITIES - found

    def test_the_defaults_of_the_configuration_are_words_of_their_registry(
            self) -> None:
        defaults = {name: getattr(AppConfig(), name)
                    for name in DEFAULTS_AND_THEIR_REGISTRIES}
        assert defaults == {
            name: word for word, where in WRITTEN_AS_ANOTHER_WORD.items()
            for names in where.values() for name in names.split()
            if name in DEFAULTS_AND_THEIR_REGISTRIES}
        for name, registry in DEFAULTS_AND_THEIR_REGISTRIES.items():
            assert defaults[name] in registry, name


# ── the guards see what they are for ────────────────────────────────────

HOME = 'MODE_DEEP = "deep"\n'


class TestWhatIsSeen:

    @pytest.mark.parametrize("compared", (
        'x == "deep"', '"deep" != x', 'x in ("deep", "quick")',
        'x not in {"quick", "deep"}', 'a == b == "deep"'))
    @pytest.mark.parametrize("written", (
        'f("deep")', 'f(mode="deep")', 'x = "deep"', 'y = {"mode": "deep"}',
        'z = "deep" if a else b', 'z = a or "deep"',
        'def f():\n    return "deep"', 'def f(mode="deep"): pass',
        'class C:\n    mode: str = "deep"',
        'for mode, label in (("deep", 1), (None, 2)): pass',
        'modes = ["deep", None]',
        # the value to go on with where there is none
        'z = c.get("mode", "deep")', 'z = getattr(c, "mode", "deep")',
        'z = c.pop("mode", "deep")', 'c.setdefault("mode", "deep")',
        'setattr(c, "mode", "deep")', 'z = c.get("mode", default="deep")'))
    def test_a_word_of_two_modules(self, compared: str, written: str) -> None:
        one, other = f"if {compared}: pass\n", f"{written}\n"
        assert _words_of({"a.py": one, "b.py": other}).agreed_on() == {
            "deep": {"a.py"}}
        # what a module says to itself is its own affair
        assert _words_of({"a.py": one + other}).agreed_on() == {}
        assert _words_of({"a.py": one, "b.py": one}).agreed_on() == {}

    @pytest.mark.parametrize("word", ("5volt", "zh-CN", "two_words", "AB"))
    def test_what_a_word_is(self, word: str) -> None:
        one, other = f'if x == "{word}": pass\n', f'f("{word}")\n'
        assert _words_of({"a.py": one, "b.py": other}).agreed_on() == {
            word: {"a.py"}}

    @pytest.mark.parametrize("no_word", ("12", "a b", "a.b", "", "%s"))
    def test_what_is_none(self, no_word: str) -> None:
        one, other = f'if x == "{no_word}": pass\n', f'f("{no_word}")\n'
        assert _words_of({"a.py": one, "b.py": other}).agreed_on() == {}

    def test_a_case_of_a_match_is_a_comparison(self) -> None:
        one = 'match x:\n    case "deep": pass\n'
        assert _words_of({"a.py": one, "b.py": 'f("deep")\n'}).agreed_on() == {
            "deep": {"a.py"}}

    @pytest.mark.parametrize("spelled", (
        'f("deep")', 'x == "deep"', 'for m in ("deep", "quick"): pass',
        'y = {"mode": "deep"}', 'z = a or "deep"', 'return_ = ["deep"]',
        'def f(mode="deep"): pass', 'name = "deep".join(parts)',
        'z = c.get("mode", "deep")', 'z = getattr(c, "mode", "deep")'))
    def test_a_word_that_has_a_constant(self, spelled: str) -> None:
        assert _words_of({"home.py": HOME, "b.py": f"{spelled}\n"}
                         ).written_out() == {"deep": {"b.py"}}
        assert _words_of({"home.py": HOME + f"{spelled}\n"}
                         ).written_out() == {"deep": {"home.py"}}

    def test_a_private_constant_is_for_its_module_alone(self) -> None:
        private = '_MODE_DEEP = "deep"\n'
        assert _words_of({"home.py": private, "b.py": 'f("deep")\n'}
                         ).written_out() == {}
        assert _words_of({"home.py": private + 'f("deep")\n'}
                         ).written_out() == {"deep": {"home.py"}}

    @pytest.mark.parametrize("not_a_word", (
        'd["deep"]', 'd.get("deep")', 'getattr(x, "deep")', 'y = {"deep": 1}',
        'd.get("deep", 1)', 'd.pop("deep", None)', 'getattr(x, "deep", None)',
        'd.setdefault("deep", [])', 'setattr(x, "deep", 1)',
        '"deep" in d', '"deep" not in d', 't("deep")', 'f"{x}deep"',
        '"""deep"""', '__all__ = ["deep"]', 'MODES = ("deep", "quick")',
        'MODE_OTHER = "deep"', 'x.split("deep")'))
    def test_a_key_a_text_and_a_registry_are_not_looked_at(
            self, not_a_word: str) -> None:
        sources = {"home.py": HOME, "b.py": f"{not_a_word}\n"}
        assert _words_of(sources).written_out() == {}
        sources["a.py"] = 'if x == "deep": pass\n'
        assert _words_of(sources).agreed_on() == {}

    @pytest.mark.parametrize("spelled", (
        'f("\N{WARNING SIGN}")', 'x = "\N{WARNING SIGN} "',
        'x = f"{a} \N{WARNING SIGN}"', 'MARK = "\N{WARNING SIGN}"'))
    def test_a_sign_of_two_modules(self, spelled: str) -> None:
        sources = {"a.py": f"{spelled}\n",
                   "b.py": 'y = "\N{WARNING SIGN}"\n'}
        assert _words_of(sources).signs_of_two() == {
            "\N{WARNING SIGN}": {"a.py", "b.py"}}

    @pytest.mark.parametrize("no_sign", (
        'x = "\N{WARNING SIGN} a"', '"""\N{WARNING SIGN}"""', 'x = "->"'))
    def test_a_text_with_a_sign_in_it_is_a_text(self, no_sign: str) -> None:
        sources = {"a.py": f"{no_sign}\n",
                   "b.py": 'y = "\N{WARNING SIGN}"\nz = "->"\n'}
        assert _words_of(sources).signs_of_two() == {}

    @pytest.mark.parametrize("spelled", (
        'SEP = "\N{MIDDLE DOT}"', "SEP = chr(0xB7)", 'SEP = " " + chr(0xB7) + " "'))
    def test_every_spelling_of_a_sign_is_seen(self, spelled: str) -> None:
        assert _lines_spelling(ast.parse(spelled), "\N{MIDDLE DOT}", ALONE) == [1]
        sources = {"a.py": f"{spelled}\n", "b.py": 'y = "\N{MIDDLE DOT}"\n'}
        assert _words_of(sources).signs_of_two() == {
            "\N{MIDDLE DOT}": {"a.py", "b.py"}}

    def test_a_sum_is_one_place(self) -> None:
        """Neither the parts of a sum nor its sub-sums count again; next to
        a name, the part spelled of literals is the place."""
        source = 'a = " " + chr(0xB7) + " "\nb = " " + chr(0xB7) + name'
        assert _lines_spelling(ast.parse(source), "\N{MIDDLE DOT}", ALONE) == [1, 2]

    @pytest.mark.parametrize("how, lines", [
        (WHOLE, [1]), (ALONE, [1, 2]), (INSIDE, [1, 2, 3])])
    def test_whole_alone_or_inside_a_text(self, how: str, lines: List[int]) -> None:
        source = ('a = "\N{BLACK STAR}"\nb = " \N{BLACK STAR} "\n'
                  'c = "\N{BLACK STAR} best"')
        assert _lines_spelling(ast.parse(source), "\N{BLACK STAR}", how) == lines
