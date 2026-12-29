"""The controls of a match that both tabs have: how many tubes a group takes,
and how the groups are made. One widget each, so that Health and Compare take
what is set the same way."""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QWidget

from app.ui_theme import (
    HEALTH_MATCH_GROUP_SIZE_MAX,
    HEALTH_MATCH_GROUP_SIZE_MIN,
    apply_no_margin,
)
from i18n_setup import t
from lm19.tube_matching import (
    GROUP_RULE_BEST_FIRST,
    GROUP_RULE_LEAST_SPREAD,
    PAIR_ALGORITHM_GREEDY,
    PAIR_ALGORITHM_OPTIMAL,
)

log = logging.getLogger(__name__)

# ── module local constants ──
_A_PAIR = 2
# Code → words, in the order the lists offer them (completeness pin: the
# lists hold all of lm19.tube_matching.PAIR_ALGORITHMS and GROUP_RULES).
PAIR_ALGORITHM_ITEMS = (
    (PAIR_ALGORITHM_GREEDY, "health.match_Algo_greedy"),
    (PAIR_ALGORITHM_OPTIMAL, "health.match_Algo_optimal"),
)
GROUP_RULE_ITEMS = (
    (GROUP_RULE_LEAST_SPREAD, "common.match_Rule_least_spread"),
    (GROUP_RULE_BEST_FIRST, "common.match_Rule_best_first"),
)


class GroupSizeBox(QComboBox):
    """How many tubes make a group: a list of the sizes, and a field to type
    one into. What counts is what the field says — the list behind it stays
    on the item chosen before whatever is typed over it. A size out of range
    is brought into it, and the field then shows the one taken."""

    size_changed = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._size = HEALTH_MATCH_GROUP_SIZE_MIN
        self.setEditable(True)
        # a size typed is a choice, not one more item of the list
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setToolTip(t("tip.Health_match_group_size",
                          least=HEALTH_MATCH_GROUP_SIZE_MIN,
                          most=HEALTH_MATCH_GROUP_SIZE_MAX))
        for size in range(HEALTH_MATCH_GROUP_SIZE_MIN,
                          HEALTH_MATCH_GROUP_SIZE_MAX + 1):
            self.addItem(str(size), size)
        self.currentTextChanged.connect(self._follow_the_typing)
        self.lineEdit().editingFinished.connect(self.size_set)

    def size_set(self) -> int:
        """The size of a group, shown as it is taken."""
        self.set_size(self._typed())
        return self._size

    def set_size(self, size: int) -> None:
        taken = min(max(size, HEALTH_MATCH_GROUP_SIZE_MIN),
                    HEALTH_MATCH_GROUP_SIZE_MAX)
        with QSignalBlocker(self):
            self.setCurrentIndex(self.findData(taken))
            # the item may be the one the list stood on: its number comes
            # back over what was typed
            self.setEditText(str(taken))
        self._take(taken)

    def _typed(self) -> int:
        """The number in the field; of a text that is none, the size there
        was before it."""
        text = self.currentText().strip()
        return int(text) if text.isdecimal() else self._size

    def _follow_the_typing(self, _text: str) -> None:
        """A number half typed ("1" of a "12") is no size yet."""
        typed = self._typed()
        if HEALTH_MATCH_GROUP_SIZE_MIN <= typed <= HEALTH_MATCH_GROUP_SIZE_MAX:
            self._take(typed)

    def _take(self, size: int) -> None:
        if size != self._size:
            self._size = size
            self.size_changed.emit(size)


class GroupingBox(QWidget):
    """How the groups are made. What there is to choose from follows the size
    of a group — the pair algorithms for pairs, the rules of groups for three
    and more — and the list shown is the one that counts at the size set. The
    other keeps its choice meanwhile."""

    def __init__(self, size_box: GroupSizeBox,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.algorithm_combo = self._list_of(
            PAIR_ALGORITHM_ITEMS, "tip.Health_match_algorithm")
        self.rule_combo = self._list_of(
            GROUP_RULE_ITEMS, "tip.Match_group_rule")
        row = QHBoxLayout(self)
        apply_no_margin(row)
        row.addWidget(self.algorithm_combo)
        row.addWidget(self.rule_combo)
        size_box.size_changed.connect(self._offer_for)
        self._offer_for(size_box.size_set())

    @staticmethod
    def _list_of(items: Sequence[Tuple[str, str]], tip: str) -> QComboBox:
        combo = QComboBox()
        for code, label_key in items:
            combo.addItem(t(label_key), code)
        combo.setToolTip(t(tip))
        return combo

    def _offer_for(self, size: int) -> None:
        self.algorithm_combo.setVisible(size == _A_PAIR)
        self.rule_combo.setVisible(size != _A_PAIR)

    def rule(self) -> str:
        """How groups of three and more are made (one of ``GROUP_RULES``)."""
        return self.rule_combo.currentData()

    def set_rule(self, rule: str) -> None:
        """Choose the rule the configuration names; one the list does not
        offer is told in the log, and the choice stays."""
        index = self.rule_combo.findData(rule)
        if index >= 0:
            self.rule_combo.setCurrentIndex(index)
        else:
            log.warning("matching rule of groups %r is not one of the list, "
                        "%r stays", rule, self.rule())
