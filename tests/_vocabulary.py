"""The vocabularies of the program, found without a list, and the places
where code spells one of their words by hand.

A vocabulary is a registry: a public upper-case name of a module of ``lm19``
or ``app`` bound to a non-empty frozenset, set, tuple or list of strings. The
registries are found by reading the modules, so one added later is guarded
from its first line.

A word of a vocabulary is spelled once, where its constant is defined; one
module writes it and another compares with it, and a slip of either then
leads into another branch without a sound. ``spelled_out`` finds every other
place a word is written. Spared are its definition (the value of an
upper-case name, or a member of the collection that is the value), a
docstring and the names of ``__all__``; and, unless keys count as uses, what
is a key (a subscript, the key a lookup is given, a placeholder of a text)
or a text (a piece of an f-string, what is given to ``t()`` or to the log,
the ``match=`` of ``pytest.raises``). A map keyed by hand, a comparison, the
word left of ``in``, a case of ``match``: all are uses.
"""

from __future__ import annotations

import ast
import importlib
from functools import lru_cache
from types import MappingProxyType
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

from tests import _source_cache

PROGRAM_FOLDERS = ("lm19", "app")
COLLECTIONS = (ast.Tuple, ast.List, ast.Set)
# what these look up is a key: {name of the call: place of the key}; the
# names of the parameters of a test are names as well
LOOKED_UP_BY = {"get": 0, "pop": 0, "setdefault": 0,
                "getattr": 1, "setattr": 1, "hasattr": 1, "delattr": 1,
                "parametrize": 0}
# what these are given is a text, or the key of one
I18N = frozenset({"t", "tr", "_t", "t_global"})
TEXTS = I18N | frozenset({"debug", "info", "warning", "error", "exception",
                          "critical"})
TEXT_KEYWORDS = frozenset({"match"})


def _registry_names(tree: ast.Module) -> List[str]:
    names = []
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        names += [target.id for target in targets
                  if isinstance(target, ast.Name) and target.id.isupper()
                  and not target.id.startswith("_")]
    return names


@lru_cache(maxsize=None)
def registries(folders: Tuple[str, ...] = PROGRAM_FOLDERS,
               ) -> Mapping[str, FrozenSet[str]]:
    """Every registry the modules of *folders* define:
    {"module.NAME": its words}."""
    found: Dict[str, FrozenSet[str]] = {}
    for rel in _source_cache.files(*folders):
        names = _registry_names(_source_cache.tree(rel))
        if not names:
            continue
        module_name = _source_cache.module_name(rel)
        module = importlib.import_module(module_name)
        for name in names:
            value = getattr(module, name)
            if (isinstance(value, (frozenset, set, tuple, list)) and value
                    and all(isinstance(word, str) for word in value)):
                found[f"{module_name}.{name}"] = frozenset(value)
    return MappingProxyType(found)


def _upper_case(names: List[str]) -> bool:
    return any(name.isupper() for name in names)


def _definitions(tree: ast.AST) -> set:
    """The strings of a tree that define a word or name an object: the value
    of an upper-case name, a member of the collection that is the value or is
    given to the call that is, every name of ``__all__``."""
    spared = set()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        value = node.value
        if "__all__" in names:
            spared |= {id(part) for part in ast.walk(value)}
        elif _upper_case(names):
            spared.add(id(value))
            members = list(value.elts) if isinstance(value, COLLECTIONS) else []
            if isinstance(value, ast.Call):
                for arg in value.args:
                    spared.add(id(arg))
                    if isinstance(arg, COLLECTIONS):
                        members += arg.elts
            spared |= {id(member) for member in members}
    return spared


def called(node: Optional[ast.AST]) -> str:
    """The name of what a call calls: a function or a method; else ""."""
    if not isinstance(node, ast.Call):
        return ""
    return getattr(node.func, "attr", getattr(node.func, "id", ""))


def _is_a_key_or_a_text(node: ast.Constant, holder: Optional[ast.AST],
                        parents: Mapping[ast.AST, ast.AST]) -> bool:
    if isinstance(holder, (ast.JoinedStr, ast.FormattedValue)):
        return True
    if isinstance(holder, ast.Subscript):
        return node is holder.slice
    if isinstance(holder, ast.keyword):
        return (holder.arg in TEXT_KEYWORDS
                or called(parents.get(holder)) in I18N)
    name = called(holder)
    if name in LOOKED_UP_BY:
        key = LOOKED_UP_BY[name]
        return any(node is arg for arg in holder.args[key:key + 1])
    return name in TEXTS


def spelled_out(tree: ast.AST, words: FrozenSet[str], *, keys_are_uses: bool = False,
                definitions_are_uses: bool = False) -> List[Tuple[int, str]]:
    """(line, word) of every word of *words* the tree writes by hand. Of words
    whose home is another module, a constant is one more place."""
    parents = {child: node for node in ast.walk(tree)
               for child in ast.iter_child_nodes(node)}
    spared = set() if definitions_are_uses else _definitions(tree)
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and node.value in words and id(node) not in spared):
            continue
        holder = parents.get(node)
        if isinstance(holder, ast.Expr):
            continue
        if not keys_are_uses and _is_a_key_or_a_text(node, holder, parents):
            continue
        found.append((node.lineno, node.value))
    return sorted(found)
