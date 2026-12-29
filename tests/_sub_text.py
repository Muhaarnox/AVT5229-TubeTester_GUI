"""An exported ``.sub`` read by the rules LTspice reads it with - the circuit
and the currents it draws: a check of the file that needs no LTspice, and none
of the functions of the program that wrote it."""
from __future__ import annotations

import math
import re
from typing import Callable, Dict, List, Tuple

_SOURCE = re.compile(r"([EG]\w*)\s+(\w+)\s+(\w+)\s+VALUE\s*=\s*\{(.*)\}\s*(?:;.*)?$")
_PARAM = re.compile(r"(\w+)=([-+]?[\d.]+(?:[eE][-+]?\d+)?)(?=\s|$)")
_MA_PER_A = 1000.0


def _log(value: float) -> float:
    """Below zero LTspice gives the minus infinity of a zero, and the
    exponent over it nothing."""
    return math.log(value) if value > 0.0 else -math.inf


_FUNCTIONS: Dict[str, Callable] = {
    "LOG": _log, "EXP": math.exp, "SQRT": math.sqrt, "ATAN": math.atan, "TANH": math.tanh,
    "MIN": min, "MAX": max,
    "PWR": lambda base, power: abs(base) ** power,
    "PWRS": lambda base, power: math.copysign(abs(base) ** power, base),
}


def _read(text: str) -> Tuple[Dict[str, float], List[Tuple[str, str, str, str]]]:
    """The parameters of the subcircuit and its sources - name, two nodes,
    expression - in capitals: SPICE tells no case."""
    body = text[text.index(".SUBCKT"):text.index(".ENDS")].upper()
    head, *lines = re.sub(r"\n\+", " ", body).splitlines()
    return ({name: float(value) for name, value in _PARAM.findall(head)},
            [found.groups() for found in map(_SOURCE.match, lines) if found])


def currents_of(text: str, ua: float, ug1: float, ug2: float = 0.0) -> Tuple[float, float]:
    """What the sources take from the anode and from the screen, mA."""
    parameters, sources = _read(text)
    volts = {"0": 0.0, "K": 0.0, "A": ua, "G": ug1, "G2": ug2}

    def worth(expression: str) -> float:
        def between(nodes: "re.Match[str]") -> str:
            one, _comma, other = nodes[1].partition(",")
            return f"({volts[one]!r}-({volts[other or '0']!r}))"
        return eval(re.sub(r"V\((\w+(?:,\w+)?)\)", between, expression),
                    {"__builtins__": {}}, {**_FUNCTIONS, **parameters})

    drawn = {"A": 0.0, "G2": 0.0}
    for name, node, _other, expression in sorted(sources, key=lambda source: source[0][0]):
        if name.startswith("E"):
            volts[node] = worth(expression)     # (each looks at those written before it)
        else:
            drawn[node] += worth(expression) * _MA_PER_A
    return drawn["A"], drawn["G2"]


def circuit_of(text: str) -> List[str]:
    """The subcircuit without its comments, an element a line; of a source
    nothing but its nodes: what it draws is told by :func:`currents_of`."""
    body = re.sub(r"\n\+ ?", " ", text[text.index(".SUBCKT"):])
    lines = (line.split(";")[0].split("VALUE")[0].rstrip() for line in body.splitlines())
    return [line for line in lines if line and not line.startswith("*")]
