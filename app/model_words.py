"""A fitted model of a tube in words.

What is wrong with the fit a model came of goes with the model wherever it
goes (``lm19.tube_model_base.fit_warnings_of``): to the plots and the lists of
series, into the table of the models compared, with a SPICE file, to LTspice.
Each of those places says it by the words of this module, in the language the
program or the document speaks, and none of them has words of its own.
"""

from __future__ import annotations

from typing import Dict, Iterable, List

from i18n_setup import t
from lm19.label_formats import WARNING_MARK, warned
from lm19.tube_model_base import (
    MODEL_REGISTRY,
    ModelFitError,
    TubeModelProtocol,
    fit_warnings_of,
)

# ── module local constants ──
_MARK_OF_A_NAME = f" {WARNING_MARK}"


def fit_warning_text(warning: Dict) -> str:
    """One of ``ModelFitResult.warnings`` in words; a code without a text
    stays visible as its code."""
    code = str(warning.get("code", ""))
    key = f"model.warn_{code}"
    text = t(key, **{name: value for name, value in warning.items()
                     if name != "code"})
    return text if text != key else code


def fit_warning_lines(warnings: Iterable[Dict]) -> List[str]:
    """The warnings of a fit, a marked line each."""
    return [warned(fit_warning_text(warning)) for warning in warnings]


def fitted_model_label(label: str, model: object) -> str:
    """The name a fitted model goes by on the plots and in the lists of
    series, marked where something is wrong with its fit."""
    return label + _MARK_OF_A_NAME if fit_warnings_of(model) else label


def fitted_model_alert(name: str, model: TubeModelProtocol) -> str:
    """A model by its ``name`` with all that is wrong with its fit, a line
    each; empty for a clean one."""
    lines = fit_warning_lines(fit_warnings_of(model))
    if not lines:
        return ""
    # (a series whose place on the plots another one took has lost its name)
    known = name or MODEL_REGISTRY[model.model_type].label
    return "\n".join([known.removesuffix(_MARK_OF_A_NAME), *lines])


def fit_error_text(failure: Exception) -> str:
    """Why a fitter gave no model. Any other failure says what it says."""
    if isinstance(failure, ModelFitError):
        key = f"model.err_{failure.code}"
        text = t(key, **failure.figures)
        if text != key:
            return text
    return str(failure) or type(failure).__name__
