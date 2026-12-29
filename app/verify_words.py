"""What an LTspice check says of itself, in words: what it is busy with, that
it was stopped, which of its runs is missing and why, why there is none at all.

The words are made where they are shown, in the language the window or the
document speaks: the result of a check carries codes and figures.
"""

from __future__ import annotations

from typing import Dict

from app.model_words import fit_warning_text
from i18n_setup import t
from lm19.ltspice_verify import (
    LtspiceVerifyError,
    VERIFY_WARNING_CODES,
    reason_of_failure,
)


def verify_step_text(step: Dict) -> str:
    """What a check is busy with (``VERIFY_STEPS``)."""
    figures = {name: value for name, value in step.items() if name != "code"}
    return t(f"report.Verify_step_{step['code']}", **figures)


def _reason_text(reason: Dict) -> str:
    figures = {name: value for name, value in reason.items()
               if name not in ("code", "message")}
    return (t(f"report.Verify_err_{reason['code']}", **figures)
            if reason["code"] else str(reason["message"]))


def verify_warning_text(warning: Dict) -> str:
    """One of ``VerifyResult.warnings`` in words: of the check itself or of
    the fit of the model it simulated."""
    if warning["code"] not in VERIFY_WARNING_CODES:
        return fit_warning_text(warning)
    figures = {name: value for name, value in warning.items()
               if name not in ("code", "reason")}
    if "reason" in warning:
        figures["error"] = _reason_text(warning["reason"])
    return t(f"report.Verify_warn_{warning['code']}", **figures)


def verify_error_text(failure: LtspiceVerifyError) -> str:
    """Why a check gave nothing."""
    return _reason_text(reason_of_failure(failure))
