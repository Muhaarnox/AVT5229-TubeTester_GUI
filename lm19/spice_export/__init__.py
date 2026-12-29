"""SPICE model export — package facade.

Fits Koren / Dempwolf / Reefman tube models to measured data and exports
SPICE subcircuit (.sub) files compatible with LTspice / PSpice.

Submodules, each the text of the files of one model (``text_of``):
  - ``koren``    — ``lm19.koren``
  - ``dempwolf`` — ``lm19.dempwolf``
  - ``reefman``  — ``lm19.reefman``
  - ``_common``  — what the three share, and ``SpiceFitResult``

Subcircuit text is built with Python f-strings inside each submodule
rather than from external template files: the generators have heavy
conditional branching (model sub-variants, optional caps, BT/Vmu/DE
flags) which would force one template per branch combination.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

from lm19.amplifier import distortion
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.io_utils import subcircuit_name
from lm19.koren import (
    _fit_koren_scipy as _fit_koren_scipy,
    _fit_pentode_scipy as _fit_pentode_scipy,
    _koren_ia as _koren_ia,
    _koren_ia_pentode as _koren_ia_pentode,
    _koren_ig2_pentode as _koren_ig2_pentode,
)
from lm19.measurements import connection_shown_by
from lm19.plotting.grids import has_screen
from lm19.spice_export import dempwolf as _dempwolf
from lm19.spice_export import koren as _koren
from lm19.spice_export import reefman as _reefman
from lm19.spice_export._common import SubcircuitFile, SpiceFitResult
from lm19.tube_model_base import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    fit_warnings_of,
)
from lm19.tube_params import (
    TubeCaps,
    TubeRefParams,
    lookup_tube,
    origin_of_reference_model,
    reference_borrowed_from,
)

if TYPE_CHECKING:
    from lm19.tube_model_base import ModelFitResult, TubeModelProtocol

log = logging.getLogger(__name__)

# The text of a file, by the kind of the model it is written of.
_TEXT_OF: Dict[str, Callable[["TubeModelProtocol", SubcircuitFile], str]] = {
    MODEL_TYPE_KOREN: _koren.text_of,
    MODEL_TYPE_DEMPWOLF: _dempwolf.text_of,
    MODEL_TYPE_REEFMAN: _reefman.text_of,
}
# What a file of a model says made its fit.
_FITTED_BY = "scipy"
_NOT_FITTED_AGAIN = "loaded model (no refit)"


def _reference_data(tube: str) -> Tuple[Optional[TubeRefParams], bool]:
    """What the reference knows of *tube* — the capacitances and the grid
    resistor a file is completed with, which no measurement gives — and
    whether that is another tube's, standing in for one without a set of
    its own. The header of the file says whose data they are."""
    ref = lookup_tube(tube)
    other = reference_borrowed_from(tube)
    if ref is None:
        log.warning("SPICE export of '%s': the reference does not know the "
                    "tube — the file has no interelectrode capacitances", tube)
        return None, False
    if other is None:
        return ref, False
    log.warning("SPICE export of '%s': it has no reference set of its own — "
                "the capacitances and the grid resistor are those of %s",
                tube, other)
    whose = f"{other}, standing in for {tube} which has no set of its own. "

    def named(caps: Optional[TubeCaps]) -> Optional[TubeCaps]:
        return replace(caps, source=whose + caps.source) if caps is not None else None

    return replace(ref, caps=named(ref.caps), caps_tied=named(ref.caps_tied)), True


def _write(path: str, model: "TubeModelProtocol", file: SubcircuitFile) -> None:
    text = _TEXT_OF[model.model_type](model, file)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _told(result: SpiceFitResult, file: SubcircuitFile,
          borrowed: bool) -> SpiceFitResult:
    """The result with whose capacitances the file carries, and what it
    lacks; ``borrowed`` — they are another tube's."""
    if file.caps is None:
        return result
    carried = (file.caps_of_a_triode if result.model_type == TOPOLOGY_TRIODE
               else file.caps)
    if carried is None:
        result.caps_pentode_only = True
        log.warning("SPICE export: the reference has the capacitances of %s "
                    "as a pentode, not triode connected — the file has none",
                    file.ref.name)
        return result
    result.caps_of, result.caps_borrowed = file.ref.name, borrowed
    result.caps_without_output = not carried.ccp
    return result


def has_a_screen_pin(model_type: str, topology: Optional[str]) -> bool:
    """Whether the file of a model of this kind and topology has a pin for the
    screen, behind those of the anode, the grid and the cathode; of a fit - to
    curves measured in that mode. (A Reefman model is one of a pentode whatever
    it is said to be.)"""
    return model_type == MODEL_TYPE_REEFMAN or topology == TOPOLOGY_PENTODE


def export_spice_from_model(
    path: str,
    model: "TubeModelProtocol",
    tube_type: Optional[str] = None,
    mfg_date: str = "",
    fit_info: Optional[Dict] = None,
    reference: Optional[str] = None,
    load_per_anode: float = 1.0,
) -> SpiceFitResult:
    """Write a ``.sub`` from an ALREADY-FITTED model object — no refit.

    The subcircuit text comes from the very same generators the fit path
    uses, so a model carrying a fit's own parameters exports
    byte-identically to that fit (equivalence pins in
    ``tests/test_spice_from_model.py``). Used by the SPICE-export dialog
    ("Export loaded model") and by the LTspice verification when the
    analysis ran on a model source.

    Args:
        path: output file path (.sub).
        model: TubeModelProtocol carrying its parameter struct
            (``TubeModel.koren`` / ``DempwolfModel.dempwolf`` /
            ``ReefmanModel.reefman``) plus ``model_type``/``topology``.
        tube_type: subcircuit/header name; default ``model.name``.
        mfg_date: manufacturing date for the header ("" = omitted).
        fit_info: optional ``{"rms_error", "max_error", "n_points",
            "ig2_rms", "backend"}`` for the header. Absent stats are
            omitted from the header — model objects carry no fit
            statistics and inventing them would be dishonest.
        reference: the tube the reference data (capacitances, grid
            resistor) are looked up by; default ``tube_type``. The two
            differ when the subcircuit has a name of the user's.
        load_per_anode: of the readings the model describes
            (``distortion.load_per_anode``): with the screen of the tube on
            its anode a file of three pins carries the current of both.

    Raises:
        RuntimeError: unknown model type, or a Koren pentode model
            without ``kg2`` (its screen current was never fitted).
    """
    info = fit_info or {}
    tube = tube_type or getattr(model, "name", "tube")
    ref, borrowed = _reference_data(reference or tube)
    model_type = getattr(model, "model_type", None)
    if model_type not in _TEXT_OF:
        raise RuntimeError(
            f"model type '{model_type}' cannot be exported to SPICE")

    of_a_triode = not has_a_screen_pin(model_type, model.topology)
    per_anode = load_per_anode if of_a_triode else 1.0
    file = SubcircuitFile(
        name=subcircuit_name(tube), tube_type=tube,
        rms_error=info.get("rms_error"), max_error=info.get("max_error"),
        n_points=info.get("n_points"), ig2_rms=info.get("ig2_rms"),
        backend=info.get("backend", _NOT_FITTED_AGAIN), ref=ref,
        mfg_date=mfg_date, origin=origin_of_reference_model(model) or "",
        per_anode=per_anode)
    _write(path, model, file)
    log.info("Exported loaded %s model to %s (no refit)", model_type, path)
    return _told(SpiceFitResult(
        model_type=TOPOLOGY_TRIODE if of_a_triode else TOPOLOGY_PENTODE,
        algorithm=model_type,
        # (all the numbers a set of the kind has, those of other tubes too)
        params=(model.params_dict() if model_type == MODEL_TYPE_KOREN
                else asdict(getattr(model, model_type))),
        rms_error=file.rms_error,
        max_error=file.max_error,
        n_points=file.n_points or 0,
        path=path,
        # the file is worth what the fit of the model was
        warnings=fit_warnings_of(model),
        load_per_anode=per_anode,
    ), file, borrowed)


def _fitted(model_type: str, points: List[Dict], topology: str,
            ref: Optional[TubeRefParams]) -> "ModelFitResult":
    """The fit a file is written of: the one the program makes anywhere. That
    of Koren sets out from the set of the reference as well."""
    # (the module of a model is loaded by whoever asks for the model: it puts
    # itself into MODEL_REGISTRY, whose order the lists of the window have)
    if model_type == MODEL_TYPE_REEFMAN:
        from lm19.reefman import fit_reefman
        return fit_reefman(points, topology)
    if model_type == MODEL_TYPE_DEMPWOLF:
        from lm19.dempwolf import fit_dempwolf
        # A triode-connected scan becomes a model of three pins, and the fit has
        # to be of the equations that model has: the numbers of a pentode fit
        # (what this fitter makes of such a scan by itself) mean nothing in them.
        return fit_dempwolf(points, TOPOLOGY_TRIODE
                            if topology == TOPOLOGY_TRIODE_CONNECTED else topology)
    # (Koren's of a pentode in triode connection is a triode's by itself)
    from lm19.tube_sim import fit_koren
    return fit_koren(points, topology, ref.koren if ref else None)


def _topology_by_itself(tube_type: str, points: List[Dict],
                        ref: Optional[TubeRefParams]) -> str:
    """What a tube is fitted as where nobody has said: what the reference
    knows it for, a triode where it does not."""
    if ref:
        log.info("Auto-detected topology '%s' for '%s' → %s",
                 ref.topology, tube_type, ref.name)
        return ref.topology
    # (a triode has no screen, or is a pentode with the screen on
    # its anode)
    if has_screen(points) and connection_shown_by(points) == TOPOLOGY_PENTODE:
        log.warning(
            "No reference for '%s' and the data looks like an "
            "independent-screen pentode (Ug2 swept against Ua) — "
            "fitting as TRIODE is likely wrong; pass an explicit "
            "topology or add the tube to tube_params.json", tube_type)
    else:
        log.info("No reference for '%s', defaulting to triode",
                 tube_type)
    return TOPOLOGY_TRIODE


def fit_and_export_spice(
    path: str,
    tube_type: str,
    points: List[Dict],
    topology: Optional[str] = None,
    model_type: str = MODEL_TYPE_KOREN,
    mfg_date: str = "",
    reference: Optional[str] = None,
) -> SpiceFitResult:
    """Fit tube model to measured data and export SPICE subcircuit.

    Auto-detects triode/pentode topology from tube_params.json or
    measurement data. Returns SpiceFitResult for model overlay on plots.

    Args:
        path: output file path (.sub)
        tube_type: tube type name for the subcircuit
        points: measurement dicts with ua, ug1, ug2, ia, ig2 keys
        topology: override — "triode", "pentode", "triode_connected", or None
        model_type: "koren", "dempwolf", or "reefman"
        reference: the tube the reference data (capacitances, grid
            resistor, first guess of the fit) are looked up by; default
            ``tube_type``. The two differ when the subcircuit has a name
            of the user's ("EL84_L1"): looked up by that name, the data
            were not found and the file had no capacitances.

    Returns:
        SpiceFitResult with fitted params and fit quality.

    Raises:
        ModelFitError: the fitter gave no model (too few points, a triode
            for a model that needs a screen).
    """
    ref, borrowed = _reference_data(reference or tube_type)
    if topology is None:
        topology = _topology_by_itself(tube_type, points, ref)
    fit = _fitted(model_type, points, topology, ref)
    per_anode = (1.0 if fit.topology == TOPOLOGY_PENTODE
                 else distortion.load_per_anode(points))
    file = SubcircuitFile(
        name=subcircuit_name(tube_type), tube_type=tube_type,
        rms_error=fit.rms_error, max_error=fit.max_error,
        n_points=fit.n_points, ig2_rms=fit.rms_ig2, backend=_FITTED_BY,
        ref=ref, mfg_date=mfg_date, per_anode=per_anode)
    _write(path, fit.model, file)
    return _told(SpiceFitResult(
        model_type=fit.topology, algorithm=fit.model_type, params=fit.params,
        rms_error=fit.rms_error, max_error=fit.max_error,
        n_points=fit.n_points, path=path, warnings=list(fit.warnings),
        load_per_anode=per_anode), file, borrowed)


__all__ = [
    # Public API
    "SpiceFitResult",
    "fit_and_export_spice",
    "export_spice_from_model",
    "has_a_screen_pin",
    # The equations and the fits of Koren, which are asked for here as well
    "_koren_ia",
    "_koren_ia_pentode",
    "_koren_ig2_pentode",
    "_fit_koren_scipy",
    "_fit_pentode_scipy",
]
