"""The model of a tube as a SPICE file: what it is made of, and the schematics
and the second tube of a pair written beside it.

The fitters are taken where they are used: they bring the whole of scipy with
them, which the start of the program does not wait for.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox, QWidget

from app.exports.spice_dialog import SpiceExportDialog
from app.exports.words import EXPORT_ERRORS, failure_text
from app.model_words import fit_warning_lines
from app.plotting.legend import LEGEND_MODE_KEYS
from i18n_setup import t
from lm19 import ltspice_asc
from lm19.amp_pair import screen_feed, screens_apart
from lm19.amplifier.constants import CIRCUIT_CF, CIRCUIT_PP
from lm19.amplifier.distortion import load_per_anode
from lm19.constants import OHM_PER_KOHM, PERCENT, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.label_formats import warned
from lm19.ltspice_asc import AmpSchematicParams
from lm19.tube_params import tube_of_reference_model

if TYPE_CHECKING:
    from lm19.amp_engine import AmpParams
    from lm19.spice_export import SpiceFitResult

log = logging.getLogger(__name__)

# ── module local constants ──
_SCHEMATIC_RK_OHM = "1.5k"  # cathode resistor of the resistive test stage
# A stage biased by nothing keeps a resistor in its schematic, too small to
# move the cathode.
_LEAST_RK_OHM = 1e-3
# What the name of the second tube of a pair ends with.
_SECOND_TUBE = "_B"


def _schematic_ohms(kohm: float) -> str:
    """A resistance of the amplifier panel as a schematic value."""
    return f"{kohm}k" if kohm >= 1 else f"{int(kohm * OHM_PER_KOHM)}"


def amp_schematic_params(
    params: "AmpParams", analysed_swing: Optional[float] = None,
    self_bias_ohm: Optional[float] = None,
) -> AmpSchematicParams:
    """What the amplifier panel contributes to an exported schematic.

    The loads are those of the ANODE winding and the windings are given
    in its turns — the way the analysis takes them. Bias and swing are
    the operating point a transformer stage and a cathode follower are
    written with; ``analysed_swing`` is the drive the analysis took when
    the panel leaves the swing unset (with feedback in the stage it is
    not the reach of the measured grid levels). The resistive stage is
    biased by a cathode resistor: ``self_bias_ohm`` is the one that sets
    the bias of the panel (``AmplifierEngine.self_bias_ohm``; ``None`` — a
    typical one, and the cathode then stands wherever it puts it).

    A screen resistor moves the screen off the voltage the tube was
    measured at: the schematic then gets what the resistor is fed from,
    the way the analysis takes it — the voltage set for it or the anode
    supply.
    """
    screen_resistor = params.screen_resistor or 0.0
    if screen_resistor > 0.0:
        ug2: Optional[float] = params.screen_supply or params.ub
    else:
        # no level chosen: the generator takes the middle one of the scan
        ug2 = params.ug2_filter or None
    return AmpSchematicParams(
        circuit=params.circuit,
        ub=params.ub,
        ra_ohm=_schematic_ohms(params.ra),
        rk_ohm=(_SCHEMATIC_RK_OHM if self_bias_ohm is None
                else f"{max(self_bias_ohm, _LEAST_RK_OHM):.4g}"),
        cathode_rest_v=0.0 if self_bias_ohm is None else abs(params.ug1_bias),
        measured_at=params.ug2_filter or None,
        ra_dc_ohm=f"{int(params.ra_dc * OHM_PER_KOHM)}",
        pp_ra_dc_ohm=f"{int(params.pp_ra_dc * OHM_PER_KOHM)}",
        ug2=ug2,
        ra_aa_ohm=_schematic_ohms(params.pp_raa),
        ul_tap=params.ul_tap or 0.0,
        cathode_winding=params.cathode_winding or 0.0,
        ug1_bias=params.ug1_bias,
        half_swing=params.half_swing or analysed_swing or 0.0,
        screen_resistor_ohm=screen_resistor * OHM_PER_KOHM,
        screen_bypass=bool(screen_resistor and params.screen_bypass),
        cf_rk_ohm=_schematic_ohms(params.cf_rk),
        cf_rl_ohm=_schematic_ohms(params.cf_rl),
    )


def spice_file_notes(result: "SpiceFitResult", tube: str,
                     own_capacitances: bool = True) -> List[str]:
    """What the user is told of an exported file: the degradations its fit
    reported, and whose interelectrode capacitances it carries — no
    measurement gives them, and those of another tube, or none, must not
    pass for the tube's own. *own_capacitances* False leaves out the
    ordinary case, for a list of many files."""
    # Degraded exports must not look like clean ones.
    notes = fit_warning_lines(result.warnings)
    if result.caps_pentode_only:
        notes.append(warned(t("msg.Spice_caps_pentode_only", tube=tube)))
    elif result.caps_of is None:
        notes.append(warned(t("msg.Spice_caps_none", tube=tube)))
    elif result.caps_borrowed:
        notes.append(warned(t("msg.Spice_caps_borrowed",
                              reference=result.caps_of, tube=tube)))
    elif own_capacitances:
        notes.append(t("msg.Spice_caps_own", reference=result.caps_of))
    if result.caps_without_output:
        notes.append(warned(t("msg.Spice_caps_without_output",
                              reference=result.caps_of)))
    if result.load_per_anode != 1.0:
        notes.append(t("msg.Spice_with_the_screen",
                       pct=f"{(result.load_per_anode - 1.0) * PERCENT:.0f}"))
    return notes


# ── what a file may be made of ──

@dataclass(frozen=True)
class SpiceSources:
    """The series on the plots a file may be of, by their ids: ``labels`` of
    all of them, ``points`` of all of them, ``models`` — those that are
    models, ``model_parents`` — the series each was fitted to.

    The mode, the tube and the date of a lamp are properties of the data: a
    series tells its own through ``topology_of``, ``tube_of`` ("" — not known)
    and ``mfg_date_of`` ("" — not known). ``topology``, ``tube_type`` and
    ``mfg_date`` — of the next run as it is set up — stand where it cannot be
    asked."""

    tube_type: str
    topology: Optional[str] = None
    mfg_date: str = ""
    points: Sequence[Dict] = ()
    labels: Mapping[int, str] = field(default_factory=dict)
    models: Mapping[int, object] = field(default_factory=dict)
    model_parents: Mapping[int, int] = field(default_factory=dict)
    topology_of: Optional[Callable[[int], str]] = None
    tube_of: Optional[Callable[[int], str]] = None
    mfg_date_of: Optional[Callable[[int], str]] = None

    def mode_of(self, sid: Optional[int]) -> Optional[str]:
        if self.topology_of is None or sid is None:
            return self.topology
        return self.topology_of(sid)

    def tube_of_file(self, sid: int, model: Optional[object]) -> str:
        """The tube a file of series *sid* is of. A reference model written as
        it is is of the tube of the reference, whatever it was laid over."""
        known = tube_of_reference_model(model) if model is not None else None
        if not known and self.tube_of is not None:
            known = self.tube_of(sid)
        return known or self.tube_type

    def date_of_file(self, sid: int, model: Optional[object]) -> str:
        """When the lamp of a file was made. A reference model is of a type
        and not of a lamp: it has none."""
        if model is not None and tube_of_reference_model(model) is not None:
            return ""
        return self.mfg_date if self.mfg_date_of is None else self.mfg_date_of(sid)

    def model_of(self, sid: int) -> Optional[object]:
        """The model of series *sid*: the series itself when it is a
        model series, else the latest model fitted to it."""
        fitted = [self.models[sid]] if sid in self.models else [
            model for model_sid, model in self.models.items()
            if self.model_parents.get(model_sid) == sid]
        if not fitted:
            return None
        # the parameters of a model pinned to the line of a
        # triode-connected scan are those of the pentode model in it
        return getattr(fitted[-1], "pentode_model", fitted[-1])

    def model_types(self) -> Dict[int, str]:
        """The kind of the model each series has, of those that have one: by
        every source the dialog offers — a model fitted to a series is that
        series' to be written by, and its own curves may have left the plots."""
        written_by = {sid: self.model_of(sid) for sid in {*self.labels, *self.models}}
        return {sid: getattr(model, "model_type", "?")
                for sid, model in written_by.items() if model is not None}

    def fitted_to(self) -> Dict[int, int]:
        """For each model fitted to a series, that series: the two are one
        tube. A model of the reference is of its own, whatever it was laid
        over."""
        return {sid: parent for sid, parent in self.model_parents.items()
                if tube_of_reference_model(self.models.get(sid)) is None}

    def measured_series_of(self, sid: int) -> Optional[int]:
        """The measured series behind *sid*: the series itself or, for
        a model series, the one the model was fitted to. ``None`` — a
        model with no measured series known. A fit is made to measured
        points only: the curves a model left on the plot are that
        model, and a fit to them reports the error against itself."""
        return self.model_parents.get(sid) if sid in self.models else sid

    def points_of(self, sid: Optional[int]) -> List[Dict]:
        if sid is None:
            return []
        return [p for p in self.points if p.get("series_id", 0) == sid]


@dataclass(frozen=True)
class _TubeFile:
    """One ``.sub`` file: where it goes, the name of the subcircuit in it, the
    tube it is of and what it is made of — ``model`` as it is or, without one,
    a fit to the ``points``."""

    path: str
    name: str
    tube: str
    mfg_date: str
    points: List[Dict]
    topology: Optional[str]
    model: Optional[object] = None

    @property
    def second(self) -> Path:
        """The file of the second tube of a pair: beside this one, of its
        kind (the user may name a ``.lib``)."""
        return Path(self.path).with_stem(self.name + _SECOND_TUBE)

    def has_a_screen_pin(self, model_type: str) -> bool:
        """... of a fit of ``model_type``, where it is not of a model as it is."""
        from lm19.spice_export import has_a_screen_pin

        if self.model is not None:
            return has_a_screen_pin(self.model.model_type, self.model.topology)
        return has_a_screen_pin(model_type, self.topology)

    def write(self, model_type: str) -> "SpiceFitResult":
        """Write it; a fit is of ``model_type``."""
        from lm19.spice_export import export_spice_from_model, fit_and_export_spice

        if self.model is not None:
            # as-is export: the exact model the plots/analysis use
            return export_spice_from_model(
                self.path, self.model, tube_type=self.name, mfg_date=self.mfg_date,
                reference=self.tube, load_per_anode=load_per_anode(self.points))
        return fit_and_export_spice(
            self.path, self.name, self.points, topology=self.topology,
            model_type=model_type, mfg_date=self.mfg_date, reference=self.tube)


class _SpiceExport:
    """One export, from the dialog the user has confirmed on: the file they
    name, the schematics and the second tube beside it, and what they are told
    of them in the end."""

    def __init__(self, parent: Optional[QWidget], sources: SpiceSources,
                 stage: AmpSchematicParams, choice: SpiceExportDialog) -> None:
        self._parent = parent
        self._sources = sources
        self._stage = stage
        self._choice = choice
        self._model = self._model_as_it_is()

    def run(self, points: List[Dict]) -> None:
        """``points`` — of the current scan: written where no series can be
        chosen."""
        source = self._choice.source_sid()
        tube = self._sources.tube_of_file(source, self._model)
        path = self._where_to(tube.replace(" ", "_"))
        if not path:
            return
        made_of = self._points_of_the_source(points)
        if made_of is None:
            return
        points, fitted_sid = made_of
        # The name of the file is that of the subcircuit: the user names tubes
        # one by one ("12AU7_tube1.sub"), and two of a kind then have
        # different .SUBCKT names.
        first = _TubeFile(
            path, Path(path).stem, tube,
            self._sources.date_of_file(source, self._model),
            points, self._sources.mode_of(fitted_sid), self._model)
        if not self._may_be_written(self._beside(first)):
            return
        try:
            QMessageBox.information(self._parent, t("msg.Spice_export"),
                                    "\n".join(self._write(first)))
        except EXPORT_ERRORS as exc:
            log.exception("SPICE export failed")
            QMessageBox.critical(self._parent, t("msg.Spice_export"),
                                 t("msg.Spice_error", error=failure_text(exc)))

    def _where_to(self, name: str) -> str:
        """The file the user names, ``name`` offered; "" - none. One a schematic
        beside it could not name to LTspice is asked for again."""
        while True:
            path, _ = QFileDialog.getSaveFileName(
                self._parent, t("msg.Spice_export"), name, t("msg.Spice_filter"))
            if not path or not self._draws_something or ltspice_asc.names_what_ltspice_finds(Path(path).name):
                return path
            name = path
            QMessageBox.warning(self._parent, t("msg.Spice_export"),
                                t("msg.Spice_name_for_ltspice", name=Path(path).name))

    # ── what is written ──

    def _model_as_it_is(self) -> Optional[object]:
        """The model already fitted to the source, where the user asked for
        that one; ``None`` — a model is fitted for the file."""
        if not self._choice.use_loaded_model:
            return None
        model = self._sources.model_of(self._choice.source_sid())
        if (model is None and len(self._sources.models) == 1
                and len(self._sources.labels) <= 1):
            # single fitted model, source combo hidden → it is the one
            return next(iter(self._sources.models.values()))
        return model

    def _points_of_the_source(
            self, scan_points: List[Dict]) -> Optional[Tuple[List[Dict], Optional[int]]]:
        """The points a file is made of and the series they are of: the
        measured ones — a model chosen as the source stands for the series it
        was fitted to. ``None`` — there are none, and the user is told."""
        sid = self._choice.pp_tube_a_sid
        if sid is None or not self._sources.points:
            return scan_points, self._choice.source_sid()
        measured_sid = self._sources.measured_series_of(sid)
        measured = self._sources.points_of(measured_sid)
        if measured:
            return measured, measured_sid
        own = self._sources.points_of(sid)
        if self._model is not None and own:
            # written as it is: its curves only size the schematics
            return own, sid
        if sid in self._sources.models:
            log.warning("SPICE export aborted — the source (sid=%s) is a "
                        "model with no measured series to fit to", sid)
            why = t("msg.Spice_series_is_model")
        else:
            # The selected series has NO points — fitting the
            # full unfiltered set silently would produce a model of the
            # wrong tube. Abort visibly instead.
            log.warning("SPICE export aborted — selected tube A series "
                        "(sid=%s) has no points", sid)
            why = t("msg.Spice_series_empty", sid=str(sid))
        QMessageBox.warning(self._parent, t("msg.Spice_export"), why)
        return None

    @property
    def _second_sid(self) -> Optional[int]:
        """The series of the second tube of a pair of two; ``None`` — no pair,
        or a matched one."""
        return self._choice.pp_tube_b_sid if self._choice.amp_circuit == CIRCUIT_PP else None

    def _beside(self, first: _TubeFile) -> List[Path]:
        """The files that go beside the one the user named. Of the symbols, which
        are copies of the program's own, those the user has drawn over."""
        beside: List[Path] = []
        drawn: List[str] = []       # the tubes in the schematics
        can_be_drawn = self._open_screen_of(first) is None
        if self._choice.generate_test_schematic and can_be_drawn:
            beside.append(ltspice_asc.schematic_beside(first.path, first.name))
            drawn = [first.name]
        if self._choice.generate_amp_schematic and can_be_drawn and self._screens_fed_apart(first) is None:
            beside.append(ltspice_asc.schematic_beside(
                first.path, first.name, self._choice.amp_circuit))
            drawn = [first.name] if self._second_sid is None else [first.name, first.second.stem]
        if self._second_sid is not None and self._sources.points:
            beside.append(first.second)
        return beside + ltspice_asc.symbols_drawn_over(first.path, drawn)

    def _may_be_written(self, beside: Sequence[Path]) -> bool:
        """Whether the user lets those of them go that are already there: the
        dialog of the system has asked about the file it names, and about none
        of these."""
        there = [one.name for one in beside if one.exists()]
        return not there or QMessageBox.question(
            self._parent, t("msg.Spice_export"),
            t("msg.Spice_beside_are_there", names=", ".join(there)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    # ── the writing ──

    def _write(self, first: _TubeFile) -> List[str]:
        """Every file of the export; the lines the user is told of them in."""
        result = first.write(self._choice.model_type)
        test_asc = self._draw_test_schematic(first, result.model_type)
        said = [self._told_of_the_first(first, result),
                *spice_file_notes(result, first.tube), *self._told_of_an_open_screen(first)]
        if test_asc:
            said.append(t("msg.Spice_test_asc_saved", path=test_asc))
        apart = self._screens_fed_apart(first) if self._choice.generate_amp_schematic else None
        amp_asc = self._draw_amp_schematic(first, result.model_type) if apart is None else None
        if amp_asc:
            said.append(t("msg.Spice_amp_asc_saved", path=amp_asc))
        elif apart is not None:
            log.warning("SPICE export: no schematic of the pair, its screens were fed apart: %s, %s", *apart)
            said.append(warned(t("msg.Spice_pair_screens_apart", screen_a=apart[0], screen_b=apart[1])))
        if self._draws_something and self._open_screen_of(first) is not None:
            said.append(warned(t("msg.Spice_no_schematic_of_an_open_screen")))
        if self._second_sid is not None and self._sources.points:
            said += self._write_second_tube(first)
        return said

    @staticmethod
    def _told_of_the_first(first: _TubeFile, result: "SpiceFitResult") -> str:
        model = t("msg.Spice_model_" + result.model_type)
        algorithm = result.algorithm.capitalize()
        if first.model is not None:
            # exported as-is: there are no fresh fit statistics to show
            return t("msg.Spice_loaded_ok",
                     path=first.path, model=model, algorithm=algorithm)
        return t("msg.Spice_fit_ok",
                 path=first.path, model=model, algorithm=algorithm,
                 rms=f"{result.rms_error:.2f}",
                 max=f"{result.max_error:.2f}",
                 n=str(result.n_points))

    @property
    def _draws_something(self) -> bool:
        return self._choice.generate_test_schematic or self._choice.generate_amp_schematic

    def _open_screen_of(self, one: _TubeFile) -> Optional[str]:
        """Where the screen stood by the anode, in words, of a tube whose file
        has a pin for it all the same. The schematics feed such a pin from a
        supply of its own: that is another tube, 1.3 mA of an EL84 that was
        measured at 45. ``None`` - the file is of the tube as it stands."""
        if not one.has_a_screen_pin(self._choice.model_type):
            return None
        feed = screen_feed(one.points, None, one.topology)
        return None if feed is None or feed.from_anode is None else feed.text()

    def _told_of_an_open_screen(self, one: _TubeFile) -> List[str]:
        screen = self._open_screen_of(one)
        if screen is None:
            return []
        log.warning("SPICE export: %s has a pin for a screen that was measured at %s", one.path, screen)
        return [warned(t("msg.Spice_screen_on_the_anode", screen=screen))]

    def _draw_test_schematic(self, first: _TubeFile, topology: str) -> Optional[str]:
        if not self._choice.generate_test_schematic or self._open_screen_of(first) is not None:
            return None
        return ltspice_asc.generate_test_schematic(
            first.path, first.name, first.points, topology)

    def _screens_fed_apart(self, first: _TubeFile) -> Optional[Tuple[str, str]]:
        """How the screens of two tubes that make no pair in the schematic were
        fed, in words: one was measured on its anode or at another voltage, and
        the panel has no figures of such a pair, or the file of one alone has a
        pin for it. ``None`` - nothing stands in the way."""
        second = self._second(first)
        if second is None:
            return None
        feeds = [screen_feed(one.points, self._stage.measured_at, one.topology) for one in (first, second)]
        pins = {one.has_a_screen_pin(self._choice.model_type) for one in (first, second)}
        if screens_apart(*feeds) is None and len(pins) == 1:
            return None
        one, other = (feed.text() if feed is not None else t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE]) for feed in feeds)
        return one, other

    def _draw_amp_schematic(self, first: _TubeFile, topology: str) -> Optional[str]:
        """The stage of the panel around the tube, in the circuit the user has
        chosen for the sheet; a pair of two is drawn with the file of the second
        tube in it."""
        if not self._choice.generate_amp_schematic or self._open_screen_of(first) is not None:
            return None
        choice, stage = self._choice, self._stage
        # (the drive of a follower carries its output: tens of volts, where
        # the grid of any other stage takes no more than its bias)
        same_drive = (choice.amp_circuit == CIRCUIT_CF) == (stage.circuit == CIRCUIT_CF)
        return ltspice_asc.generate_amp_schematic(
            first.path, first.name, first.points, topology,
            replace(stage, circuit=choice.amp_circuit, r_load=choice.r_load, f_low=choice.f_low,
                    half_swing=stage.half_swing if same_drive else 0.0),
            second=None if self._second_sid is None else first.second)

    def _second(self, first: _TubeFile) -> Optional[_TubeFile]:
        """The file of the second tube of a pair of two. ``None`` - there is no
        such tube, or neither points nor a model to make its file of."""
        sources, sid = self._sources, self._second_sid
        if sid is None:
            return None
        # the checkbox covers BOTH tubes: an as-is tube A with a
        # refitted tube B would silently mismatch the pair
        model = sources.model_of(sid) if self._choice.use_loaded_model else None
        # a fit of tube B is made to measured points, like tube A's
        measured_sid = sources.measured_series_of(sid)
        points = sources.points_of(measured_sid)
        if model is None and not points:
            return None
        return _TubeFile(
            str(first.second), first.second.stem, sources.tube_of_file(sid, model),
            sources.date_of_file(sid, model), points or sources.points_of(sid),
            sources.mode_of(measured_sid), model)

    def _write_second_tube(self, first: _TubeFile) -> List[str]:
        """The file of the second tube of a pair; the lines the user is told of
        it in."""
        second = self._second(first)
        if second is None:
            # The schematic of the stage references <name>_B.sub — without
            # points the file is never written and the schematic ships with a
            # dead include.
            log.warning("PP mismatched: tube B series (sid=%s) has no "
                        "measured points — %s NOT created, the "
                        "amp schematic references a missing file", self._second_sid, first.second.name)
            return [warned(t("msg.Spice_pp_tube_b_missing", name=first.second.name))]
        result = second.write(self._choice.model_type)
        if second.model is not None:
            told = t("msg.Spice_pp_tube_b_saved_loaded", path=second.path)
        else:
            told = t("msg.Spice_pp_tube_b_saved", path=second.path,
                     rms=f"{result.rms_error:.2f}")
        return [told, *spice_file_notes(result, second.tube), *self._told_of_an_open_screen(second)]


def export_spice(
    parent: Optional[QWidget],
    points: List[Dict],
    tube_type: str,
    topology: Optional[str] = None,
    amp_params: Optional[AmpSchematicParams] = None,
    all_points: Optional[List[Dict]] = None,
    series_labels: Optional[Mapping[int, str]] = None,
    mfg_date: str = "",
    series_models: Optional[Mapping[int, object]] = None,
    topology_of: Optional[Callable[[int], str]] = None,
    series_model_parents: Optional[Mapping[int, int]] = None,
    source_sid: Optional[int] = None,
    tube_b_sid: Optional[int] = None,
    tube_of: Optional[Callable[[int], str]] = None,
    mfg_date_of: Optional[Callable[[int], str]] = None,
) -> None:
    """Export SPICE model fitted to measured data.

    Args:
        parent: parent widget for dialogs.
        points: current scan points (without series_id).
        tube_type: lamp type name, where the series does not tell its own.
        topology: force topology ("triode"/"pentode") or None for auto.
        amp_params: the stage of the amplifier panel, for its schematic.
        series_labels: the series on the plots, the current scan among
            them — the sources the dialog offers.
        topology_of: the tube mode of a series by its id; it wins over
            ``topology`` — the series exported says what was measured,
            the scan setup describes the next run.
        series_model_parents: for each model series, the series it was
            fitted to — "export the loaded model" then finds the model
            of the series chosen as the source.
        source_sid: the source the dialog stands on — the series the
            amplifier panel analyses, whose stage the schematic is of.
        tube_b_sid: the second tube the dialog stands on — that of the
            pair of two on the amplifier panel (None: no such pair).
        tube_of: the tube a series was measured on, by its id ("" — not
            known); like the mode it is a property of the data: the
            capacitances written into the file are of that tube, not of
            the one selected for the next run.
        mfg_date_of: the manufacturing date of the lamp a series was
            measured on, by its id ("" — not known); without it
            ``mfg_date`` stands for all.
    """
    if not points:
        QMessageBox.warning(parent, t("msg.Spice_export"), t("msg.Spice_no_data"))
        return
    sources = SpiceSources(
        tube_type=tube_type, topology=topology, mfg_date=mfg_date,
        points=all_points or (), labels=series_labels or {}, models=series_models or {},
        model_parents=series_model_parents or {},
        topology_of=topology_of, tube_of=tube_of, mfg_date_of=mfg_date_of)
    stage = amp_params or AmpSchematicParams()
    dlg = SpiceExportDialog(
        parent, series_labels=series_labels, loaded_models=sources.model_types(),
        source_sid=source_sid, tube_b_sid=tube_b_sid, circuit=stage.circuit,
        own_screen=lambda sid: sources.mode_of(sources.measured_series_of(sid)) in (
            None, TOPOLOGY_PENTODE),
        fitted_to=sources.fitted_to())
    if dlg.exec() == QDialog.DialogCode.Accepted:
        _SpiceExport(parent, sources, stage, dlg).run(points)
