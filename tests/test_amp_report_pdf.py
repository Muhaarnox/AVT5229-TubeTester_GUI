"""Amplifier-analysis PDF report.

Pins:
- build_amp_header_lines — the data analysed, the stage in full, the HD
  method the figures come from;
- build_spectrum_table_html — the harmonics as a table (per cent and
  decibels), nothing when < 2 harmonics;
- build_verify_table_html — both columns named in words, a difference
  only against a figure that prints as one, no path in a document;
- build_optimizer_html — what the optimizer was asked, what it offers
  and whether the stage of the report is its best point;
- the netlist of a verification calls the model with the pins it has;
- generate_amp_pdf_report — valid PDF, size grows with content,
  OSError on a missing directory (QTextDocument.print_ is silent);
- generalized ask_report_options: specs=AMP_REPORT_SECTIONS,
  session_key isolation (scan quiet mode does not mute amp).
"""

import re
from dataclasses import replace
from html import escape
from pathlib import Path

import pytest

from PySide6.QtGui import QPixmap
from PySide6.QtPdf import QPdfDocument

from app.amp_report_pdf import (
    _UNITS,
    EngineFigures,
    build_amp_header_lines,
    build_optimizer_html,
    build_spectrum_table_html,
    generate_amp_pdf_report,
    in_the_units_of_a_document,
)
from app.report_sections import AMP_REPORT_SECTIONS, AMP_SECTION_IDS
from app.amplifier_report import method_label
from app.amplifier_tab import AmplifierTab, source_label
from i18n_setup import available_locales, locale_override, t, translator_for
from lm19.amplifier.constants import KEY_HD3_NOT_READ
from app.report_options_dialog import (
    ask_report_options,
    reset_session,
)
from lm19.amp_engine import AmplifierEngine, AmpParams, AnalysisResult
from lm19.app_config import AppConfig
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    CLASS_A_POWER_ABSOLUTE,
    CLASS_A_POWER_OFF,
    CLASS_A_POWER_PERCENT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
)
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import MINUS_SIGN, NO_VALUE, warned
from lm19.tube_sim import quick_pentode
from lm19.version import APP_VERSION


@pytest.fixture(autouse=True)
def _fresh_session():
    reset_session()
    yield
    reset_session()


class TestAmpHeaderLines:
    """The header says what the analysis ran on, the stage in full and
    the HD method the figures come from."""

    PARAMS = AmpParams(ub=300.0, ra=8.0, pp_raa=9.5, pp_ra_dc=0.12,
                       ug1_bias=-14.7, circuit=CIRCUIT_PP,
                       hd_method=HD_METHOD_DFT, ug2_filter=310.0,
                       half_swing=12.0)

    def test_the_stage_is_described_in_full(self):
        lines = build_amp_header_lines(self.PARAMS)
        assert lines[0] == t(
            "report.Stage_circuit", circuit=t(f"amp.circuit_{CIRCUIT_PP}"),
            ub="300", load="Raa 9.5 kΩ, Rdc 0.12 kΩ")
        assert lines[1].startswith(t(
            "report.Stage_point", bias=MINUS_SIGN + "14.7",
            parts=t("report.Stage_drive", v="12")))
        assert "Ug2 310 V" in lines[1]
        # the pair: two tubes alike unless told otherwise
        assert lines[1].endswith(t("report.Stage_pair_matched"))

    def test_the_stage_lines_are_those_of_every_report(self):
        from app.stage_text import stage_lines

        lines = build_amp_header_lines(self.PARAMS, analysed_swing=7.5,
                                       tube_b="E2")
        assert lines[:2] == stage_lines(self.PARAMS, t,
                                        analysed_swing=7.5, tube_b="E2")

    def test_the_second_tube_of_a_pair_reaches_the_header(self):
        from dataclasses import replace

        apart = replace(self.PARAMS, pp_matched=False)
        lines = build_amp_header_lines(apart, tube_b="E2")
        assert lines[1].endswith(t("report.Stage_pair_tube_b", tube="E2"))

    def test_the_drive_the_analysis_took_reaches_the_header(self):
        from dataclasses import replace

        free = replace(self.PARAMS, half_swing=None)
        lines = build_amp_header_lines(free, analysed_swing=7.52)
        assert t("report.Stage_drive_auto", v="7.52") in lines[1]

    def test_the_method_is_named_by_its_name(self):
        lines = build_amp_header_lines(self.PARAMS,
                                       used_method=HD_METHOD_DFT)
        assert lines[-1] == t("amp.opt_method_used",
                              method=method_label(HD_METHOD_DFT))

    def test_a_method_other_than_the_one_asked_is_said(self):
        from dataclasses import replace

        asked_auto = replace(self.PARAMS, hd_method=HD_METHOD_AUTO)
        lines = build_amp_header_lines(asked_auto,
                                       used_method=HD_METHOD_CHEBYSHEV)
        assert lines[-1] == t(
            "report.Amp_method_used", asked=method_label(HD_METHOD_AUTO),
            used=method_label(HD_METHOD_CHEBYSHEV))

    def test_a_method_nobody_reported_is_the_one_asked(self):
        lines = build_amp_header_lines(self.PARAMS)
        assert lines[-1] == t("amp.opt_method_used",
                              method=method_label(HD_METHOD_DFT))

    def test_the_data_and_what_was_computed_on_them(self):
        lines = build_amp_header_lines(
            self.PARAMS, data_label="EL84 saved L42",
            sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN])
        assert lines[0] == t(
            "report.Amp_data_on", label="EL84 saved L42",
            sources=", ".join((source_label(SOURCE_MEASUREMENTS),
                               source_label(MODEL_TYPE_KOREN))))
        # in words, never by the code of the source
        assert SOURCE_MEASUREMENTS not in lines[0]
        # a model of the reference is not of the tube of the data
        of_another = build_amp_header_lines(
            self.PARAMS, data_label="EL84 saved L42",
            sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN],
            reference_tubes={MODEL_TYPE_KOREN: "KT88"})
        assert of_another[0] == lines[0].replace("Koren", "Koren KT88")

    def test_the_data_alone_when_no_source_is_known(self):
        lines = build_amp_header_lines(None, data_label="EL84 saved L42")
        assert lines == [t("report.Amp_data", label="EL84 saved L42")]

    def test_no_params_no_stage(self):
        assert build_amp_header_lines(None) == []

    def test_the_header_carries_no_date_and_no_lamp_line(self):
        """The date of the document stands in the footer, the tube and
        the lamp — in the title."""
        text = "\n".join(build_amp_header_lines(
            self.PARAMS, data_label="x", sources=[SOURCE_MEASUREMENTS]))
        assert "20" + "2" not in text.replace("Ug2", "")
        assert "Lamp ID" not in text and "Date" not in text


class TestSpectrumTable:
    DIST = {"hd2": 1.5, "hd3": 0.4, "hd5": 0.01, "hd7": 0.0}

    def test_each_harmonic_in_per_cent_and_in_decibels(self):
        html = build_spectrum_table_html(self.DIST)
        assert "<th>HD2</th><th>HD3</th><th>HD5</th><th>HD7</th>" in html
        assert ("<tr><td>%</td><td>1.50</td><td>0.400</td>"
                "<td>0.0100</td><td>0</td></tr>") in html
        # 20 lg (x / 100): 1.5 % is 36 dB below the fundamental
        # written with the minus sign of the documents, not a hyphen
        assert (f"<tr><td>dB</td><td>{MINUS_SIGN}36</td>"
                f"<td>{MINUS_SIGN}48</td><td>{MINUS_SIGN}80</td>"
                f"<td>{NO_VALUE}</td></tr>") in html
        assert "-" not in html.split("<tr><td>dB</td>")[1]
        assert t("report.Amp_spectrum_title") in html

    def test_the_rounding_of_a_solve_is_no_figure(self):
        """The second harmonic of a matched pair was printed: 3.81e-14 with
        its thirteen zeros, "-308 dB"."""
        html = build_spectrum_table_html({"hd2": 3.81e-14, "hd3": 0.437, "hd5": 0.0009})
        assert ("<tr><td>%</td><td>&lt; 0.001</td><td>0.437</td>"
                "<td>&lt; 0.001</td></tr>") in html
        assert (f"<tr><td>dB</td><td>&lt; {MINUS_SIGN}100</td><td>{MINUS_SIGN}47</td>"
                f"<td>&lt; {MINUS_SIGN}100</td></tr>") in html

    def test_it_says_whose_harmonics_they_are(self):
        html = build_spectrum_table_html(self.DIST, "Koren \N{MIDDLE DOT} DFT")
        assert html.index(t("report.Amp_spectrum_title")) < html.index(
            "Koren \N{MIDDLE DOT} DFT") < html.index("<table")

    def test_a_harmonic_nobody_computed_has_no_column(self):
        html = build_spectrum_table_html(self.DIST)
        assert "HD4" not in html and "HD6" not in html

    def test_a_single_harmonic_is_no_spectrum(self):
        assert build_spectrum_table_html({"hd2": 1.0}) == ""

    def test_no_harmonics_no_spectrum(self):
        assert build_spectrum_table_html({"thd": 5.0}) == ""

    def test_the_table_reaches_the_document(self, qapp, tmp_path):
        out = tmp_path / "spectrum.pdf"
        generate_amp_pdf_report(
            str(out), tube_type="EL84", header_lines=[], results_html="",
            images=[], spectrum_html=build_spectrum_table_html(self.DIST))
        doc = QPdfDocument()
        assert doc.load(str(out)) == QPdfDocument.Error.None_
        text = doc.getAllText(0).text()
        assert "HD5" in text and "0.0100" in text


class TestTheUnitsOfADocument:
    """The same in every language: the heading of the document had "Ub 250 V",
    and the results under it "Ua=248" with a Russian volt."""

    @pytest.fixture(scope="class")
    def stage(self) -> AnalysisResult:
        """With all it can have: windings, a screen resistor."""
        model, points = quick_pentode("EL84")
        engine = AmplifierEngine()
        engine.set_data(points, series_models={1: model}, series_model_parents={1: 0})
        return engine.analyze(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.2, ra_dc=0.2, ug1_bias=-7.3,
            half_swing=5.0, ul_tap=0.2, cathode_winding=0.05, screen_resistor=1.0,
            nfb_db=6.0, ug2_filter=250.0, series_id=0,
            sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]))

    @staticmethod
    def _results(stage: AnalysisResult) -> str:
        tab = AmplifierTab()
        try:
            return tab.format_results_html(stage)
        finally:
            tab.close()

    @pytest.mark.parametrize("locale", available_locales())
    def test_nothing_but_the_units_changes(self, qapp, stage: AnalysisResult, locale: str) -> None:
        with locale_override(locale):
            window = self._results(stage)
            document = in_the_units_of_a_document(window)
            others = {t(f"common.{key}"): unit for key, unit in _UNITS.items()
                      if t(f"common.{key}") != unit}
        for name in others:
            assert not re.search(rf"(?<![\w.])\d[\d.]*\)?\s*{name}(?!\w)", document), name
            assert f", {name}<" not in document
        # (a text whose units are these already is left to itself)
        assert (document != window) == bool(others)
        for text in (window, document):
            assert text.count("%") == window.count("%") and "THD" in text
        for name, unit in sorted(others.items(), key=lambda pair: -len(pair[0])):
            window = re.sub(rf"(?<=\d)(\)?\s*){name}(?!\w)", rf"\1{unit}", window)
            window = window.replace(f", {name}<", f", {unit}<")
        assert document == window

    def test_in_the_file_itself(self, qapp, tmp_path) -> None:
        (locale,) = [loc for loc in available_locales()
                     if translator_for(loc)("common.V") != "V"]
        path = tmp_path / "stage.pdf"
        with locale_override(locale):
            line = t("amp.q_point_line", ua="248", ia="45.3", ug1="-7.3", cls="A")
            generate_amp_pdf_report(
                str(path), tube_type="EL84", header_lines=[], results_html=line,
                images=[], verify_html=line)
        doc = QPdfDocument()
        assert doc.load(str(path)) == QPdfDocument.Error.None_
        text = doc.getAllText(0).text()
        assert len(re.findall(r"248\s*V", text)) == 2
        assert len(re.findall(r"45\.3\s*mA", text)) == 2


# Smallest plausible encoded size of _small_pixmap() inside the PDF: the
# picture is the only thing that differs between the two files, so dropping
# it collapses the difference to near zero.
_IMAGE_PAYLOAD_MIN_BYTES = 2000


def _small_pixmap() -> QPixmap:
    pm = QPixmap(400, 300)
    pm.fill()
    return pm


class TestGenerateAmpPdf:
    def test_golden_path_produces_valid_pdf(self, qapp, tmp_path):
        out = tmp_path / "amp.pdf"
        generate_amp_pdf_report(
            str(out), tube_type="EL84",
            header_lines=["Lamp ID: L1", "Circuit: se"],
            results_html="<b>THD=1.2%</b><br>Pout=2W",
            images=[("THD sweep", _small_pixmap())],
        )
        assert out.read_bytes().startswith(b"%PDF")
        doc = QPdfDocument()
        assert doc.load(str(out)) == QPdfDocument.Error.None_
        assert doc.pageCount() >= 1

    def test_image_actually_embedded(self, qapp, tmp_path):
        """A dropped addResource/img-tag mutation must shrink the file.

        Compared by the DIFFERENCE, not by a ratio of the totals: a PDF
        carries an embedded font subset whose size depends on whether the
        platform found any fonts at all, and a ratio turns that into a
        threshold the picture itself has to clear.
        """
        with_img = tmp_path / "with.pdf"
        without = tmp_path / "without.pdf"
        kwargs = dict(tube_type="EL84", header_lines=["h"],
                      results_html="x")
        generate_amp_pdf_report(str(with_img),
                                images=[("cap", _small_pixmap())], **kwargs)
        generate_amp_pdf_report(str(without), images=[], **kwargs)
        payload = with_img.stat().st_size - without.stat().st_size
        assert payload > _IMAGE_PAYLOAD_MIN_BYTES, payload

    def test_results_html_included(self, qapp, tmp_path):
        short = tmp_path / "short.pdf"
        long = tmp_path / "long.pdf"
        kwargs = dict(tube_type="EL84", header_lines=[], images=[])
        generate_amp_pdf_report(str(short), results_html="", **kwargs)
        generate_amp_pdf_report(
            str(long),
            results_html="THD line<br>" * 400, **kwargs)
        # 400 lines paginate: the body demonstrably reaches the document
        doc = QPdfDocument()
        assert doc.load(str(long)) == QPdfDocument.Error.None_
        assert doc.pageCount() > 1
        doc2 = QPdfDocument()
        assert doc2.load(str(short)) == QPdfDocument.Error.None_
        assert doc2.pageCount() == 1

    def test_missing_directory_raises_oserror(self, qapp, tmp_path):
        target = tmp_path / "nope" / "amp.pdf"
        with pytest.raises(OSError):
            generate_amp_pdf_report(str(target), tube_type="X",
                                    header_lines=[], results_html="",
                                    images=[])
        assert not target.exists()


class TestAmpSectionsDialogIntegration:
    def test_silent_path_uses_amp_defaults(self, qapp):
        cfg = AppConfig(report_ask=False,
                        report_sections="srk,plot_curves")  # scan CSV ignored
        opts = ask_report_options(
            None, {sid: "" for sid in AMP_SECTION_IDS}, cfg,
            dialog_cls=None, specs=AMP_REPORT_SECTIONS, session_key="amp")
        assert opts.sections == set(AMP_SECTION_IDS)

    def test_silent_path_clips_unavailable(self, qapp):
        cfg = AppConfig(report_ask=False)
        available = {sid: "" for sid in AMP_SECTION_IDS}
        available["amp_plot_pareto"] = "report.Na_no_pareto"
        opts = ask_report_options(
            None, available, cfg,
            dialog_cls=None, specs=AMP_REPORT_SECTIONS, session_key="amp")
        assert "amp_plot_pareto" not in opts.sections

    def test_session_keys_are_isolated(self, qapp):
        """Scan-session "don't ask" must not silence the amp dialog."""

        class _ScanFake:
            def __init__(self, parent, **kw):
                pass

            def exec(self):
                from PySide6.QtWidgets import QDialog
                return QDialog.DialogCode.Accepted

            def selected_sections(self):
                return {"srk"}

            def language(self):
                return "en"

            def dont_ask(self):
                return True  # silences the SCAN session only

        cfg = AppConfig()
        ask_report_options(None, {}, cfg, dialog_cls=_ScanFake,
                           session_key="scan")

        amp_dialog_opened = []

        class _AmpFake(_ScanFake):
            def __init__(self, parent, **kw):
                amp_dialog_opened.append(True)

            def dont_ask(self):
                return False

        ask_report_options(None, {}, cfg, dialog_cls=_AmpFake,
                           specs=AMP_REPORT_SECTIONS, session_key="amp")
        assert amp_dialog_opened, "amp dialog silenced by scan session"


class TestVerifyTableHtml:
    @staticmethod
    def _result(n_runs: int = 1, imd=None, warnings=(), **more):
        from lm19.ltspice_verify import VerifyResult, VerifyRun
        runs = [VerifyRun(half_swing=9.0 * (i + 1) / n_runs, thd_pct=10.0,
                          hd_pct={2: 1.0, 3: 2.0}, pout_fund_mw=1000.0,
                          ia_avg_ma=30.0, share=(i + 1) / n_runs)
                for i in range(n_runs)]
        # synthetic marker path — never touches the disk; the pin below
        # only checks that the workdir string REACHES the HTML table
        return VerifyResult(runs=runs, imd=imd, basis="LTspice/koren fit",
                            fit_rms_ma=0.42, warnings=list(warnings),
                            workdir=r"C:\verify\run42", **more)

    _REF = EngineFigures(
        basis="Engine: Measurements, Chebyshev", thd=8.0, hd2=1.1, hd3=1.9,
        pout_fund_mw=900.0, pout_is_fund=True, imd={"imd2": 3.0, "imd3": 0.5},
        sweep_amp=[{"half_swing": 4.5, "thd": 5.5}, {"half_swing": 9.0, "thd": 9.5}])

    def test_both_bases_labelled_and_delta_signed(self):
        from app.amp_report_pdf import build_verify_table_html
        html = build_verify_table_html(self._result(), self._REF)
        assert "Engine: Measurements, Chebyshev" in html
        assert "LTspice/koren fit" in html
        assert "+25 %" in html         # THD 10 vs 8 — sim above engine
        assert "+11 %" in html         # Pout 1000 vs 900
        assert "0.42" in html          # fit RMS honesty line
        assert r"C:\verify\run42" in html  # manual re-run path visible

    def test_a_document_names_the_folder_not_the_path(self):
        from app.amp_report_pdf import build_verify_table_html
        html = build_verify_table_html(self._result(), self._REF,
                                       show_path=False)
        assert t("report.Verify_workdir_line", path="run42") in html
        assert "C:" not in html and "verify\\" not in html

    @pytest.mark.parametrize("sim, ref, shown", [
        (10.0, 8.0, "+25 %"), (6.0, 8.0, "-25 %"),
        # a difference that rounds to nothing is nothing, not "-0 %"
        (7.99, 8.0, "+0 %"), (8.01, 8.0, "+0 %"),
        # a reference that prints as 0.00 is no reference
        (0.004, 0.0000013, NO_VALUE), (0.2, 0.004, NO_VALUE),
        (0.2, 0.0, NO_VALUE), (None, 8.0, NO_VALUE), (8.0, None, NO_VALUE),
        # the smallest reference that prints as 0.01 is one
        (0.02, 0.005, "+300 %"),
    ])
    def test_the_difference_is_read_against_what_is_printed(
            self, sim, ref, shown):
        from app.amp_report_pdf import _fmt_delta
        assert _fmt_delta(sim, ref) == shown

    def _stopped(self, runs: int, of: int = 4, **more) -> str:
        """The table of a check of ``of`` drives stopped after ``runs``."""
        from app.amp_report_pdf import build_verify_table_html
        from lm19.ltspice_verify import VERIFY_WARN_CANCELLED
        result = self._result(n_runs=of, warnings=[{"code": VERIFY_WARN_CANCELLED}],
                              model_type=MODEL_TYPE_KOREN, **more)
        del result.runs[runs:]
        for number, run in enumerate(result.runs, start=1):
            run.thd_pct = 7.0 + number / 100.0
        return build_verify_table_html(result, self._REF)

    @pytest.mark.parametrize("runs", [0, 1, 3])
    def test_a_check_stopped_before_the_stage_has_no_figures_of_it(
            self, runs):
        """The last run made — at three quarters of the drive — stood as the
        result of the stage: "-49 %" against figures of another drive."""
        html = self._stopped(runs)
        assert t("report.Verify_unfinished") in html
        assert t("report.Verify_col_delta") not in html and "HD2, %" not in html
        assert t("report.Verify_row_ia_mean") not in html
        # the runs made are what they are: THD at their own drives
        for number in range(1, 5):
            row = f"<td>{9.0 * number / 4:.2f}</td>"
            assert (row in html) is (number <= runs)
            assert (f"<td>7.0{number}</td>" in html) is (number <= runs)
        assert (t("report.Verify_sweep_title") in html) is (runs > 0)
        assert (source_label(MODEL_TYPE_KOREN) in html) is (runs > 0)

    def test_a_check_stopped_after_the_stage_keeps_its_figures(self):
        """Stopped in the two tones that follow: the stage was simulated."""
        html = self._stopped(4)
        assert t("report.Verify_col_delta") in html and "<td>7.04</td>" in html
        assert t("report.Verify_warn_check_stopped") in html
        assert t("report.Verify_unfinished") not in html

    def test_the_word_of_the_simulator_for_a_stop_is_not_shown(self):
        from lm19.ltspice_verify import VERIFY_WARN_CANCELLED
        for runs in (0, 2, 4):
            assert VERIFY_WARN_CANCELLED not in self._stopped(runs)

    def test_both_models_of_a_pair_of_two_are_named(self):
        """With whose data each was fitted to, how close, and the mean
        current of each tube."""
        from app.amp_report_pdf import build_verify_table_html
        from lm19.ltspice_verify import SimulatedTube
        result = self._result(model_type=MODEL_TYPE_KOREN, model_loaded=True,
                              data_label="A1 · lampA", tube_b=SimulatedTube(
                                  MODEL_TYPE_DEMPWOLF, data_label="B2 · lampB",
                                  fit_rms_ma=0.77))
        result.fit_rms_ma = None                # (the model of the analysis)
        result.runs[0].ia_avg_b_ma = 41.0
        html = build_verify_table_html(
            result, replace(self._REF, ia_mean=29.0, ia_mean_tube_b=40.0))
        of_a = t("report.Verify_model_loaded",
                 type=source_label(MODEL_TYPE_KOREN)) + " [A1 · lampA]"
        of_b = t("report.Verify_model_fresh",
                 type=source_label(MODEL_TYPE_DEMPWOLF)) + " [B2 · lampB]"
        assert t("report.Verify_two_models", a=of_a, b=of_b) in html
        assert t("report.Verify_fit_line_tube", tube="B", rms="0.77") in html
        assert t("report.Verify_fit_line_tube", tube="A", rms="0.42") not in html
        # (what the engine has of each beside it)
        for tube, of_the_engine, mean in (("A", "29.0", "30.0"), ("B", "40.0", "41.0")):
            name = t("report.Verify_row_ia_mean_tube", tube=tube)
            assert f"<td>{name}</td><td>{of_the_engine}</td><td>{mean}</td>" in html

    def test_a_harmonic_of_nothing_against_nothing_has_no_difference(self):
        """The pair's second harmonic: 0.00 % against 0.00 % used to
        read "+263052 %"."""
        from app.amp_report_pdf import build_verify_table_html
        from lm19.ltspice_verify import VerifyResult, VerifyRun
        run = VerifyRun(half_swing=9.0, thd_pct=1.2,
                        hd_pct={2: 0.0026, 3: 1.1}, pout_fund_mw=1000.0,
                        ia_avg_ma=None)
        ref = replace(self._REF, hd2=0.000001)
        html = build_verify_table_html(VerifyResult(runs=[run]), ref)
        row = next(part for part in html.split("<tr>") if "HD2" in part)
        assert row.count("0.00") == 2 and NO_VALUE in row
        assert "%</td></tr>" not in row.replace("HD2, %", "")

    def test_what_ltspice_simulated_is_said_in_words(self):
        from app.amp_report_pdf import build_verify_table_html
        from lm19.ltspice_verify import VERIFY_F0_HZ
        loaded = build_verify_table_html(self._result(
            model_type=MODEL_TYPE_KOREN, model_loaded=True,
            data_label="E1 pentode"), self._REF)
        fresh = build_verify_table_html(self._result(
            model_type=MODEL_TYPE_KOREN), self._REF)
        of_the_analysis = t(
            "report.Verify_col_ltspice", hz=f"{VERIFY_F0_HZ:g}",
            model=t("report.Verify_model_loaded",
                    type=source_label(MODEL_TYPE_KOREN)))
        a_fresh_fit = t(
            "report.Verify_col_ltspice", hz=f"{VERIFY_F0_HZ:g}",
            model=t("report.Verify_model_fresh",
                    type=source_label(MODEL_TYPE_KOREN)))
        assert of_the_analysis + " [E1 pentode]" in loaded
        assert a_fresh_fit in fresh and "[" not in fresh.split(
            a_fresh_fit)[1].split("</th>")[0]
        assert of_the_analysis != a_fresh_fit
        of_the_reference = build_verify_table_html(self._result(
            model_type=MODEL_TYPE_KOREN, model_loaded=True,
            reference_tube="KT88"), self._REF)
        assert of_the_analysis.replace("Koren", "Koren KT88") in of_the_reference
        # the raw line of the simulator is for the log, not the table
        assert "LTspice/koren fit" not in loaded

    def test_a_thd_of_the_second_harmonic_alone_is_marked(self):
        """A THD the engine read without its third harmonic is the second
        harmonic alone: the table marks it — at the stage and at each
        swing of the sweep whose row did not read it, and nowhere else."""
        from app.amp_report_pdf import build_verify_table_html
        mark = escape(t("amp.thd_hd2_only"))
        ref = replace(self._REF, hd3_not_read=True, sweep_amp=[
            {"half_swing": 4.5, "thd": 5.5, KEY_HD3_NOT_READ: True},
            {"half_swing": 9.0, "thd": 9.5, KEY_HD3_NOT_READ: False}])
        html = build_verify_table_html(self._result(n_runs=2), ref)
        assert f"8.00{mark}" in html
        assert f"5.50{mark}" in html
        assert f"9.50{mark}" not in html
        assert html.count(mark) == 2
        plain = build_verify_table_html(self._result(n_runs=2), self._REF)
        assert mark not in plain

    def test_a_result_that_names_no_model_keeps_its_own_line(self):
        from app.amp_report_pdf import build_verify_table_html
        assert "LTspice/koren fit" in build_verify_table_html(
            self._result(), self._REF)

    def test_sweep_table_pairs_engine_by_nearest_swing(self):
        from app.amp_report_pdf import build_verify_table_html
        html = build_verify_table_html(self._result(n_runs=2), self._REF)
        assert "4.50" in html and "5.50" in html   # engine THD @ 4.5 V
        assert "9.00" in html and "9.50" in html
        for key in ("report.Verify_th_swing", "report.Verify_th_engine",
                    "report.Verify_th_ltspice"):
            assert f"<th>{t(key)}</th>" in html

    def test_imd_block_carries_caveat(self):
        from app.amp_report_pdf import build_verify_table_html
        html = build_verify_table_html(
            self._result(imd={"imd2": 24.3, "imd3": 24.9}), self._REF)
        assert t("report.Verify_imd_line", imd2_engine="3.00",
                 imd2_ltspice="24.30", imd3_engine="0.50",
                 imd3_ltspice="24.90") in html
        assert t("report.Verify_imd_caveat") in html

    def test_imd2_has_the_digits_of_the_panel(self):
        """The panel gives IMD2 with two decimals; the comparison gave it
        one — "6.3 / 6.3 %" next to the 6.35 of the panel."""
        from app.amp_report_pdf import build_verify_table_html
        from app.amplifier_report import imd_line
        engine_imd = {"imd2": 6.349, "imd3": 0.512, "half_swing": 2.0}
        panel = " ".join(imd_line(engine_imd, None))
        html = build_verify_table_html(
            self._result(imd={"imd2": 6.352, "imd3": 0.498}),
            replace(self._REF, imd=engine_imd))
        assert f"{engine_imd['imd2']:.2f}" == "6.35" and "6.35" in panel
        assert t("report.Verify_imd_line", imd2_engine="6.35",
                 imd2_ltspice="6.35", imd3_engine="0.51",
                 imd3_ltspice="0.50") in html

    @pytest.mark.parametrize("ia_mean, engine, delta", [(25.0, "25.0", "+20 %"), (None, NO_VALUE, NO_VALUE)])
    def test_the_mean_current_stands_beside_that_of_the_engine(self, ia_mean, engine, delta):
        """... whose line goes through its point under the signal."""
        from app.amp_report_pdf import build_verify_table_html
        html = build_verify_table_html(self._result(), replace(self._REF, ia_mean=ia_mean))
        assert (f"<td>{t('report.Verify_row_ia_mean')}</td>"
                f"<td>{engine}</td><td>30.0</td><td>{delta}</td>") in html

    def test_warnings_visible_and_empty_result_empty(self):
        from app.amp_report_pdf import build_verify_table_html
        from lm19.ltspice_verify import VERIFY_WARN_CANCELLED, VerifyResult
        html = build_verify_table_html(
            self._result(warnings=[{"code": VERIFY_WARN_CANCELLED}]), None)
        assert warned(t(f"report.Verify_warn_{VERIFY_WARN_CANCELLED}")) in html
        assert build_verify_table_html(VerifyResult(), None) == ""

    @pytest.mark.parametrize("locale", available_locales())
    def test_every_word_of_the_table_is_in_the_language_of_the_report(
            self, locale):
        from app.amp_report_pdf import build_verify_table_html
        from i18n_setup import locale_override
        with locale_override(locale):
            html = build_verify_table_html(
                self._result(n_runs=2, imd={"imd2": 1.0, "imd3": 2.0},
                             model_type=MODEL_TYPE_KOREN), self._REF)
        assert "report." not in html and "%{" not in html
        for english in ("half-swing", "(engine)", "Ia avg"):
            assert english not in html


class TestOptimizerBlock:
    """A Pareto plot alone does not say what the optimizer was asked
    for, which points it offers and whether the stage of the report is
    one of them."""

    @staticmethod
    def _point(**changed):
        from lm19.optimizer import OptPoint
        values = dict(ub=250.0, ug2=250.0, ug1=-7.3, ra=5.2, thd=2.97,
                      hd2=2.5, hd3=1.2, pout_mw=877.0, pa_mw=11800.0,
                      ia_0=47.0, ua_0=245.0, amp_class="A",
                      max_swing=7.0, half_swing=6.5, pg2_mw=1330.0)
        values.update(changed)
        return OptPoint(**values)

    def _result(self):
        from lm19.optimizer import OptimizerResult
        best = self._point()
        front = [self._point(ra=3.9, thd=4.4, pout_mw=4300.0),
                 best,
                 self._point(ub=300.0, ra=7.0, thd=1.9, pout_mw=640.0,
                             ug2=0.0, half_swing=0.0, pg2_mw=0.0)]
        return OptimizerResult(pareto_front=front, best=best)

    @staticmethod
    def _asked(**changed):
        from lm19.optimizer import OPT_TARGET_MIN_THD, OptimizerConstraints
        values = dict(target=OPT_TARGET_MIN_THD, pa_max_w=12.0,
                      pout_min_w=0.5, thd_max_pct=5.0)
        values.update(changed)
        return OptimizerConstraints(**values)

    def _block(self, result=None, asked=None, at_the_best=False) -> str:
        return build_optimizer_html(result or self._result(),
                                    asked or self._asked(),
                                    at_the_best=at_the_best)

    @staticmethod
    def _rows(html: str):
        table = html.split("<table")[1]
        return [[cell.split("</t")[0] for cell in
                 row.replace("<th>", "<td>").split("<td>")[1:]]
                for row in table.split("<tr>")[1:]]

    def test_what_the_optimizer_was_asked_for(self):
        from lm19.optimizer import OPT_TARGET_MIN_THD
        html = self._block(self._result(),
                           self._asked(pg2_max_w=2.2, ua_max_v=300.0))
        assert (t("amp.opt_target") + ": "
                + t(f"amp.opt_{OPT_TARGET_MIN_THD}")) in html
        assert "Pa max 12 W" in html
        assert "Pg2 max 2.2 W" in html and "Ua max 300 V" in html
        assert f"{t('amp.opt_pout_min')} 0.5 W" in html
        assert f"{t('amp.opt_thd_max')} 5 %" in html

    @pytest.mark.parametrize("circuit, mode, told", [
        (CIRCUIT_PP, CLASS_A_POWER_ABSOLUTE, "20 W"), (CIRCUIT_PP, CLASS_A_POWER_PERCENT, "20 % of Pout"),
        (CIRCUIT_PP, CLASS_A_POWER_OFF, ""), (CIRCUIT_SE_XFMR, CLASS_A_POWER_ABSOLUTE, "")])
    def test_the_class_a_power_asked_of_a_pair_is_named(self, circuit, mode, told):
        html = self._block(self._result(), self._asked(
            circuit=circuit, class_a_power_mode=mode, class_a_power_value=20.0))
        label = t("amp.class_a_label")
        assert f"{label} {told}" in html if told else label not in html

    def test_of_a_pair_of_two_tubes_both_cards_are_named(self):
        html = self._block(self._result(), self._asked(
            pa_max_w=25.0, pa_max_b_w=12.0, pg2_max_w=8.0, pg2_max_b_w=8.0))
        assert "Pa max 25 / 12 W" in html and "Pg2 max 8 W" in html

    def test_a_limit_that_is_not_set_is_not_named(self):
        html = self._block(
            self._result(), self._asked(pout_min_w=0.0, thd_max_pct=0.0))
        assert "Pg2 max" not in html and "Ua max" not in html
        assert t("amp.opt_pout_min") not in html
        assert t("amp.opt_thd_max") not in html

    def test_the_best_point_first_then_the_front(self):
        rows = self._rows(self._block())
        assert rows[1] == [
            t("report.Amp_opt_best"), "250", "5.2", MINUS_SIGN + "7.3",
            "6.50", "250", "2.97", "877 mW", "11.8", "1.33", "A"]
        assert rows[2][:3] == ["", "250", "3.9"]
        assert rows[2][6:8] == ["4.40", "4.30 W"]
        # a point without a screen level and without a chosen drive
        assert rows[3][:6] == ["", "300", "7", MINUS_SIGN + "7.3",
                               NO_VALUE, NO_VALUE]
        assert rows[3][9] == NO_VALUE
        assert len(rows) == 4       # the best one is listed once

    def test_a_power_read_past_the_scan_is_marked(self):
        from lm19.label_formats import ESTIMATE_MARK
        result = self._result()
        measured = self._rows(self._block(result))[1][8:10]
        result.best = self._point(rest_beyond_scan_v=30.0)
        estimated = self._rows(self._block(result))[1][8:10]
        assert measured == ["11.8", "1.33"]
        assert estimated == [f"{ESTIMATE_MARK} {watts}" for watts in measured]

    def test_the_refined_point_is_the_best_when_there_is_one(self):
        result = self._result()
        result.refined = self._point(ra=5.4, thd=2.8)
        result.refined_pareto = [result.refined]
        rows = self._rows(self._block(result))
        assert rows[1][:3] == [t("report.Amp_opt_best"), "250", "5.4"]
        assert len(rows) == 2

    def test_a_long_front_is_cut_to_a_readable_table(self):
        from app.amp_report_pdf import _OPTIMIZER_ROWS
        result = self._result()
        result.pareto_front = [self._point(ra=1.0 + n)
                               for n in range(3 * _OPTIMIZER_ROWS)]
        rows = self._rows(self._block(result))
        assert len(rows) == 1 + _OPTIMIZER_ROWS

    @pytest.mark.parametrize("circuit, load", [
        (CIRCUIT_SE, "Ra"), (CIRCUIT_SE_XFMR, "Ra"), (CIRCUIT_PP, "Raa"),
        (CIRCUIT_CF, "Rl")])
    def test_the_load_is_named_as_the_circuit_of_the_run_has_it(
            self, circuit, load):
        """The load of a follower stood under the name of the anode load
        of a single tube."""
        head = self._rows(self._block(asked=self._asked(circuit=circuit)))[0]
        assert head[2] == f"{load}, kΩ"
        # ... and of a follower the power is that load's alone
        assert head[7] == ("Pout (Rl)" if circuit == CIRCUIT_CF else "Pout")

    def test_a_distortion_of_the_second_harmonic_alone_is_marked(self):
        """5-point reads no third one with no level between the bias and the
        ends of the swing: "THD 2.5 %" was HD2."""
        result = self._result()
        result.best = self._point(thd=2.5, hd3=None)
        assert self._rows(self._block(result))[1][6] == f"2.50{t('amp.thd_hd2_only')}"

    def test_every_circuit_has_its_load_named(self):
        assert {CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_PP, CIRCUIT_CF} == set(CIRCUITS)

    @pytest.mark.parametrize("at_the_best", [True, False])
    def test_the_report_says_whether_its_stage_is_the_best_point(
            self, at_the_best):
        html = self._block(at_the_best=at_the_best)
        assert (t("report.Amp_opt_applied") in html) is at_the_best
        assert (t("report.Amp_opt_not_applied") in html) is not at_the_best

    def test_no_result_no_block(self):
        from lm19.optimizer import OptimizerResult
        assert build_optimizer_html(None, self._asked(), at_the_best=False) == ""
        assert build_optimizer_html(OptimizerResult(), self._asked(),
                                    at_the_best=False) == ""

    def test_the_block_reaches_the_document_after_the_results(
            self, qapp, tmp_path, monkeypatch):
        import app.pdf_doc as pdf_doc
        sent = {}
        monkeypatch.setattr(
            pdf_doc, "print_html_pdf",
            lambda path, parts, images, footer=None: sent.update(
                parts=parts, footer=footer))
        generate_amp_pdf_report(
            str(tmp_path / "o.pdf"), tube_type="EL84 · E1 · pentode",
            header_lines=["a <header>"], results_html="RESULTS",
            images=[], verify_html="VERIFY", spectrum_html="SPECTRUM",
            optimizer_html="OPTIMIZER")
        blocks = [part for part in sent["parts"] if part.isupper()]
        assert blocks == ["RESULTS", "SPECTRUM", "VERIFY", "OPTIMIZER"]
        assert sent["parts"][0] == (
            "<h2>" + t("report.Amp_title", tube="EL84 · E1 · pentode")
            + "</h2>")
        assert "<p>a &lt;header&gt;</p>" in sent["parts"]
        # the footer every report carries
        assert f"v{APP_VERSION}" in sent["footer"](2)
        assert sent["footer"](2).count("p. 2") == 1


class TestTheNetlistTakesThePinsOfTheModel:
    """A scan of a pentode with its screen on the anode is fitted by a
    triode model of three pins: the netlist calls it with three."""

    @staticmethod
    def _sub(tmp_path, pins: str):
        path = tmp_path / "model.sub"
        path.write_text(f"* a model\n.SUBCKT EL84 {pins}\n.ENDS\n",
                        encoding="utf-8")
        return path

    @pytest.mark.parametrize("pins, count", [
        ("A G K", 3), ("A G K G2", 4), ("a g k g2 PARAMS: x=1", 4),
    ])
    def test_the_pins_are_counted_off_the_file(self, tmp_path, pins, count):
        from lm19.ltspice_verify import subckt_pin_count
        assert subckt_pin_count(self._sub(tmp_path, pins)) == count

    def test_a_file_without_a_subcircuit_is_an_error(self, tmp_path):
        from lm19.ltspice_verify import LtspiceVerifyError, subckt_pin_count
        path = tmp_path / "empty.sub"
        path.write_text("* nothing here\n", encoding="utf-8")
        with pytest.raises(LtspiceVerifyError):
            subckt_pin_count(path)

    def _run(self, monkeypatch, tmp_path, pins: str, topology: str):
        """Run a verification up to its netlist; what the netlist was
        asked for."""
        import lm19.ltspice_verify as verify
        import lm19.spice_export as spice_export

        def fit(path, tube_type, points, **kwargs):
            Path(path).write_text(
                f".SUBCKT EL84 {pins}\n.ENDS\n", encoding="utf-8")
            return object()

        class Netlist(Exception):
            pass

        asked = {}

        def netlist(circuit, **kwargs):
            asked.update(kwargs)
            raise Netlist()

        monkeypatch.setattr(verify, "ltspice_available", lambda exe: True)
        monkeypatch.setattr(spice_export, "fit_and_export_spice", fit)
        monkeypatch.setattr(verify, "build_verify_netlist", netlist)
        request = verify.VerifyRequest(
            circuit=CIRCUIT_SE, tube_type="EL84", topology=topology,
            points=[], ug2=250.0)
        try:
            verify.run_verification(request, workdir=str(tmp_path / "w"))
        except Netlist:
            pass
        return asked

    def test_a_tied_scan_with_a_triode_model_is_a_triode_netlist(
            self, monkeypatch, tmp_path):
        asked = self._run(monkeypatch, tmp_path, "A G K",
                          TOPOLOGY_TRIODE_CONNECTED)
        assert asked["pentode"] is False

    def test_a_triode_is_a_triode_netlist(self, monkeypatch, tmp_path):
        asked = self._run(monkeypatch, tmp_path, "A G K", TOPOLOGY_TRIODE)
        assert asked["pentode"] is False

    def test_a_pentode_is_a_pentode_netlist(self, monkeypatch, tmp_path):
        asked = self._run(monkeypatch, tmp_path, "A G K G2",
                          TOPOLOGY_PENTODE)
        assert asked["pentode"] is True

    def test_a_tied_scan_with_a_pentode_model_is_refused_in_words(
            self, monkeypatch, tmp_path):
        """Such a model describes the tube with its screen on the anode
        alone; a netlist would feed its screen from a fixed supply."""
        from lm19.ltspice_verify import LtspiceVerifyError
        with pytest.raises(LtspiceVerifyError, match="screen"):
            self._run(monkeypatch, tmp_path, "A G K G2",
                      TOPOLOGY_TRIODE_CONNECTED)

    def test_the_result_says_what_was_simulated_piece_by_piece(
            self, monkeypatch, tmp_path):
        import lm19.ltspice_verify as verify
        import lm19.spice_export as spice_export

        def fit(path, tube_type, points, **kwargs):
            Path(path).write_text(".SUBCKT EL84 A G K\n.ENDS\n",
                                  encoding="utf-8")
            return object()

        seen = {}

        def netlist(circuit, **kwargs):
            raise verify.LtspiceVerifyError("stop here")

        monkeypatch.setattr(verify, "ltspice_available", lambda exe: True)
        monkeypatch.setattr(spice_export, "fit_and_export_spice", fit)
        monkeypatch.setattr(spice_export, "export_spice_from_model",
                            lambda path, model, **kw: fit(path, "", []))
        monkeypatch.setattr(verify, "build_verify_netlist", netlist)
        real = verify.VerifyResult

        def result(**kwargs):
            seen["result"] = real(**kwargs)
            return seen["result"]

        monkeypatch.setattr(verify, "VerifyResult", result)

        class Model:
            model_type = MODEL_TYPE_DEMPWOLF

        for model, loaded, kind in ((None, False, MODEL_TYPE_KOREN),
                                    (Model(), True, MODEL_TYPE_DEMPWOLF)):
            request = verify.VerifyRequest(
                circuit=CIRCUIT_SE, tube_type="EL84",
                topology=TOPOLOGY_TRIODE, points=[], model=model,
                data_label="E1 triode")
            with pytest.raises(verify.LtspiceVerifyError):
                verify.run_verification(request,
                                        workdir=str(tmp_path / kind))
            assert seen["result"].model_type == kind
            assert seen["result"].model_loaded is loaded
            assert seen["result"].data_label == "E1 triode"
            assert seen["result"].reference_tube == ""
        # a model of the reference simulated as it is names its tube
        from lm19.tube_sim import load_model
        with pytest.raises(verify.LtspiceVerifyError):
            verify.run_verification(
                verify.VerifyRequest(circuit=CIRCUIT_SE, tube_type="KT88",
                                     topology=TOPOLOGY_TRIODE, points=[],
                                     model=load_model("KT88")),
                workdir=str(tmp_path / "reference"))
        assert seen["result"].reference_tube == "KT88"
