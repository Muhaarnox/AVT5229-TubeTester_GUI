"""Application version — constant, window title, PDF footers.

``t()`` leaves an unfilled ``%{version}`` in the output when a call site
forgets the kwarg, so the template alone proves nothing: every consumer
is pinned at its own call site (the version must appear in the produced
text, and no raw placeholder may survive).

Pins:
- APP_VERSION shape and single-source-of-truth (the literal lives in
  exactly one module);
- window title renders the version;
- all three PDF documents (scan report, matched-tubes certificate,
  amplifier report) render it in their footer.
"""

import re
from pathlib import Path



from lm19.version import APP_VERSION

# a page whose footer is asked for: not the first one
PAGE = 3

_ROOT = Path(__file__).resolve().parents[1]


# Source trees scanned by the single-source ratchet (tests may name the
# version freely; production code must import it).
_SOURCE_DIRS = ("app", "lm19", "tools")


class TestVersionConstant:

    def test_version_is_dotted_numeric(self):
        assert re.fullmatch(r"\d+\.\d+\.\d+", APP_VERSION), APP_VERSION

    def test_version_literal_declared_once(self):
        """The version string must not be duplicated anywhere else —
        a second copy silently goes stale on the next release bump."""
        owner = _ROOT / "lm19" / "version.py"
        offenders = []
        for sub in _SOURCE_DIRS:
            for path in (_ROOT / sub).rglob("*.py"):
                if path == owner:
                    continue
                if f'"{APP_VERSION}"' in path.read_text(encoding="utf-8"):
                    offenders.append(str(path.relative_to(_ROOT)))
        assert not offenders, (
            f"APP_VERSION literal {APP_VERSION!r} duplicated in: {offenders}")


class TestWindowTitle:

    def test_title_shows_version(self, window):

        title = window.windowTitle()
        assert APP_VERSION in title, title
        assert "%{" not in title, title


class TestPdfFooters:
    """One pin per PDF producer: a forgotten ``version=`` kwarg at any of
    the three call sites leaves ``%{version}`` in that document only."""

    def test_scan_report_footer(self, qapp, tmp_path, monkeypatch):
        import app.report as report_mod

        rendered: list = []
        real_translator = report_mod.translator_for

        def _spy_translator(locale: str):
            inner = real_translator(locale)

            def _tr(key: str, **kwargs) -> str:
                text = inner(key, **kwargs)
                if key == "report.Footer":
                    rendered.append(text)
                return text

            return _tr

        monkeypatch.setattr(report_mod, "translator_for", _spy_translator)
        report_mod.generate_pdf_report(
            str(tmp_path / "report.pdf"), "EL84", "L1",
            points=[{"ua": 250.0, "ug1": -7.0, "ia": 48.0}],
        )
        assert rendered, "footer never rendered"
        for text in rendered:
            assert APP_VERSION in text, text
            assert "%{" not in text, text

    def test_certificate_footer(self, qapp, tmp_path, monkeypatch):
        import app.pdf_doc as pdf_doc
        from app.match_certificate import generate_certificate_pdf

        captured: dict = {}
        monkeypatch.setattr(
            pdf_doc, "print_html_pdf",
            lambda path, fragments, images, footer=None: captured.update(
                tail=footer(PAGE)))
        generate_certificate_pdf(str(tmp_path / "cert.pdf"),
                                 fragments=["<p>body</p>"])
        assert APP_VERSION in captured["tail"], captured
        assert "%{" not in captured["tail"], captured
        # the footer of a page carries the number of that page
        assert f"p. {PAGE}" in captured["tail"], captured

    def test_amp_report_footer(self, qapp, tmp_path, monkeypatch):
        import app.pdf_doc as pdf_doc
        from app.amp_report_pdf import generate_amp_pdf_report

        captured: dict = {}
        monkeypatch.setattr(
            pdf_doc, "print_html_pdf",
            lambda path, fragments, images, footer=None: captured.update(
                tail=footer(PAGE)))
        generate_amp_pdf_report(str(tmp_path / "amp.pdf"), tube_type="EL84",
                                header_lines=["line"], results_html="<p>x</p>",
                                images=[])
        assert APP_VERSION in captured["tail"], captured
        assert "%{" not in captured["tail"], captured
        assert f"p. {PAGE}" in captured["tail"], captured
