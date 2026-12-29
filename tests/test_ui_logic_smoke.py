"""Smoke tests for UI-adjacent logic paths."""

import json
import logging
import logging.handlers
from pathlib import Path
from typing import Iterator, List

import pytest

from app.main import _setup_logging
from lm19 import amp_engine, amp_summaries
from lm19.tube_sim import PENTODE_PRESETS, load_model
from tests._fixtures import calls_of

pytestmark = [pytest.mark.smoke_ui, pytest.mark.usefixtures("qapp")]


@pytest.fixture
def bare_root_logger() -> Iterator[logging.Logger]:
    """The root logger without the handlers of the test run, given back
    as it was: the setup under test adds its own."""
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    root.handlers = []
    yield root
    for handler in root.handlers:
        handler.close()
    root.handlers = old_handlers
    root.setLevel(old_level)


def _config_naming(tmp_path: Path, log_file: str) -> Path:
    cfg_path = tmp_path / "app.json"
    cfg_path.write_text(json.dumps({
        "log_level": "INFO",
        "log_file": log_file,
        "log_file_level": "WARNING",
    }), encoding="utf-8")
    return cfg_path


@pytest.mark.smoke
def test_the_log_file_of_the_config_is_written(monkeypatch, tmp_path,
                                               bare_root_logger):
    """Lines at the level of the file reach it, lines below it do not."""
    import app.main as app_main

    log_file = tmp_path / "smoke.log"
    monkeypatch.setattr(app_main, "_cfg_path",
                        _config_naming(tmp_path, str(log_file)))
    _setup_logging()

    logger = logging.getLogger("lm19.smoke")
    logger.warning("a line for the file")
    logger.info("a line below the level of the file")
    for handler in bare_root_logger.handlers:
        handler.flush()
    text = log_file.read_text(encoding="utf-8")
    assert "a line for the file" in text
    assert "a line below the level of the file" not in text


@pytest.mark.smoke
def test_a_relative_log_file_lives_beside_the_program(monkeypatch, tmp_path,
                                                      bare_root_logger):
    """A relative name is read from the folder of the program -- proved
    without writing there: the file handler is a stand-in."""
    import app.main as app_main

    opened: List[Path] = []

    class _StandIn(logging.Handler):
        def __init__(self, filename: str, *args: object,
                     **kwargs: object) -> None:
            super().__init__()
            opened.append(Path(filename))

        def emit(self, record: logging.LogRecord) -> None:
            pass

    monkeypatch.setattr(logging.handlers, "RotatingFileHandler", _StandIn)
    monkeypatch.setattr(app_main, "_cfg_path",
                        _config_naming(tmp_path, "smoke.log"))
    # the suite runs from the folder of the program: elsewhere, a name read
    # from the working folder is told apart from one read from the program
    monkeypatch.chdir(tmp_path)
    _setup_logging()

    program = Path(app_main.__file__).resolve().parent.parent
    assert opened == [program / "smoke.log"]
    assert not (program / "smoke.log").exists()


@pytest.mark.smoke
def test_the_stage_is_read_off_the_curves_of_the_screen_chosen(monkeypatch):
    """... not off those of every screen the tube was measured at."""
    points = load_model("EL84").generate_scan(PENTODE_PRESETS["EL84_multi_ug2"])
    assert len({p["ug2"] for p in points}) > 1
    engine = amp_engine.AmplifierEngine()
    engine.set_data(points, is_triode=False)
    calls = calls_of(monkeypatch, amp_summaries, "compute_stage_params")
    engine.analyze(amp_engine.AmpParams(
        ub=250.0, ra=5.0, ug1_bias=-7.0, half_swing=3.0, ug2_filter=250.0))
    assert calls and {p["ug2"] for call in calls for p in call["points"]} == {250.0}
