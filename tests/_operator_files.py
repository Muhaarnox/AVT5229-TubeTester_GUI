"""The files of the operator, out of the reach of every test.

The calibration of the tester on the bench, the look of the plots saved as
the default, the measurements, the Health records and the references made of
them. A test that read them would pass or fail with whatever they hold; one
that wrote them would change how the tester sets its voltages, or mix made-up
tubes with the real ones.

The functions that say where those files are give way to the ones below when
the configuration of the tests is imported -- before a test module takes them
by name, before a fixture of any scope is made. What they say moves with the
test that runs: each is given a folder of its own, made when something is
saved there.
"""
from __future__ import annotations

from pathlib import Path

from lm19 import app_config, health_measurements, health_refs, measurements
from lm19.calibration import CalibrationData

# the functions of the program, for the tests that are about them
REAL_CALIBRATION_PATH = app_config.calibration_path
REAL_VIEW_CONFIG_PATH = app_config.view_config_path

STORES = (measurements, health_measurements, health_refs)

# Where a look would go before any test runs: nothing is there, and nothing
# is made there.
NO_TEST_YET = Path(__file__).resolve().parent / "no_test_runs_yet"
_folder = NO_TEST_YET
# One calibration of defaults, written once per process.
_defaults = b""


def move_to(folder: Path) -> None:
    """From now on the files of the operator are in *folder*."""
    global _folder
    _folder = folder


def folder() -> Path:
    """Where the files of the operator are for the test that runs."""
    return _folder


def calibration_path() -> Path:
    """The first look there finds a calibration of defaults: the program
    would warn of a missing one, and every window would carry it."""
    global _defaults
    path = _folder / "calibration.json"
    if _folder != NO_TEST_YET and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not _defaults:
            CalibrationData().save(path)
            _defaults = path.read_bytes()
        path.write_bytes(_defaults)
    return path


def view_config_path() -> Path:
    return _folder / "view.json"


def install() -> None:
    """Put these in the place of the functions of the program."""
    app_config.calibration_path = calibration_path
    app_config.view_config_path = view_config_path
    for store in STORES:
        store._root = folder
