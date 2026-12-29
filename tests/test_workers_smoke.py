"""Smoke tests for worker happy/error paths with mocks."""


import pytest

from app import workers
from lm19.config import LampConfig, LampRange
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET, resolve_reference
from lm19.protocol import Snapshot
from lm19.calibration import CalibrationData
from lm19.scan import ScanRange, ScanSettings
from tests._fake_device import IaRangeByValue
from lm19.constants import (
    TOPOLOGY_PENTODE,
    VERDICT_GOOD,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
)
from tests._health_rig import FakeClient, health_config

pytestmark = [pytest.mark.smoke_workers, pytest.mark.usefixtures("no_waiting")]

# a streak of failed polls of the live readings, told once
_FAILED_POLLS = 3


class _FakeClient(IaRangeByValue):
    def __init__(self, fail_on_get: bool = False):
        self.fail_on_get = fail_on_get
        self.set_calls = []

    def get_param(self, name, real=False):
        if self.fail_on_get:
            raise TimeoutError("mock timeout")
        values = {"Ua": 120, "Ug1": 250, "Ug2": 100, "Uh": 63, "Ih": 80, "Ia": 10, "Ig2": 5}
        return values.get(name, 0)

    def set_param(self, name, value):
        self.set_calls.append((name, value))

    def is_open(self):
        return True


@pytest.mark.smoke
def test_scan_worker_happy_path_with_mock_protocol(monkeypatch):
    emitted_progress = []
    emitted_finished = []

    def _fake_run_scan(client, settings, progress, stop, on_comm_error=None):
        progress({"idx": 1, "total": 1})
        assert stop() is False
        return [{"ua": 100.0, "ug1": -2.0, "ug2": 100.0, "ia": 1.0, "ig2": 0.0, "uh": 6.3, "ih": 0.3}]

    monkeypatch.setattr(workers, "run_scan", _fake_run_scan)

    settings = ScanSettings(
        ua=ScanRange(100, 100, 10),
        ug1=ScanRange(-2, -2, 1),
        ug2=ScanRange(100, 100, 10),
        uh=6.3,
        ih=0.3,
        calibration=CalibrationData(),
    )
    worker = workers.ScanWorker(_FakeClient(), settings)
    worker.progress.connect(lambda payload: emitted_progress.append(payload))
    worker.finished_result.connect(lambda payload: emitted_finished.append(payload))

    worker._execute()

    assert len(emitted_progress) == 1
    assert len(emitted_finished) == 1
    assert emitted_finished[0][0]["ua"] == 100.0


@pytest.mark.smoke
def test_the_scan_hears_the_stop_of_its_worker(monkeypatch):
    """The stop the scan is given is the worker's own: asked of the
    worker, it reaches the scan under way."""
    heard = []

    def _fake_run_scan(client, settings, progress, stop, on_comm_error=None):
        heard.append(stop())
        worker.stop()
        heard.append(stop())
        return []

    monkeypatch.setattr(workers, "run_scan", _fake_run_scan)
    settings = ScanSettings(
        ua=ScanRange(100, 100, 10),
        ug1=ScanRange(-2, -2, 1),
        ug2=ScanRange(100, 100, 10),
        uh=6.3,
        ih=0.3,
        calibration=CalibrationData(),
    )
    worker = workers.ScanWorker(_FakeClient(), settings)
    worker._execute()
    assert heard == [False, True]


@pytest.mark.smoke
def test_checkcom_worker_timeout_or_device_error_handled_gracefully():
    errors = []
    worker = workers.CheckComWorker(_FakeClient(fail_on_get=True))
    worker.failed.connect(lambda msg: errors.append(msg))

    # run() wraps _execute() and emits failed on exception.
    worker.run()

    assert errors
    assert "timeout" in errors[0].lower()


@pytest.mark.smoke
def test_param_poller_emits_snapshot_smoke():
    updates = []
    worker = workers.ParamPoller(_FakeClient(), interval_ms=0)
    worker.updated.connect(lambda payload: (updates.append(payload), worker.stop()))

    worker._execute()

    assert len(updates) == 1
    assert {"ua", "ug1", "ug2", "uh", "ih", "ia", "ia_range", "ig2", "an"}.issubset(updates[0].keys())


@pytest.mark.smoke
def test_param_poller_reads_the_frame_snapshot_plus_the_lamp_number():
    """Every measured value of the payload comes from one get_snapshot()
    (Ia with the flag of that very frame); the single reads answer with
    other numbers, and only the lamp number is still a single query."""
    client = _FakeClient()
    client.get_snapshot = lambda: Snapshot(ua=120, ug2=100, uh=63, ih=80, ug1=250,
                                           ia=1600, ig2=5, ia_range=1, er=0)
    client.get_ia_real = lambda: (999, 0)
    calls = []

    def spy_get(name, real=False):
        calls.append(name)
        return 7 if name == "An" else 999

    client.get_param = spy_get
    updates = []
    worker = workers.ParamPoller(client, interval_ms=0)
    worker.updated.connect(lambda payload: (updates.append(payload), worker.stop()))
    worker._execute()
    assert updates[0] == {"ua": 120, "ug1": 250, "ug2": 100, "uh": 63, "ih": 80,
                          "ia": 1600, "ia_range": 1, "ig2": 5, "an": 7, "er": 0}
    assert calls == ["An"]


@pytest.mark.smoke
def test_preheat_worker_ramp_and_finish_smoke():
    from lm19.simulator.session import SimulatorSession
    from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase

    finished = []
    progress = []
    client = _FakeClient()
    worker = workers.PreheatWorker(client, target_uh=6.3, target_ih=0.0, warmup_s=1)
    worker.warmed.connect(lambda: finished.append(True))
    worker.progress.connect(lambda uh, ih, remaining: progress.append((uh, ih, remaining)))

    # The ramp and the warm-up wait through ``_interruptible_sleep``: on the
    # simulated clock they cost no wall time.
    with virtual_timebase(SimulatorSession(), settle_scale=FAST_SETTLE_SCALE):
        worker._execute()

    assert finished
    assert progress
    # Ramp path writes Uh multiple times before final emit.
    assert sum(1 for name, _ in client.set_calls if name == "Uh") >= 2


# ── HealthWorker ─────────────────────────────────────────────────────


# the reference mode that compares a tube with its catalogue values
_CATALOGUE_REFERENCE = "datasheet"


def _health_lamp():
    return LampConfig(
        tube_type="EL84", socket="B", anodes=1, warmup_s=120,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-7.3,
        ua=250.0, ia=48.0, ug2=250.0, ig2=5.5,
        s=11.0, r=40.0, k=19.0,
        ranges={"ua": LampRange(0, 250, 10), "ug1": LampRange(-20, 0, 1),
                "ug2": LampRange(0, 250, 10)},
        limits={},
    )


@pytest.mark.smoke
def test_health_worker_happy_path():
    emitted_progress = []
    emitted_finished = []

    # the reference the window hands the worker: without one a run has
    # nothing to be scored against, and no index
    lamp = _health_lamp()
    reference = resolve_reference(_CATALOGUE_REFERENCE, lamp.tube_type,
                                  "L1", None, lamp)
    worker = workers.HealthWorker(
        client=FakeClient(),
        lamp=lamp,
        app_config=health_config(health_emission_enabled_default=False),
        calibration=CalibrationData(),
        lamp_id="L1",
        name="smoke",
        reference_mode=_CATALOGUE_REFERENCE,
        reference=reference,
        emission_enabled=False,
        measurement_plan={"srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 3}},
        warmup_s=60,
    )
    worker.progress.connect(lambda payload: emitted_progress.append(payload))
    worker.finished_result.connect(lambda payload: emitted_finished.append(payload))

    worker._execute()

    assert len(emitted_finished) == 1
    m = emitted_finished[0]
    assert m["tube_type"] == "EL84"
    assert m["lamp_id"] == "L1"
    assert isinstance(m["health"]["index"], float)
    assert m["health"]["verdict"] in {VERDICT_STRONG, VERDICT_GOOD, VERDICT_WEAK, VERDICT_REPLACE}
    assert isinstance(m.get("srk", {}).get("s"), (int, float))
    assert len(emitted_progress) > 0


@pytest.mark.smoke
def test_health_worker_error_emits_failed():
    errors = []
    worker = workers.HealthWorker(
        client=_FakeClient(fail_on_get=True),
        lamp=_health_lamp(),
        app_config=health_config(health_emission_enabled_default=False),
        calibration=CalibrationData(),
        lamp_id="L1",
        name="fail",
        reference_mode=REFERENCE_SOURCE_DATASHEET,
        reference=None,
        emission_enabled=False,
        measurement_plan={"srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 3}},
        warmup_s=60,
    )
    worker.failed.connect(lambda msg: errors.append(msg))

    worker.run()

    assert errors
    assert len(errors) == 1


@pytest.mark.smoke
def test_param_poller_failed_once_per_streak():
    """A persistent comm error must emit `failed` ONCE per failure
    streak, not every 800 ms (the old code flashed the COM-error status/LED
    for the whole outage), and recover cleanly on the next good read."""
    polls = {"n": 0}

    class _FlakyClient(_FakeClient):
        def get_snapshot(self):
            polls["n"] += 1
            if polls["n"] <= _FAILED_POLLS:     # a streak of polls fails...
                raise TimeoutError("mock timeout")
            return super().get_snapshot()

    worker = workers.ParamPoller(_FlakyClient(), interval_ms=0)
    failed, updated = [], []
    worker.failed.connect(failed.append)
    worker.updated.connect(
        lambda payload: (updated.append(payload), worker.stop()))

    worker._execute()

    assert polls["n"] == _FAILED_POLLS + 1     # ...then a poll reads
    assert len(updated) == 1          # recovered
    assert len(failed) == 1, f"failed emitted {len(failed)} times for one streak"


@pytest.mark.smoke
def test_param_poller_programming_error_propagates():
    """AttributeError (refactor regression) must NOT be swallowed
    into the failed-spam path — it propagates to BaseWorker.run."""
    class _BrokenAttrClient(_FakeClient):
        def get_param(self, name, real=False):
            raise AttributeError("api drift")

    worker = workers.ParamPoller(_BrokenAttrClient(), interval_ms=0)
    with pytest.raises(AttributeError):
        worker._execute()
