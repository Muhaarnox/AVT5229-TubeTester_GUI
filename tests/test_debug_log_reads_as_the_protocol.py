"""The debug log of the protocol reads every value at the scale the
program reads it: by the decoders of the protocol itself. Its own table
read Ug1 in tenths of a volt while the protocol carries hundredths —
"2400 -> -240.00 V" for the closing bias of −24 V."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from lm19 import protocol
from lm19.protocol import (
    _decode_param_value,
    decode_ia,
    decode_ig2,
    decode_ih,
    decode_ug1,
    decode_uh,
)

from lm19.simulator.session import SimulatorSession
from tests._sim_rig import quick_link, warm_up

# raw values of the protocol that read differently at a wrong scale
RAW_VALUES = (2400, 206, 63, 76, 12)


@pytest.mark.parametrize("raw", RAW_VALUES)
@pytest.mark.parametrize("name, decoder, digits, unit", [
    ("Ug1", decode_ug1, 2, "V"), ("Uh", decode_uh, 2, "V"),
    ("Ih", decode_ih, 3, "A"), ("Ig2", decode_ig2, 2, "mA"), ("Ia", decode_ia, 2, "mA")])
def test_a_value_reads_as_the_protocol_reads_it(
        name: str, decoder: Callable[[int], float], digits: int, unit: str,
        raw: int) -> None:
    assert _decode_param_value(name, raw) == (
        f"{raw} -> {decoder(raw):.{digits}f} {unit}")


@pytest.mark.parametrize("name, raw, read", [
    ("Ua", 250, "250 -> 250 V"), ("Ug2", 200, "200 -> 200 V"), ("An", 2, "2 -> 2")])
def test_a_value_that_goes_as_it_is_reads_so(name: str, raw: int, read: str) -> None:
    assert _decode_param_value(name, raw) == read


def test_the_closing_bias_reads_minus_24_volts() -> None:
    assert _decode_param_value("Ug1", 2400) == "2400 -> -24.00 V"


def test_a_snapshot_reads_in_volts_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The one reading most measurements are made of stood there as the wire
    carries it: "ug1=2400, uh=63"."""
    log = tmp_path / "params.log"
    monkeypatch.setattr(protocol, "_debug_params_file", None)
    monkeypatch.setattr(protocol, "_debug_params_enabled", False)
    protocol.setup_param_debug(True, str(log))
    session = SimulatorSession()
    session.insert("EL84")
    link = quick_link(session)
    warm_up(session)
    snapshot = link.get_snapshot()
    line, = [one for one in log.read_text(encoding="utf-8").splitlines() if "SNAPSHOT" in one]
    for name, value in (("Ug1", f"{decode_ug1(snapshot.ug1):.2f} V"), ("Uh", f"{decode_uh(snapshot.uh):.2f} V"),
                        ("Ih", f"{decode_ih(snapshot.ih):.3f} A"), ("Ia", f"{decode_ia(snapshot.ia):.2f} mA"),
                        ("Ig2", f"{decode_ig2(snapshot.ig2):.2f} mA")):
        assert f"{name}={getattr(snapshot, name.lower())} -> {value}" in line
    assert f"Er={snapshot.er}" in line


def test_a_name_without_a_decoder_stays_raw() -> None:
    assert _decode_param_value("Xx", 5) == "5"
