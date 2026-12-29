"""Protocol layer for firmware 1.16.Y.9+: the Ia read carries its range flag
(``?:Ia;`` + ``?Rg;`` as one locked transaction) and the LCD dump is read
until the device goes quiet (73 characters, not a fixed 62).
"""

from __future__ import annotations

import threading
import time
from typing import List

import pytest

from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA
from lm19.protocol import (
    LCD_DUMP_LEN,
    LM19Serial,
    ParamValue,
    decode_ia_range,
)


class _CountingLock:
    """Context-manager lock that counts acquisitions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.enters = 0

    def __enter__(self):
        self._lock.acquire()
        self.enters += 1
        return self

    def __exit__(self, *exc):
        self._lock.release()
        return False

    def locked(self) -> bool:
        return self._lock.locked()


def _scripted_client(monkeypatch, replies: List[ParamValue]):
    """Client whose writes are recorded and whose replies come from a script."""
    client = LM19Serial("COM_FAKE")
    writes: List[str] = []
    it = iter(replies)
    monkeypatch.setattr(client, "_write", lambda cmd: writes.append(cmd))
    monkeypatch.setattr(client, "_read_param_response", lambda _s: next(it))
    monkeypatch.setattr(client, "flush_input", lambda: None)
    return client, writes


class TestDecodeIaRange:
    @pytest.mark.parametrize("raw,flag", [(0, IA_RANGE_20MA), (1, IA_RANGE_200MA)])
    def test_valid_flags_pass_through(self, raw, flag):
        assert decode_ia_range(raw) == flag

    @pytest.mark.parametrize("raw", [2, -1, 10, 200])
    def test_anything_else_is_a_data_error(self, raw):
        with pytest.raises(ValueError):
            decode_ia_range(raw)


class TestGetIaReal:
    def test_queries_ia_then_rg_and_returns_both(self, monkeypatch):
        client, writes = _scripted_client(monkeypatch, [
            ParamValue("Ia", 1234), ParamValue("Rg", 1)])
        assert client.get_ia_real() == (1234, IA_RANGE_200MA)
        # order matters: ?Rg; describes the LAST Ia value sent
        assert writes == ["?:Ia;", "?Rg;"]

    def test_range_flag_of_the_20ma_range(self, monkeypatch):
        client, _ = _scripted_client(monkeypatch, [
            ParamValue("Ia", 57), ParamValue("Rg", 0)])
        assert client.get_ia_real() == (57, IA_RANGE_20MA)

    def test_corrupt_range_reply_raises(self, monkeypatch):
        client, _ = _scripted_client(monkeypatch, [
            ParamValue("Ia", 57), ParamValue("Rg", 7)])
        with pytest.raises(ValueError):
            client.get_ia_real()

    def test_wrong_parameter_in_reply_raises(self, monkeypatch):
        # a stray reply in place of Rg must not be taken as a range
        client, _ = _scripted_client(monkeypatch, [
            ParamValue("Ia", 57), ParamValue("Er", 0), ParamValue("Er", 0)])
        with pytest.raises(ValueError):
            client.get_ia_real()

    def test_both_queries_run_under_one_lock_acquisition(self, monkeypatch):
        """Another thread's ``?:Ia;`` between the two queries would make the
        range describe the wrong reading — the pair is one transaction."""
        client, writes = _scripted_client(monkeypatch, [
            ParamValue("Ia", 1), ParamValue("Rg", 0)])
        lock = _CountingLock()
        client.lock = lock
        held: List[bool] = []
        orig_write = client._write
        monkeypatch.setattr(client, "_write",
                            lambda cmd: (held.append(lock.locked()), orig_write(cmd)))
        client.get_ia_real()
        assert writes == ["?:Ia;", "?Rg;"]
        assert held == [True, True]
        assert lock.enters == 1, "two get_param calls would acquire twice"

    def test_concurrent_query_waits_for_the_whole_pair(self, monkeypatch):
        """A second thread issuing a query while get_ia_real is in flight is
        served after ``?Rg;``, never between ``?:Ia;`` and ``?Rg;``."""
        client = LM19Serial("COM_FAKE")
        writes: List[str] = []
        started = threading.Event()
        other_done = threading.Event()

        replies = {"?:Ia;": ParamValue("Ia", 5), "?Rg;": ParamValue("Rg", 0),
                   "?Er;": ParamValue("Er", 0)}

        def _write(cmd: str) -> None:
            writes.append(cmd)
            if cmd == "?:Ia;":
                started.set()
                time.sleep(0.15)   # give the other thread time to try

        def _read(_within_s: float) -> ParamValue:
            return replies[writes[-1]]

        monkeypatch.setattr(client, "_write", _write)
        monkeypatch.setattr(client, "_read_param_response", _read)
        monkeypatch.setattr(client, "flush_input", lambda: None)

        def other() -> None:
            started.wait(2.0)
            client.get_param("Er")
            other_done.set()

        th = threading.Thread(target=other)
        th.start()
        assert client.get_ia_real() == (5, IA_RANGE_20MA)
        assert other_done.wait(2.0)
        th.join(2.0)
        assert writes == ["?:Ia;", "?Rg;", "?Er;"]


class _FakeSer:
    """Minimal serial stand-in: ``read(1)`` hands out scripted bytes, then
    returns nothing (the port timeout) forever."""

    is_open = True

    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def read(self, n: int = 1) -> bytes:
        if not self._data:
            time.sleep(0.005)
            return b""
        out = bytes(self._data[:n])
        del self._data[:n]
        return out


class TestReadLcdCopy:
    BODY = ("06  6N6P              Ua=100V  Ia=  5.07mA Ug2=  0V Ig2= 0.00mA "
            "Ug1= -0.00V Uh= 0.0V Ih=0.00A")[:LCD_DUMP_LEN]

    def test_returns_the_whole_dump_line(self):
        assert len(self.BODY) == LCD_DUMP_LEN
        client = LM19Serial("COM_FAKE")
        client.ser = _FakeSer(b"\r\n" + self.BODY.encode("ascii"))
        assert client.read_lcd_copy(timeout=1.0) == self.BODY

    def test_does_not_stop_at_62_characters(self):
        """The firmware sends 11 NUL separators as two spaces each — 73
        characters; a fixed 62 left the tail in the input buffer, to be
        mistaken for the next parameter reply."""
        client = LM19Serial("COM_FAKE")
        ser = _FakeSer(b"\r\n" + self.BODY.encode("ascii"))
        client.ser = ser
        text = client.read_lcd_copy(timeout=1.0)
        assert len(text) == LCD_DUMP_LEN
        assert ser.read(1) == b"", "nothing may be left behind in the port"

    def test_shorter_line_is_returned_as_is(self):
        client = LM19Serial("COM_FAKE")
        client.ser = _FakeSer(b"\r\nshort line")
        assert client.read_lcd_copy(timeout=1.0) == "short line"

    def test_silent_device_gives_empty_string_after_timeout(self):
        client = LM19Serial("COM_FAKE")
        client.ser = _FakeSer(b"")
        t0 = time.monotonic()
        assert client.read_lcd_copy(timeout=0.1) == ""
        assert time.monotonic() - t0 < 1.0

    def test_closed_port_raises(self):
        client = LM19Serial("COM_FAKE")
        with pytest.raises(RuntimeError):
            client.read_lcd_copy(timeout=0.1)
