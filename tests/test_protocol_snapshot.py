"""The measured-value snapshot of firmware 1.16.Y.12: ``?:Ms;`` answers with
every measured value of one frame, closed by a CRC-8 that the client checks.
"""

from __future__ import annotations

import logging
import time
from typing import List

import pytest

from lm19.constants import IA_RANGE_20MA, IA_RANGE_200MA
from lm19.protocol import (
    SNAPSHOT_FIELDS,
    SNAPSHOT_QUERY,
    LM19Serial,
    Snapshot,
    crc8,
    decode_snapshot,
    parse_snapshot,
)

# Distinct, non-trivial values: a field read from the wrong position is visible.
VALUES = {"Ua": 250, "Ug2": 180, "Uh": 63, "Ih": 76, "Ug1": 1200, "Ia": 1234, "Ig2": 12, "Rg": 1, "Er": 0}


def _reply(values: dict, *, crc: int | None = None) -> str:
    body = "Ms=" + ",".join(f"{k}={v}" for k, v in values.items())
    return f"{body}*{(crc8(body.encode('ascii')) if crc is None else crc):02X};"


class _FakeSer:
    """``read(1)`` hands out what has come, then returns nothing (the port
    timeout). Each question has the next of the *answers* come after it, as
    a tester answers; ``waiting`` lay in the input before the first."""

    is_open = True

    def __init__(self, answers: List[bytes], waiting: bytes = b"") -> None:
        self._data = bytearray(waiting)
        self._answers = list(answers)

    def write(self, _data: bytes) -> None:
        if self._answers:
            self._data += self._answers.pop(0)

    def read(self, n: int = 1) -> bytes:
        if not self._data:
            time.sleep(0.002)
            return b""
        out = bytes(self._data[:n])
        del self._data[:n]
        return out


def _client(*answers: str, waiting: str = ""):
    client = LM19Serial("COM_FAKE", read_param_timeout=0.05)
    client.ser = _FakeSer([a.encode("ascii") for a in answers], waiting.encode("ascii"))
    writes: List[str] = []
    flushes: List[int] = []
    client._write = lambda cmd: (writes.append(cmd),        # type: ignore[method-assign]
                                 client.ser.write(cmd.encode("ascii")))
    client.flush_input = lambda: flushes.append(1)          # type: ignore[method-assign]
    return client, writes, flushes


class TestCrc8:
    def test_check_value(self):
        assert crc8(b"123456789") == 0xF4

    def test_single_bit_flip_changes_the_crc(self):
        body = _reply(VALUES).split("*")[0].encode("ascii")
        ref = crc8(body)
        for k in range(len(body)):
            for bit in range(8):
                damaged = bytearray(body)
                damaged[k] ^= 1 << bit
                assert crc8(bytes(damaged)) != ref, (k, bit)

    def test_lost_byte_changes_the_crc(self):
        body = _reply(VALUES).split("*")[0].encode("ascii")
        ref = crc8(body)
        for k in range(len(body)):
            assert crc8(body[:k] + body[k + 1:]) != ref, k


class TestParseSnapshot:
    def test_fields_land_on_their_attributes(self):
        snap = parse_snapshot(_reply(VALUES))
        assert snap == Snapshot(ua=250, ug2=180, uh=63, ih=76, ug1=1200, ia=1234, ig2=12,
                                ia_range=IA_RANGE_200MA, er=0)

    def test_range_flag_is_decoded(self):
        assert parse_snapshot(_reply({**VALUES, "Rg": 0})).ia_range == IA_RANGE_20MA
        with pytest.raises(ValueError):
            parse_snapshot(_reply({**VALUES, "Rg": 2}))

    def test_line_break_before_the_reply_is_tolerated(self):
        assert parse_snapshot("\r\n" + _reply(VALUES)).ia == 1234

    def test_lower_case_crc_digits_are_accepted(self):
        text = _reply(VALUES)
        head, tail = text.split("*")
        assert parse_snapshot(head + "*" + tail.lower()).ia == 1234

    def test_crc_mismatch_is_rejected(self):
        good = _reply(VALUES)
        damaged = good.replace("Ia=1234", "Ia=1634")      # one bit of one digit
        with pytest.raises(ValueError, match="CRC"):
            parse_snapshot(damaged)

    def test_missing_field_is_rejected_even_with_a_valid_crc(self):
        values = {k: v for k, v in VALUES.items() if k != "Ig2"}
        with pytest.raises(ValueError, match=r"missing \['Ig2'\]"):
            parse_snapshot(_reply(values))

    def test_repeated_field_is_rejected_even_with_a_valid_crc(self):
        good = _reply(VALUES)
        body = good[:good.index("*")].replace("Ig2=12", "Ig2=12,Ig2=12")
        with pytest.raises(ValueError, match=r"repeated \['Ig2'\]"):
            parse_snapshot(body + "*" + f"{crc8(body.encode('ascii')):02X};")

    def test_fields_are_taken_by_name_whatever_their_order(self):
        """The names are on the wire so that the order is the firmware's
        choice: a reply with the fields shuffled parses to the same values."""
        shuffled = dict(reversed(list(VALUES.items())))
        assert parse_snapshot(_reply(shuffled)) == parse_snapshot(_reply(VALUES))

    def test_unknown_extra_field_is_ignored(self):
        """A field a newer firmware adds does not make the reply unusable."""
        with_extra = {**VALUES, "Te": 37}
        assert parse_snapshot(_reply(with_extra)) == parse_snapshot(_reply(VALUES))

    def test_field_set_is_the_documented_one(self):
        assert set(SNAPSHOT_FIELDS) == {"Ua", "Ug2", "Uh", "Ih", "Ug1", "Ia", "Ig2", "Rg", "Er"}


class TestDecodeSnapshot:
    """``decode_snapshot`` gives each field the decode its single reply gets,
    keyed like a measurement point; the distinct values make a field read
    from a neighbour's slot visible."""

    SNAP = Snapshot(ua=250, ug2=180, uh=63, ih=76, ug1=1200, ia=1234, ig2=12,
                    ia_range=IA_RANGE_200MA, er=5)

    def test_every_field_decodes_like_its_single_reply(self):
        v = decode_snapshot(self.SNAP)
        assert v == {"ua": 250.0, "ug2": 180.0, "uh": 6.3, "ih": 0.76, "ug1": -12.0,
                     "ia": 12.34, "ig2": 0.12, "ia_range": IA_RANGE_200MA, "er": 5}

    def test_range_and_error_pass_through_untouched(self):
        v = decode_snapshot(Snapshot(ua=0, ug2=0, uh=0, ih=0, ug1=0, ia=0, ig2=0,
                                     ia_range=IA_RANGE_20MA, er=9))
        assert (v["ia_range"], v["er"]) == (IA_RANGE_20MA, 9)
        assert isinstance(v["ia_range"], int) and isinstance(v["er"], int)

    @pytest.mark.parametrize("raw", ["", "Ua=250;", "Ms=Ua=250*5A;x", "Ms=*00"])
    def test_other_replies_are_rejected(self, raw):
        with pytest.raises(ValueError):
            parse_snapshot(raw)


class TestGetSnapshot:
    def test_sends_the_query_and_returns_the_values(self):
        client, writes, flushes = _client(_reply(VALUES))
        snap = client.get_snapshot()
        # (the input is emptied before the question: nothing in it answers it)
        assert writes == [SNAPSHOT_QUERY] and flushes == [1]
        assert (snap.ua, snap.ia, snap.ia_range) == (250, 1234, IA_RANGE_200MA)

    def test_damaged_reply_is_retried_once(self, caplog):
        good = _reply(VALUES)
        damaged = good.replace("Ua=250", "Ua=258")
        client, writes, flushes = _client(damaged, good)
        with caplog.at_level(logging.WARNING, logger="lm19.protocol"):
            snap = client.get_snapshot()
        assert snap.ua == 250
        # (before each question, and after what was still coming of the first)
        assert writes == [SNAPSHOT_QUERY, SNAPSHOT_QUERY] and flushes == [1, 1, 1]
        assert any("CRC" in r.getMessage() for r in caplog.records)

    def test_two_damaged_replies_raise(self):
        damaged = _reply(VALUES).replace("Ua=250", "Ua=258")
        client, writes, _ = _client(damaged, damaged)
        with pytest.raises(ValueError, match="CRC"):
            client.get_snapshot()
        assert writes == [SNAPSHOT_QUERY, SNAPSHOT_QUERY]

    def test_silent_device_raises_after_the_retry(self):
        client, writes, _ = _client()
        with pytest.raises(ValueError):
            client.get_snapshot()
        assert writes == [SNAPSHOT_QUERY, SNAPSHOT_QUERY]

    def test_foreign_reply_in_the_buffer_is_skipped_by_the_retry(self):
        """... and the answer that came behind it with it: asked again, the
        retry read that one as its own."""
        stale = _reply(dict(VALUES, Ia=992))
        client, writes, flushes = _client(stale, _reply(VALUES), waiting="Ia=992;")
        assert client.get_snapshot().ia == 1234
        assert writes == [SNAPSHOT_QUERY, SNAPSHOT_QUERY] and flushes == [1, 1, 1]

    def test_transaction_holds_the_lock(self):
        client, writes, _ = _client(_reply(VALUES))
        seen: List[bool] = []
        client._write = lambda cmd: (seen.append(client.lock.locked()), writes.append(cmd),   # type: ignore[method-assign]
                                     client.ser.write(cmd.encode("ascii")))
        client.get_snapshot()
        assert seen == [True]
