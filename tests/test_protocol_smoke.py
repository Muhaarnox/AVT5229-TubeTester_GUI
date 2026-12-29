"""Smoke tests for protocol response parsing."""


import pytest

from lm19.protocol import (
    BadReply,
    LM19Serial,
    ParamValue,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ih,
    encode_ug1,
    encode_uh,
)

pytestmark = [pytest.mark.smoke_protocol]


@pytest.mark.smoke
def test_protocol_frame_parse_smoke(monkeypatch):
    client = LM19Serial("COM_FAKE")

    monkeypatch.setattr(client, "_read_until_semicolon", lambda timeout=1.0: "\r\nUa=123;")
    pv = client._read_param_response(within_s=1.0)
    assert pv.name == "Ua"
    assert pv.value == 123

    monkeypatch.setattr(client, "_read_until_semicolon", lambda timeout=1.0: "bad_response;")
    with pytest.raises(ValueError):
        client._read_param_response(within_s=1.0)


@pytest.mark.smoke
def test_reopen_survives_serialexception_on_close(monkeypatch):
    """reopen() must not raise NameError when ser.close() throws
    SerialException — that is exactly the USB-reconnect path it exists for."""
    import serial

    client = LM19Serial("COM_FAKE")

    class _DeadSer:
        def close(self):
            raise serial.SerialException("device disconnected")

    client.ser = _DeadSer()
    opened = {"v": False}

    def _fake_open():
        opened["v"] = True
        client.ser = object()

    monkeypatch.setattr(client, "open", _fake_open)

    client.reopen()  # previously raised NameError: SerialException not imported

    assert opened["v"] is True


@pytest.mark.smoke
def test_protocol_encode_decode_roundtrip_smoke():
    ug1 = -2.06
    uh = 6.3
    ih = 0.78

    assert abs(decode_ug1(encode_ug1(ug1)) - ug1) < 0.01
    assert abs(decode_uh(encode_uh(uh)) - uh) < 0.01
    assert abs(decode_ih(encode_ih(ih)) - ih) < 0.01


# ── get_param retry on name mismatch ─────────────────────────────────


class TestGetParamRetry:
    """get_param retries once after flushing when UART returns wrong param name."""

    def _make_client(self, monkeypatch):
        client = LM19Serial("COM_FAKE")
        monkeypatch.setattr(client, "flush_input", lambda: None)
        monkeypatch.setattr(client, "_write", lambda cmd: None)
        return client

    def test_retry_succeeds_on_name_mismatch(self, monkeypatch):
        """First response has garbage prefix ('0Ua'), retry returns correct name."""
        client = self._make_client(monkeypatch)
        responses = iter([
            ParamValue(name="0Ua", value=250),
            ParamValue(name="Ua", value=250),
        ])
        monkeypatch.setattr(client, "_read_param_response", lambda _s: next(responses))
        result = client.get_param("Ua", real=True)
        assert result == 250

    def test_raises_after_retry_still_mismatched(self, monkeypatch):
        """Both responses have wrong name: an answer that makes no sense."""
        client = self._make_client(monkeypatch)
        responses = iter([
            ParamValue(name="0Ua", value=250),
            ParamValue(name="0Ua", value=250),
        ])
        monkeypatch.setattr(client, "_read_param_response", lambda _s: next(responses))
        with pytest.raises(BadReply, match="Unexpected param 0Ua"):
            client.get_param("Ua", real=True)

    def test_no_retry_when_name_matches(self, monkeypatch):
        """Normal response — no retry, single call to _read_param_response."""
        client = self._make_client(monkeypatch)
        call_count = [0]
        def read_once(_within_s):
            call_count[0] += 1
            return ParamValue(name="Ua", value=200)
        monkeypatch.setattr(client, "_read_param_response", read_once)
        result = client.get_param("Ua")
        assert result == 200
        assert call_count[0] == 1


class _Line:
    """A port with a tester behind it that answers each question with the
    setpoint it holds; what came ``late`` is in the input already."""

    is_open = True

    def __init__(self, late: bytes = b"") -> None:
        self.waiting = bytearray(late)
        self.asked: list = []
        self.holds = {b"Ua": 0, b"Ug2": 180}

    def write(self, data: bytes) -> None:
        self.asked.append(data)
        name = data.strip(b"?:;")
        self.waiting += b"%s=%d;" % (name, self.holds[name])

    def read(self, count: int = 1) -> bytes:
        out = bytes(self.waiting[:count])
        del self.waiting[:count]
        return out

    def reset_input_buffer(self) -> None:
        self.waiting.clear()


class TestTheSetpointTheTesterHolds:
    """Whether a voltage is on the leads is judged by this answer."""

    @staticmethod
    def _client(late: bytes = b""):
        client = LM19Serial("COM_FAKE", read_param_timeout=0.05)
        client.ser = _Line(late)
        return client, client.ser

    def test_it_is_the_setpoint_that_is_asked_for(self):
        client, line = self._client()
        assert client.ask_setpoint("Ug2") == 180
        assert line.asked == [b"?Ug2;"]

    @pytest.mark.parametrize("late", (b"Ua=250;", b"Ua=250;Ua=250;", b"a=25"))
    def test_an_answer_that_came_late_is_not_taken_for_it(self, late):
        """One that came twice leaves every next question with the answer to
        the one before: 250 V that are gone, or 0 V that are 250."""
        client, _line = self._client(late)
        assert client.ask_setpoint("Ua") == 0
        # (... nor by a plain question: what is in the input is the answer to
        # none of them)
        client, _line = self._client(late)
        assert client.get_param("Ua") == 0

    def test_nobody_asks_in_between(self):
        """The input is emptied and the question put under one lock: the
        answer of another thread would be thrown away, or taken."""
        client, line = self._client()
        held = []
        empty = line.reset_input_buffer
        line.reset_input_buffer = lambda: (
            held.append(client.lock.locked()), empty())
        client.ask_setpoint("Ua")
        assert held == [True] and not client.lock.locked()

    def test_silence_is_no_setpoint(self):
        client, line = self._client()
        line.write = lambda data: None
        with pytest.raises(ValueError, match="Invalid response"):
            client.ask_setpoint("Ua")
