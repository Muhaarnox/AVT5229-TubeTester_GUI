"""The channels of the calibration as the tester is told of them and asked: their
names on the wire, how a value is written there and read, and what goes with it."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

from lm19.calibration import (
    CHANNEL_IA,
    CHANNEL_IG2,
    CHANNEL_IH,
    CHANNEL_UA,
    CHANNEL_UG1,
    CHANNEL_UG2,
    CHANNEL_UH,
    IA_RANGE_CHANNEL,
)
from lm19.constants import IA_RANGE_200MA, IA_RANGE_20MA
from lm19.protocol import (
    PARAM_IA,
    PARAM_IG2,
    PARAM_IH,
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    PARAM_UH,
    decode_ia,
    decode_ig2,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ih,
    encode_ug1,
    encode_uh,
)

# The name of a channel on the wire, and what a reading of it means.
DECODE: Dict[str, Tuple[str, Callable[[int], float]]] = {
    CHANNEL_UA: (PARAM_UA, float),
    CHANNEL_UG1: (PARAM_UG1, decode_ug1),
    CHANNEL_UG2: (PARAM_UG2, float),
    CHANNEL_UH: (PARAM_UH, decode_uh),
    CHANNEL_IH: (PARAM_IH, decode_ih),
    CHANNEL_IA: (PARAM_IA, decode_ia),
    CHANNEL_IG2: (PARAM_IG2, decode_ig2),
}
# What a value of a channel that can be set is sent as.
ENCODE: Dict[str, Callable[[float], int]] = {
    CHANNEL_UA: lambda v: int(round(v)),
    CHANNEL_UG1: encode_ug1,
    CHANNEL_UG2: lambda v: int(round(v)),
    CHANNEL_UH: encode_uh,
    CHANNEL_IH: encode_ih,
}

# Heater setpoints are NOT mutually exclusive on the firmware's UART path:
# unlike the internal lamp-template paths, `!Uh=` does not zero `ihset`
# (and vice versa), and the stabilization loop then runs BOTH `if(uhset>0)`
# and `if(ihset>0)` blocks against the same PWM variable — they fight for
# the heater. Calibrating one heater channel must therefore raw-zero the
# other first, and safe-reset both on close.
HEATER_COMPLEMENT = {CHANNEL_UH: CHANNEL_IH, CHANNEL_IH: CHANNEL_UH}

# Firmware range flag → i18n label, and the flag each Ia slot is fitted on
IA_RANGE_LABEL_KEYS = {IA_RANGE_20MA: "cal.Ia_range_20",
                       IA_RANGE_200MA: "cal.Ia_range_200"}
EXPECTED_RANGE = {ch: rg for rg, ch in IA_RANGE_CHANNEL.items()}


def read_as(channel: str) -> str:
    """The name a channel is read by: both ranges of Ia are Ia."""
    return channel.replace("_low", "").replace("_high", "")


def step_of(channel: str) -> float:
    """What one unit of the wire is worth in a reading of this channel."""
    decode = DECODE[read_as(channel)][1]
    return abs(decode(1) - decode(0))
