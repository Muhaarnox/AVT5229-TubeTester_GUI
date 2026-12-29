"""How many workers a parallel test run starts on this machine.

One per physical core, less one kept for the person at the machine: a
run must leave it responsive. The second hardware thread of a core is
not counted -- the two share one core's arithmetic, and the suite is
arithmetic. Where the physical cores cannot be counted, the logical
processors stand in for them.
"""
from __future__ import annotations

import ctypes
import os
import struct
from typing import Optional

# ── module local constants ──
# LOGICAL_PROCESSOR_RELATIONSHIP.RelationProcessorCore, see
# "GetLogicalProcessorInformationEx function" of the Windows API reference.
_RELATION_PROCESSOR_CORE = 0
# Every SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX record starts with two
# DWORDs: its relationship and its own size in bytes.
_RECORD_HEAD = struct.Struct("<II")
CORES_KEPT_FOR_THE_USER = 1
MIN_WORKERS = 1


def physical_cores() -> Optional[int]:
    """Physical cores of this machine; ``None`` where they cannot be
    counted."""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel32.GetLogicalProcessorInformationEx
    query.argtypes = [ctypes.c_int, ctypes.c_void_p,
                      ctypes.POINTER(wintypes.DWORD)]
    query.restype = wintypes.BOOL
    size = wintypes.DWORD(0)
    # The first call only reports the size the answer needs.
    query(_RELATION_PROCESSOR_CORE, None, ctypes.byref(size))
    if not size.value:
        return None
    buffer = ctypes.create_string_buffer(size.value)
    if not query(_RELATION_PROCESSOR_CORE, buffer, ctypes.byref(size)):
        return None
    cores = 0
    offset = 0
    while offset + _RECORD_HEAD.size <= size.value:
        relationship, length = _RECORD_HEAD.unpack_from(buffer, offset)
        if not length:
            break
        if relationship == _RELATION_PROCESSOR_CORE:
            cores += 1
        offset += length
    return cores or None


def worker_count(physical: Optional[int], logical: Optional[int]) -> int:
    """Workers for a machine with ``physical`` cores and ``logical``
    processors, either of them ``None`` when unknown."""
    cores = physical or logical or MIN_WORKERS
    return max(MIN_WORKERS, cores - CORES_KEPT_FOR_THE_USER)
