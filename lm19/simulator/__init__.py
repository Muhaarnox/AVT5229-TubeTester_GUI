"""Virtual tester: a simulated LM19 with a tube — or a resistor — in its socket."""
from __future__ import annotations

from lm19.simulator.faults import (
    COMM_FAULT_CRC,
    COMM_FAULT_NONE,
    COMM_FAULT_PORT_ERROR,
    COMM_FAULT_SILENCE,
    COMM_FAULT_TRUNCATE,
    COMM_FAULTS,
    FaultInjection,
)
from lm19.simulator.occupant import (
    RESISTOR_LAMP_ID,
    SocketOccupant,
    VirtualResistor,
)
from lm19.simulator.tube import (
    ANODE_FIRST,
    SPECIMEN_IDS,
    SPECIMEN_NOMINAL,
    SPECIMEN_UNBALANCED,
    SPECIMEN_WEAK,
    SPECIMEN_WORN,
    SpecimenSpec,
    UnknownTubeTypeError,
    VirtualTube,
    resolve_specimen,
    simulated_tube_types,
    standard_specimens,
)

__all__ = [
    "ANODE_FIRST",
    "COMM_FAULTS",
    "COMM_FAULT_CRC",
    "COMM_FAULT_NONE",
    "COMM_FAULT_PORT_ERROR",
    "COMM_FAULT_SILENCE",
    "COMM_FAULT_TRUNCATE",
    "FaultInjection",
    "RESISTOR_LAMP_ID",
    "SPECIMEN_IDS",
    "SPECIMEN_NOMINAL",
    "SPECIMEN_UNBALANCED",
    "SPECIMEN_WEAK",
    "SPECIMEN_WORN",
    "SocketOccupant",
    "SpecimenSpec",
    "UnknownTubeTypeError",
    "VirtualResistor",
    "VirtualTube",
    "resolve_specimen",
    "simulated_tube_types",
    "standard_specimens",
]
