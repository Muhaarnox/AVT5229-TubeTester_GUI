"""Constants of the virtual tester.

Two kinds, kept apart. Those of the *tube* describe what the project's models
have no notion of: a cathode with a finite emission, a heater, a specimen that
differs from the next one. Those of the *instrument* were measured on the
reference tester or stand in its firmware (``firmware.py`` holds the
arithmetic, this file how fast and how steadily its outputs move).

The instrument's documented limits are not here: they are read from
``config/device.json``, so the simulator cannot drift away from what the
application is configured for.
"""
from __future__ import annotations

# ── emission model ───────────────────────────────────────────────────────
# What an oxide cathode can give goes with the power of its heater, and a
# fresh one gives far more than its operating point draws: a large tube a few
# times, a small one, whose cathode idles at a milliampere, tens of times.
EMISSION_MA_PER_HEATER_W = 50.0
# ... though never less than this many times the current of the card
EMISSION_RESERVE_LEAST = 2.6
# What is left of it at wear = 1.0: not enough for the point of the card.
EMISSION_RESERVE_SPENT = 0.85
EMISSION_HEATER_EXP = 4.0         # emission ~ (Uh / Uh_nom) ** this

# The space-charge plateau is not flat: contact potential drifts with cathode
# temperature, so the current sags slightly as the heater is lowered. Measured
# on real tubes at about ten per cent down to 80 % heater, which is the slope
# the knee detector has to tell apart from a real emission knee.
PLATEAU_HEATER_SLOPE = 0.5        # relative dIa/d(Uh/Uh_nom) on the plateau

# Below this fraction of the nominal heater the cathode is not modelled at
# all: without a space-charge cloud the emission law above stops describing
# anything, and the application never sweeps that low either.
HEATER_DEAD_RATIO = 0.25
# The current of a heater against its voltage: tungsten grows in
# resistance as it warms, so the current follows the voltage by about
# this power (at 80 % of the voltage it is near 87 %).
HEATER_CURRENT_EXP = 0.6
# The cathode follows its heater with a lag, on the way up and down alike: a
# tube is not ready with its heater, and it still conducts when that is off.
CATHODE_LAG_S = 9.0
# The filament is the cathode of these: nothing stands between.
DIRECT_CATHODE_LAG_S = 1.0

# ── specimens ────────────────────────────────────────────────────────────
# A weak tube gives less current at the same bias; a worn one has lost
# emission reserve. Kept apart on purpose: low transconductance with an
# intact cathode and a spent cathode with normal transconductance are
# different faults, and the health test is expected to tell them apart.
SPECIMEN_WEAK_GM_SCALE = 0.78
SPECIMEN_WORN_WEAR = 0.80
SPECIMEN_WORN_GM_SCALE = 0.92

# Second section's transconductance relative to the first in a double tube.
# Two systems in one envelope are never matched to each other, and the anode
# number is carried through measurements, history and matching — with
# identical sections none of that logic is exercised.
SPECIMEN_ANODE_BALANCE = 0.94

# ── socket occupants that are not tubes ──────────────────────────────────
# The current pages of the calibration wizard are built around a resistor.
# It warms over minutes, not seconds: measured on the reference instrument,
# a 50 W unit dissipating 12.7 W drifted about 1.5 % over ten minutes, and
# roughly a quarter of that in the first half-minute.
RESISTOR_WARMUP_TAU_S = 240.0

# Relative rise of resistance per watt dissipated, from the same run. A
# scenario asks for it when it is studying the effect; the default is a
# resistor that does not drift, so a calibration run is reproducible.
RESISTOR_DRIFT_PER_W = 0.00093

# ── the supplies of the anode and the screen ─────────────────────────────
# The firmware moves the setpoint of either by a volt a round, both ways, and
# the output follows it down to zero. Cut off by a protection it is left to
# fall by itself: how fast was not measured, but faster than the setpoint is
# ever moved.
RAIL_V_PER_ROUND = 1.0
RAIL_FALLS_V_PER_S = 1000.0
# On the way up the output capacitor charges through the shunt the anode
# current is read on: so much on top of the current of the tube, and a tail
# that dies away over a few frames. On the way down it feeds the tube, and as
# much is missing, on either range: from 172 V to 153 at 9.84 kOhm the bench
# read 18.3 mA, 15.2 and 16.3, all of it on the upper one.
RAIL_CHARGING_MA = 7.1
RAIL_CHARGING_TAIL_MA = 0.3
RAIL_CHARGING_TAIL_TAU_S = 0.17

# ── the grid ─────────────────────────────────────────────────────────────
# Away from zero a charge pump drives it; toward zero nothing does, and it
# drifts off to the rail of its divider: a volt in a third of a second at
# −20 V and in half a second near zero.
GRID_PUMP_V_PER_S = 100.0
GRID_DISCHARGE_TAU_S = 2.7
GRID_DISCHARGE_TO_V = 4.5
# Near zero the last stroke of the pump takes it past where it was told, and
# it drifts back: by this much at zero, by nothing from so many volts on.
GRID_PUMPED_PAST_V = 0.31
GRID_NOT_PUMPED_PAST_FROM_V = 4.5
# Where it comes to rest, in steps of the converter below the threshold the
# firmware compares it with: the grid stands a little more negative than it
# was told, by one step from −5 V down and by more on the way to zero.
GRID_BELOW_STEPS = 1.0
GRID_BELOW_STEPS_AT_ZERO = 1.6
GRID_BELOW_STEADY_FROM_V = 5.0

# ── the heater ───────────────────────────────────────────────────────────
# One step of its pulse width a frame, up or down.
HEATER_V_PER_STEP = 0.0606
# With no tube in the socket: what the ammeter of a calibration stands behind.
AMMETER_LOAD_OHM = 7.0

# ── readings ─────────────────────────────────────────────────────────────
# Where the steps of the converter stand against its even ruler, in steps, on
# the reference tester: up to the voltage named the lean on the right. The
# reading drops the fraction of a volt, so this is what decides whether a
# round voltage comes back as itself or as a volt less.
ANODE_LEAN = ((95.0, 0.1), (155.0, -0.25), (205.0, 0.1), (265.0, -0.1),
              (float("inf"), 0.1))
# How much of a step it wanders from frame to frame.
ANODE_LEAN_WANDERS = 0.05

# Spread of the currents from frame to frame: that of the tester itself, which
# is what is seen of a resistor, and that of a tube on top of it.
NOISE_CURRENT_MA = 0.004
TUBE_NOISE_IA = 0.0016
TUBE_NOISE_IG2 = 0.0007
NOISE_SEED = 20261115

# ── the limiter of the anode supply ──────────────────────────────────────
# The relay of the ranges switches its shunt as well.
LIMITER_20MA_RANGE_MA = 30.0
LIMITER_200MA_RANGE_MA = 300.0

# What a short circuit in the socket is taken to be.
SHORT_CIRCUIT_OHM = 100.0

# ── the overheat ─────────────────────────────────────────────────────────
# Nothing here grows warm; told to be too hot, it is so for this long.
OVERHEAT_LASTS_S = 30.0

# ── how finely time is taken ─────────────────────────────────────────────
# While an output moves the tube is asked for its current every so many
# rounds; standing still it is asked once.
ROUNDS_BETWEEN_LOOKS = 8
