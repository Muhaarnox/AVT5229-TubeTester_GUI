"""Shared constants used across multiple lm19 modules.

Collect magic numbers here to avoid duplication and make tuning easier.
"""


from __future__ import annotations

# ── Floating-point tolerances ────────────────────────────────────────
EPS = 1e-9
EPS_COARSE = 1e-6
# An exponent overflows past 709: its argument is held to this, in the models
# of the tubes and in the files they are exported to (``MIN(..., 700)``) alike.
# A lower one would bend the characteristics: at 50 the slope of a tube with a
# large C/mu or kp/mu goes flat towards zero bias, in the model and not in the
# file.
EXP_ARGUMENT_MAX = 700.0

# ── Hardware scale ───────────────────────────────────────────────────
IA_HW_SCALE = 0.01  # firmware raw Ia integer → mA
# A plate resistance read off two neighbouring readings is the anode-
# voltage step over the current step, and the current comes in counts
# of IA_HW_SCALE. A step of a count or two is the quantisation of the
# reading, not the slope of the tube: one count over a 10 V step reads
# as 1 MOhm whatever the tube does. With more counts than this the slope
# is known to about a fifth; with fewer the cell carries no value.
SLOPE_MIN_CURRENT_COUNTS = 5
# A curve that carries this many counts of current (a milliamp) and whose step
# cannot be read is flat there — the plateau of a pentode — and not close to
# its cut-off, where the slope runs anything but evenly from level to level.
FLAT_CURVE_MIN_COUNTS = 100
# Files written before the firmware gave hundredths of a milliamp on its
# upper current range hold the readings of that range in TENTHS: a count
# there is ten times coarser. The range begins at the full scale of the
# lower one.
IA_COARSE_FROM_MA = 20.0
IA_COARSE_SCALE = 0.1

# ── Anode-current hardware range (`?Rg;` reply, firmware 1.16.Y.9+) ──
# The firmware reports which of its two current ranges the last Ia value
# was measured on; the READ calibration is per range (ia_low / ia_high).
IA_RANGE_20MA = 0
IA_RANGE_200MA = 1
IA_RANGES = frozenset({IA_RANGE_20MA, IA_RANGE_200MA})

# Name of the built-in simulated instrument, offered next to the real serial
# ports. One port, because there is one virtual tester; which tube sits in
# its socket is chosen in the simulator panel, not by picking another port.
SIMULATED_PORT = "SIM"

# ── Cluster thresholds for nominal grouping ──────────────────────────
UG1_CLUSTER_THR = 0.3   # V
# Readings of one grid setpoint differ by the noise of the reading — a
# few hundredths of a volt; the steps of a scan are tenths and more.
GRID_LEVEL_SPREAD_V = 0.05
# The grid of a tester stands so far from the bias it was told, and is read
# there, with nothing wrong: a scan takes it for settled within 0.1 V, and the
# tester's own is 0.03 to 0.08 V more negative than told, always.
GRID_STANDS_WITHIN_V = 0.12
# The most a screen voltage is said to be of an imported file, V.
IMPORT_SCREEN_MAX_V = 400.0
UG2_CLUSTER_THR = 2.0   # V
UA_CLUSTER_THR = 2.0    # V

# ── Zone tolerances ─────────────────────────────────────────────────
UG2_ZONE_TOLERANCE = 5.0    # V — max |Ug2 - zone.ug2| for point to be in zone
UG2_ZONE_DEFAULT = 0.0      # V — default Ug2 in Zone (no screen grid)
MIN_UG1_SPREAD = 0.1        # V — min Ug1 range to compute S
MIN_UA_SPREAD = 2.0         # V — min Ua range to compute R

# ── Rounding precision (ndigits for round()) ─────────────────────────
UA_ROUND = 1
UG1_ROUND = 2
UG2_ROUND = 2

# ── Domain defaults ──────────────────────────────────────────────────
DEFAULT_UB_V = 250.0    # typical plate / supply voltage
DEFAULT_UG2_V = 250.0   # typical screen grid voltage for pentodes

# -- Topologies / ug2_mode (contract vocabulary) ---------------------
# topology: "triode" | "pentode" (models, measurements, fitters);
# ug2_mode: "triode" | "triode_connected" | "pentode" (scan mode) —
# shares values with topology, TRIODE_CONNECTED is legal only there.
TOPOLOGY_TRIODE = "triode"
TOPOLOGY_PENTODE = "pentode"
TOPOLOGY_TRIODE_CONNECTED = "triode_connected"
TOPOLOGIES = frozenset({TOPOLOGY_TRIODE, TOPOLOGY_PENTODE})
UG2_MODES = frozenset({TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
                       TOPOLOGY_PENTODE})
# A screen reading at or below this is not a screen voltage: the channel
# of a tube that has no screen (or whose screen was left at zero) reads
# its own offset and a quantum of the converter there.
MIN_VALID_UG2_V = 5.0
# A screen "on the anode" — the triode connection the catalogue gives —
# stands within this of the anode voltage (a stopper resistor, the two
# channels' calibration). Further away it is another connection, with
# other currents, and the catalogue values of the triode connection do
# not describe it. A screen that follows the anode at a distance keeps that
# distance within the same.
SCREEN_ON_ANODE_TOLERANCE_V = 5.0
# A grid that stands this much more open than it was told does not hold its
# bias: shorted to the cathode it reads 0 V, and the tube is wide open. Well
# over what an instrument that is not calibrated is off by at its -24 V.
GRID_NOT_HELD_V = 2.0
# ... of a small bias this share of it: a tube that works at -1.5 V is wide
# open at zero; and never less than a reading may wander by.
GRID_NOT_HELD_SHARE = 0.5
GRID_NOT_HELD_LEAST_V = 0.3
# The step of the grid a scan is offered with. The current of a tube that rests
# at a few milliamperes bends within a volt of its grid: an S read off curves a
# volt apart came out 6 % low of an ECC83 and 16 % of an ECL86. The others keep
# the volt - the tester reads its grid 0.03-0.08 V beside the setting, which is
# much of half a volt, and an ECC88 read 13 % high with it.
SCAN_UG1_STEP_V = 1.0
SCAN_UG1_STEP_SMALL_IA_V = 0.5
SMALL_IA_AT_REST_MA = 5.0
# Internal resistance above which MEASURED curves cannot give it: the
# slope of a megohm is below what the anode current is read to.
MAX_RA_KOHM = 999.0

# -- Model / source contract vocabularies ----------------------------
# Defined in this leaf module, not next to the fitters: a plain contract
# string must be readable without pulling in numpy. tube_model_base and
# amp_engine re-export them, so their canonical import path is unchanged.
MODEL_TYPE_KOREN = "koren"
MODEL_TYPE_DEMPWOLF = "dempwolf"
MODEL_TYPE_REEFMAN = "reefman"
MODEL_TYPES = frozenset({MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF,
                         MODEL_TYPE_REEFMAN})
SOURCE_MEASUREMENTS = "measurements"  # canonical source key for raw data

# -- Grades (contract vocabularies, not display text) ----------------
# The verdict on a tube, of a scan and of a Health test: kept in the saved
# records and compared by the filters; translated where it is shown.
VERDICT_STRONG = "Strong"
VERDICT_GOOD = "Good"
VERDICT_WEAK = "Weak"
VERDICT_REPLACE = "Replace"
VERDICT_NA = "N/A"                 # nothing could be compared
VERDICTS = frozenset({VERDICT_STRONG, VERDICT_GOOD, VERDICT_WEAK,
                      VERDICT_REPLACE, VERDICT_NA})
# How near tubes are to one another, and how near a model is to its points.
QUALITY_EXCELLENT = "excellent"
QUALITY_GOOD = "good"
QUALITY_FAIR = "fair"
QUALITY_POOR = "poor"
QUALITY_UNKNOWN = "unknown"        # a fit without a current to compare with

# -- How the S/R/K of a measurement record were obtained -------------
# ``srk_method`` of a measurement file: taken by a run of their own,
# read off the curves of the scan, or not obtained at all.
SRK_METHOD_MEASURED = "measured"
SRK_METHOD_COMPUTED = "computed"
SRK_METHOD_NONE = "none"
SRK_METHODS = frozenset({SRK_METHOD_MEASURED, SRK_METHOD_COMPUTED,
                         SRK_METHOD_NONE})
# In the ``srk`` of a record: no point of the scan lies in the zone, or its
# centre stands on the edge of the scan - they were read off the curves around.
SRK_APPROXIMATE = "approximate"

# -- The name of a measurement file ---------------------------------
# <lamp id>__<time>__<name>: written by the stores of the scans and of
# Tube Health, read apart by the reference window.
FILE_NAME_PARTS = "__"



# ── Model solver (bisection) ────────────────────────────────────────
BISECT_MAX_ITER = 50            # max bisection iterations
BISECT_TOLERANCE_V = 0.001      # voltage convergence threshold (V)
MODEL_SEARCH_POINTS = 200       # initial grid for sign-change detection
MODEL_UA_MIN_V = 0.1            # lower bound for Ua search range
MODEL_UA_MAX_DEFAULT_V = 500.0  # fallback upper Ua when data unavailable

# ── Heater near-zero thresholds ─────────────────────────────────────
HEATER_NEAR_ZERO_V = 0.5   # voltage-heated: below this → heater is "off"
HEATER_NEAR_ZERO_A = 0.05  # current-heated: below this → heater is "off"

# ── Physics ───────────────────────────────────────────────────────
# A current held by a space charge goes as this power of the voltage that draws
# it (the law of Child and Langmuir).
SPACE_CHARGE_EXPONENT = 1.5

# ── Units ─────────────────────────────────────────────────────────
MW_PER_W = 1000.0           # mA·V → W  (Pa = Ua * Ia / MW_PER_W)
MA_PER_A = 1000.0
OHM_PER_KOHM = 1000.0       # V / mA is a kOhm
MS_PER_S = 1000.0
S_PER_MIN = 60.0
PERCENT = 100.0             # a share → per cent

# ── Distortion sanity limits ──────────────────────────────────────
# Hard clipping of a sine → ~48% THD (square wave). Normal operation < 20%.
MAX_SANE_THD_PCT = 50.0

# ── Near-zero guards ─────────────────────────────────────────────
IG2_NEAR_ZERO_MA = 0.01    # Ig2 threshold for Ia/Ig2 ratio (avoid div-by-zero)
