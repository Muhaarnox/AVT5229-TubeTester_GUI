# Scan Logic — Full IV Scan Algorithm

## Overview

The scan measures tube IV characteristics by stepping through voltage ranges
and reading anode current (Ia) at each point. Three sweep modes exist,
selected by tube topology and UI settings.

Entry point: `run_scan()` in `lm19/scan/runner.py`. The `lm19/scan/`
package is split into: `settings` (ScanRange/ScanSettings/defaults),
`exceptions`, `io` (param set/read), `protection` (heater & limit checks),
`refine` (adaptive refinement), `sweepers` (3 sweep modes) and `runner`
(orchestrator). SRK measurement lives in standalone `lm19/srk.py`.

## Common Setup (all modes)

1. Take the voltages off, set the anode (`An`) and the heater (`Uh`/`Ih`), wait
   for the heater to stand at its level (`wait_for_the_heater`) and for the
   tube to warm up on it (`let_the_tube_warm_up`): for `warm_up_left_s`, what
   the window has counted (`WarmUp.yet_to_be_sure_s`: of a heater found on as
   the tester was connected, all of it from then on, unless the user says that
   its tube is warm), and for the whole
   `warmup_s` where the tester held that heater off as the run began, whatever
   was counted. The anode and the
   screen are off all the while. Once a second everything is read and told
   with the seconds left (`heater_restoring`); a heater that goes — two looks
   on end — and a trip end the run there, a lost answer ends nothing. Of a
   tester silent for `_SILENT_S` the user is asked as in a curve (`_Run.warm_up`,
   `LinkSilentError`): *Go on* opens the port anew and waits for what is left -
   for all of it, if the tester comes back with its heater off. A run
   without a heater of its own waits for none: the window has asked.
   The duration of the scan counts from its curves
2. Compute protection limits from settings:
   - `pa_limit = pa_max_w × (1 + pa_over_pct / 100)` — anode power limit (W)
   - `pg2_limit = pig2_max_w × (1 + pig2_over_pct / 100)` — screen power limit (W)
   - `ig2_limit = ig2_max_ma` — screen current hard limit (mA)
   - `pa_max_w` and `pig2_max_w` are those of the card of the tube (the
     `Pa max` and `Pg2 max` fields beside the plots only draw); a card
     without a `Pa_max` leaves 12.5 W
   - `pa_max_w = 0` — a run set up by a script, never by the window →
     `pa_limit = 0` (Pa protection disabled)
   - If `pa_over_pct = 0` and `pa_max_w > 0` → `pa_limit = pa_max_w` (exact limit, no margin)
3. Generate voltage grids: `ua_values` (ascending), `ug1_values` (ascending: closed → open)
4. Read current real values for initial settle-time calculation

## Voltage Ranges and Directions

UI fields are labelled **Min / Max**. A scan whose Min is above its Max is refused: by the window in
words, by `run_scan` — for Ua and Ug1 — with a `ValueError` (`check_that_the_ranges_rise`). The sweeps are
watched on their way up: with Ua led from 300 V down to 0 the screen of an EL84 stood at four times its power.

| Parameter | Direction | Physical meaning |
|-----------|-----------|------------------|
| `ua_values` | Ascending (low → high) | Anode voltage grows |
| `ug1_values` | Ascending (e.g. −20 → −2) | Grid opens, Ia grows |
| `ug2_values` | Ascending (low → high) | Screen voltage grows |

## Per-Point Operations

### `_set_param_calibrated()` → `_set_param_with_settle()`

Scan, SRK and health set working points through the calibration adapter
`_set_param_calibrated` (feedforward: what is sent is corrected beforehand):

1. `cmd = apply_set(channel, target_phys)` — pre-corrected command, once
2. `expected = read_inverse(channel, target_phys)` — verify target
3. Call the raw pipe `_set_param_with_settle(..., verify_target=expected)`
4. Return `apply_read(channel, decoded actual)` — physical actual

The calibration channel is that of the name the setpoint is sent by
(`CHANNEL_OF_PARAM`); a name or a channel nobody knows is a `KeyError`, not a
command sent without its correction.

The raw pipe `_set_param_with_settle` (no calibration inside):

1. Encode and send target value. Before the anode or the screen is told a
   voltage — the first time and at every repeat — the tester is asked for
   its error register (`?Er;`; an error counts when it is named twice, the
   answer has no checksum). Over the error of a trip no voltage goes out:
   `ProtectionError` is raised, with the register in `er`. Zeros, the bias
   of the grid and the heater go out whatever error stands. `stop` is asked
   once more after that question: it takes some 20 ms, and an emergency stop
   may have zeroed the outputs meanwhile
2. Wait: `settle = |target − prev| × settle_per_volt_s + settle_base_s`,
   slept in ~0.05 s chunks via `_interruptible_sleep` when a `stop` callback
   is supplied — Cancel becomes responsive even on a multi-second settle
   (SRK Ug1 can reach ~28 s). On cancel the function returns the device-domain
   `expected` value (so the calibrated wrapper's `apply_read` round-trips to
   the physical target and no spurious verify error fires) and the worker
   exits at its next boundary.
3. Read back actual value, compare against `verify_target`
   (or target if None), retry (re-send same raw) if outside tolerance
4. Detect firmware protection: if setpoint zeroed → `ProtectionError`
   (setpoint check stays in the raw command domain; `er` is 0 when no error
   stands with it any more)

Caller domain is physical: `prev_*` tracking, returned actuals and
caller-side verifies are all in physical units. With default calibration
(gain=1, offset=0) the adapter is a bit-exact no-op.

**A reading a stop falls on is not kept.** The reading wrapper of a run
(`_Run._read_point`, the one way every reading of a scan is taken:
the points of the three sweeps, the shorter steps up a curve, the
readings of a walk, the refinement) begins no reading once a stop is
asked for, and a reading that ends with a stop asked for comes back as
none: an emergency stop switches the outputs off on the window's thread
while the samples of a point are taken, and such a reading mixes the
tube at its point with the tube switched off — Ia towards zero, the grid
at the cutoff bias, the heater down. It is not saved, not drawn, and its
spread is not counted as an unstable current in the summary (the counts
of a reading are added to those of the run only once it is kept); the
heater is not said to be lost. S/R/K reads its corners and the readings
of its zone fitting the same way (`srk._read_checked(..., stop)`), and a
corner whose settle was stopped is not read back as a drifted grid.

`stop` is threaded from `run_scan`/`measure_srk` through the settle
wrappers. **Safety-writes are intentionally NOT interruptible**: the Ug1
safe-lock restore after a protection trip and the heater
`_set_uh_with_verify` omit `stop` so they always complete.

### `_read_measurement_point()`

1. Read one `?:Ms;` snapshot per sample — Ia (with its range flag), Ig2,
   Ua, Ug1, Ug2, Uh, Ih and Er of one firmware frame in a CRC-checked
   reply (`LM19Serial.get_snapshot` → `decode_snapshot`) — N samples
   (default 3); a damaged reply is dropped and repeated, never averaged in
2. Outlier detection: if `max/min > ia_outlier_ratio` (armed only when
   `max(Ia) > _IA_OUTLIER_FLOOR`) → read `ia_outlier_reread_samples` more
3. Robust averaging (trimmed mean / median for ≥ 3 samples)
4. Apply calibration corrections (Ia sample by sample, with its range)
5. `Er` (hardware error register) is the last snapshot's

### `_read_point()` wrapper (of `_Run`, what `run_scan` runs)

After reading a point:

1. **Comm error** → auto-retry (2×), then the user is asked: go on with the next curve, or end the scan here
2. **Hardware error** (`Er ≠ 0`) → the way on from a trip, see [Hardware Protection](#hardware-protection-_breaksweep)
3. **Heater lost** (`Uh < 0.5V` or `Ih < 0.02A`) → mark lost, return None, scan will stop

## Forecast before a step (all modes)

A sweep that measures a point, compares it with the limits and stops has
already put the tube at that point: with a coarse Ua step the first point
over a limit can sit far over it, and it is reached on every curve the
limit cuts. So before a step is commanded the next point is estimated
from what the scan has measured (`lm19/scan/forecast.py`), and a step
forecast to cross a limit is not taken.

**The limits of a run** (`forecast.Limits`, one calculation for the scan
and for S/R/K — `run_limits`):

| Limit | From | What it protects |
|-------|------|------------------|
| anode power, Pa | the `Pa_max` of the card with the allowance `Pa over %` | the tube |
| screen power, Pg2 | the `Pig2_max` of the card with the allowance `Pg2 over %` | the tube — the electrode with the least to spare |
| screen current, Ig2 | `ig2_max` of the instrument × `ig2_hw_margin_pct` | the tube and the instrument's screen supply |
| anode current, Ia | `ia_max` of the instrument × `ia_hw_margin_pct` | **the run**: at the top of its 200 mA range the instrument trips, drops the anode and the screen supply, and the scan stands still until its error is cleared by hand |

The anode current is not a rating of the tube. A power tube with its
grid opened far enough simply draws more than the instrument measures,
long before its anode power is reached at a low anode voltage. The run
holds it like the other three: the forecast, the walks and the measured
check all ask about it, and a curve it cuts is told by a status of its
own (`ia_break`, `ia_first`). A triode has no screen limits; the anode
current of the instrument is held for every tube.

The estimates, each from measurements only:

| Estimate | From | Used for |
|----------|------|----------|
| along the curve, by ratio | the last two points of this curve, continued by their **ratio** | every step of a climb once the curve has two points that draw current |
| from the curve before | its shape between the two anode voltages, scaled to the last point of this curve | a curve that has one point so far |
| along the curve, by difference | the last two points (a line) or three (the parabola through them) | counted in beside the two above, never alone |
| over the grid voltage | the last two or three curves at that anode voltage, continued to the new Ug1 — by their difference and by their ratio | where a curve is entered, and whether its grid has to be walked there (below) |

The largest of the estimates counts: one that errs high ends a curve a
little early, one that errs low sends the tube over the limit.

**Why a ratio.** Along a climbed curve the current is a power law of the
anode voltage above the voltage where the tube starts to conduct. A line
through two points of such a curve reads the third low — by a third and
more over a step of fifty volts — and that was how a coarse scan put the
tube over its limit. A quantity that follows a power law grows by a
*smaller* ratio over each next equal step, so the ratio of the last
step, applied again, is not below it. The shape of the curve before,
which is nearer its own cut-off and so rises faster, errs to the same
side. These two are the estimates a step may be taken on.

Three rules keep an estimate from being made of nothing:

- **No estimate is not "crosses nothing".** Where neither of the two
  can be made — a curve of one point with no curve before it reaching
  the next grid point, a curve whose lower point draws under 0.1 mA —
  the step is not taken on a forecast at all: it is *walked* (next
  section), in sub-steps that stop short of a limit. The first curve of
  a scan climbs this way; walked from step to step, it costs one reading
  a step once its sub-steps have grown to the length of one.
- **Not below what is measured.** Along a climb the currents do not
  fall, so no estimate is below the last point of the curve.
- **Not from points next to each other.** A curve brought up to a limit
  ends on points a couple of volts apart, and a slope between two of
  them is noise. The points an estimate is made from stand at least a
  quarter of the step ahead apart (`_BASELINE_SHARE`); where none stands
  that far, the farthest one serves.

**Climbing a curve** (triode, triode-connected, the up-sweep of the
independent mode). Before each grid step the forecast is asked about Pa
and the anode current of the instrument and, where the screen follows
the anode, about Pg2 and Ig2. A step
forecast over a limit is replaced by a shorter one aimed at
`APPROACH_SHARE` of the limit, on the grid of the anode supply; after it
the forecast is asked again about the same grid point from the closer
point — it may now let the grid point through, or offer another shorter
step. At most `_MAX_SHORT_STEPS` shorter steps are taken between two grid
points, and none shorter than `APPROACH_MIN_STEP_V`; then the curve ends
where it is. Its status is the one of a measured stop at that limit
(`pa_partial`, `ia_break`, `pg2_break`, `ig2_break`). The points of the
shorter steps
are saved like any other and are **off the Ua grid**; the adaptive
refinement works between grid points and is not given them.

The measured checks described under each mode stay in place behind the
forecast: an estimate can miss.

What the forecast costs: a grid point within the room the estimate is
given under a limit (a few percent) may be refused; the curve then ends
on a shorter step just below the limit instead.

## Walking a supply to its target (all modes)

Two moves of a scan lead to a point nothing has measured, across a
distance over which an estimate reads low: **opening the grid** to the
bias of a new curve, and **taking the anode down** a curve of a pentode
towards the knee of its screen current. An estimate over the grid made
from two curves several volts apart reads a 3/2-power characteristic
low by a factor of up to almost three; a screen current continued from
the points above the knee does the same. These two moves are therefore
not jumped on a forecast — they are *walked* (`lm19/scan/approach.py`,
`walk()`): the supply goes to its target in sub-steps with a reading
after each, and stops short of a limit instead of finding it.

How long a sub-step may be:

- the first one is small whatever the tube (`first_step`: 0.25 V of
  grid, 5 V of anode) — and a quarter of that for a tube that already
  stands above 60 % of a limit (`CLOSE_TO_A_LIMIT_SHARE`): nothing is
  measured yet, and five volts of the anode took a steep triode from
  93 % of its limit to 106 %, a quarter of a volt of the grid the screen of
  a 6AC7 from 76 % to 110 %. Where two curves before read the tube at that
  anode voltage the rise between them is known, and the first sub-step is
  cut by it like any other;
- each next one is at most twice the one before (`STEP_GROWTH`) and at
  most `max_step` (2 V of grid, 50 V of anode); a stretch of one to two
  sub-steps is taken in two equal halves, so that no short remainder is
  left for the next walk to start small from;
- while the tube draws next to nothing (anode and screen current both
  under 0.1 mA) the anode goes at most 10 V at a time (`dark_step`): a
  tube that is cut off says nothing about how steeply it opens, and no
  rise measured in the dark bounds the sub-step that finds its current;
- and no longer than the readings allow: the rise ahead is taken as
  twice the steepest rise measured on the way (`SLOPE_ALLOWANCE`) —
  along a convex characteristic the one over the last sub-step, and not
  a later one that noise made read low — and the sub-step is cut so that
  this keeps every watched quantity under its ceiling;
- and **by the law of the tube** (`_by_the_law`): the current of a cathode goes
  with a power of the voltages, so the root of a current, not the current, goes
  straight on through its last two readings. Near the cut-off the straight line
  taken twice is no bound: over a sub-step twice as long as the last the current
  grows by more. The anode of a 6N30P was led to one and a half times its power
  so, the screen of a 6AC7 to nearly three. The power is taken for two (the
  theory says three halves, real tubes near the cut-off more), and the growth
  for 1.3 of what it gives (`LAW_ALLOWANCE`). Where an anode stands at its knee,
  below 0.4 of its screen (`KNEE_SHARE`), whatever the cathode gives further on
  is reckoned to go to the screen;
- a sub-step that **found a current** — it did not flow before — says little of
  how fast that one climbs: it is taken to have flowed on the last quarter of
  the sub-step (`JUST_BEGUN_PART`). That guess shortens the next sub-step, but no
  further than to a first one: it does not end a walk;
- and, **on the way down a curve of a pentode**, no further than where the
  screen could be over its ceiling at the worst (`screen_at_most`). A curve
  that is flat above the knee promises nothing of the knee: the whole
  cathode current goes over to the screen within a few volts. What it can
  come to is known, though: with the grid and the screen where they are the
  cathode gives no more at a lower anode voltage, so the screen gains what
  the anode loses. From `U` down to `u` that is at most `Ia · (U − u) / U`,
  whatever the tube; and about the share that the curve read before this one
  gave over on the same stretch — taken twice, and 0.2 mA for the grain of
  a reading. The smaller of the two is the bound. Over 56 thousand steps
  down the curves of real pentodes the screen went past it once, by 3 % of
  its limit.

The ceilings are first the *aims* — 95 % of the Pa limit and of the
anode current the run keeps the instrument under, 90 % of the Pg2 and
Ig2 limits (the screen has the least to spare). A walk that
cannot have its target rests at the last point it read under them. A
target that lies between an aim and the limit itself is still a point
under the limit: when the aims leave no sub-step worth taking, the walk
goes on with the limits themselves as ceilings, by the same rule, and
returns to where it stood under the aims if the target is still out of
reach. A reading found over a limit sends the supply back as well. A
walk that ends before its target is *pinched*, and names the limit in
its way.

**Nothing stands on the tube as a run begins** (`begin_on_anode`): the screen
and the anode are taken off first, read to be off, and the anode the run
measures on is switched to and confirmed. What the Manual tab has left there is
of no use to a run: 300 V on the screen of an ECL82 stood at four times its
power for as long as its grid was given to close.

**Entering a curve** (all three modes). The anode and the screen of the
curve are placed first, in the order of the next section but one, with the
grid left where it stands — or taken to its rest bias (`rest_bias`: −24 V, or
as far as the grid of a calibrated tester goes when told so) first when
nothing is known of the tube with the grid there: the first curve of a
scan or of a screen level, a grid left open by a manual session, the
state after a hardware protection trip, an anode voltage the curve before
does not reach. Then the grid is walked to the bias of the curve, from the
reading taken last.

**Under the rest bias** nothing is taken for granted either: −24 V does not
shut every tube. With 300 V on its screen an ECL82 draws there two and a half
times the power of its anode, a power triode with 200 V on its anode three
times. So what tells on the current of the tube is walked up (`REST_WALK`: no
more than 25 V at a time), with a reading after every sub-step:

- **the screen of a level** (`_raise_the_screen`, independent mode), from
  where it stands. Where the *anode power* stands in its way the anode is
  walked one grid point down, the screen watched, and the screen goes on; the
  level is then entered at that grid point. A level that stays out of reach is
  not started, nor are the ones above it: they are harder on the tube still;
- **the anode of a triode**, and the anode with a screen that follows it
  (`_bring_the_anode`), to the first anode voltage of the scan. Coming down
  from the curve before they are set in one command.
- The other way, an anode that comes **down** to the entry of a curve under a
  screen of its own is walked as it is along a curve: the screen takes what the
  anode gives up, also under the rest bias.

Only a curve the ones before it put **far below every limit** is entered
in one stride instead: two curves of the level must reach the anode
voltage, and the larger of two estimates over the grid — the line or
parabola, and the continuation by ratio, which is not below a power law
— must be under half of every limit (`_ENTRY_GATE_SHARE`). The reading
at the end of the stride is still checked, and a reading over a limit
still takes the grid back. Near cut-off, where a ratio means nothing,
the grid is walked.

**A grid that does not hold its bias** ends the run. Told its bias, the grid
has to stand there: one that stands more open by 2 V (`GRID_NOT_HELD_V`), or by
half of a small bias, is shorted to the cathode inside the tube, or wired
wrong — it reads 0 V, the instrument raises no fault, and with the supplies on
it the tube is wide open. It is looked at after every setting of the grid and
at every reading, for a short may come with the heat. The screen and the anode
are switched off at once and the scan ends with `GridNotHeldError`
(`end_over_an_open_grid`); it is no failure of the link, so it is neither tried
again nor offered to be skipped. S/R/K and the Health test end the same way.

A curve whose grid cannot be brought to its bias is **not started**:
`pa_first`, `ia_first`, `pg2_first` or `ig2_first` with no points, and
the remaining Ug1 curves are aborted — the outcome a measured
first-point break had, without the tube having been put there. In the
independent mode a walk pinched by the *anode power* is not the end: the
anode is walked one grid point down (there it dissipates less, and the
screen takes more, so the screen is watched on the way) and the grid is
walked on; a walk pinched by the *screen*, or an anode that cannot be
lowered because of the screen, leaves the curve not started. So does a
walk pinched by the *anode current of the instrument*: a lower anode
voltage is the way round the anode power, not round the current — a
pentode draws nearly the same at any anode voltage above its knee — so
no lower entry is looked for. The grid point entered at is first guessed
from the curves before (the highest one where they do not forecast Pa
over the limit).

**A step up a curve that cannot be estimated** (all three modes). The
anode — with a screen that follows it — is walked to the next grid
point. Reached, the point is kept like any other; the readings on the
way are not. A walk that comes to rest short of the grid point ends the
curve there, and the reading at its resting place is kept as the last
point of the curve, off the Ua grid — the curve ends close under its
limit (`pa_partial` or `ia_break`, or `pg2_break` / `ig2_break` where
the screen follows the anode).

**Sweeping down** (independent mode, with a Pg2 or an Ig2 limit set).
Every step down — to a grid point, or to an intermediate one where the
grid is coarser than `down_max_step_v` — is a walk of the anode that
watches the screen, carried on from the step before, so that far from
the limit it costs one reading per step as before. No step is commanded
before it has been asked about. A walk that rests short of the limit
ends the way down: `pg2_break`, or `ig2_predict` for the Ig2 limit
(nothing was measured over it); a reading found over a limit ends it as
`pg2_break` / `ig2_break`. Readings between grid points are not saved.

With no limit set there is nothing to walk towards: the grid is opened
in one command and the way down is taken in whole steps. A run started
from the window always has one — the anode current of the instrument —
so its grid is always walked; the way down is walked when a screen limit
is set.

What walking costs: readings. The first curve of a scan or of a screen
level takes about ten on its way up from rest, and the screen before it one
for every 25 V it goes up; a curve near a limit a
handful more; a way down near the screen limit a few per step. A scan of
a pentode whose screen limit cuts most curves takes roughly one and a
half to two times the readings it keeps. And a point within a couple of
percent under a limit may not be reached.

## Checking the protection on the simulated tester

`tools/scan_safety_matrix.py` runs the acceptance matrix of everything
above on the simulated tester — no instrument, no window, none of the
measurement files:

```
py tools/scan_safety_matrix.py [--quick] [--noise] [--tsv FILE]
```

Every case is a scan run the way the window runs it (the settle times of
the configuration, the limits of the catalogue with the shipped
allowances, the shares of the instrument's ranges), followed by the
S/R/K measurement in the zone the window would set. The cases: the three
modes × a specimen that draws less than its type, a nominal one and one
that draws more × two anode steps × two grid steps × the refinement off
and on; `--quick` runs the corner cases only.

What it reports is what the *tube* went through, not what the readings
say: the true state of the simulated tube is sampled every 5 ms of
simulated time, between the readings as well. The screen and the anode
are told apart — the highest power as a share of the limit, and the time
the electrode stood over it — for the scan and for the S/R/K after it;
with them the highest currents against what the run keeps the instrument
under, the trips of the instrument, and the points saved against the
readings taken (the price of the walks). The exit code is 1 when a tube
stood over a limit in any case, or a scan was lost to a trip.

## Order of the supplies between two points (all modes)

Between two readings the tube passes through states nothing reads, so
nothing can stop it there. Every start of a curve — in the three sweep
modes and in the S/R/K measurement — therefore goes through one function,
`move_outputs()` (`lm19/scan/transition.py`), which decides the order of
the three commands by where the supplies stand:

1. the control grid, **if the move closes it**;
2. the screen, **if the move lowers it**;
3. the anode;
4. the screen, if the move raises it (or leaves it where it is);
5. the control grid, if the move opens it (or leaves it where it is).

Whatever lowers the currents is done first, whatever raises them last.
The screen is treated apart from the anode because a screen standing
above its anode collects the cathode current the anode is not taking —
and it is the electrode with the least power to spare.

With that order no state on the way is harder on the tube than the point
it left or the point it is going to: before the anode moves, the grid and
the screen are at the lower of their two values, so both dissipations are
below the starting point; after it, below the destination. Whether the
destination itself is within the limits is the forecast's business (next
section), not the order's.

A fixed order cannot do this, because the same three commands are safe
from one starting point and not from another:

| The supplies stand… | Order to the start of a curve |
|---|---|
| at rest (grid at −24 V, the rest at zero) | anode → screen → grid |
| where a manual session left the grid open | grid → anode → screen |
| at the top of the previous curve, screen tied to the anode | screen → anode → grid |
| at the foot of the last curve of a screen level, going to the next level | grid → anode → screen |

"Where the supplies stand" is the last value each settle arrived at; at
the start of a run it is read from the instrument. After a hardware
protection trip the firmware has zeroed the anode and the screen, and so
is their bookkeeping; the grid is booked as wider open than any curve has
it, so that it is commanded first, while the other two are still at zero.

Every target given to a move is commanded exactly once, also when the
supply already stands there — the settle is what verifies it.

## Mode 1: Triode (`_sweep_triode`)

Topology: true triode. Ug2 = 0 (fixed).

```
Ug2 = 0
for ug1 in ug1_values:                    # closed → open
    place Ua = ua_values[0]                # in the safe order; from below it is
                                           # walked up under the rest bias
    walk the grid to Ug1                   # or one stride, far below the limit
    if a limit stands in the way → NOT STARTED (pa_first) + ABORT Ug1 loop
    for ua in ua_values:                   # low → high
        forecast the step → a shorter step, or END the curve
        settle Ua
        read point
        SAVE point
        if Pa exceeded → SAVE + BREAK inner     # the measured check
    [optional: adaptive refine for this curve]
    if Pa broke on first Ua → ABORT Ug1 loop
```

### Protection behavior

| Check | Action | Rationale |
|-------|--------|-----------|
| Pa exceeded | `break` Ua loop | Ua ascending → Pa only grows |
| Pa broke on 1st Ua | abort entire Ug1 loop | Ug1 opens further → Ia only grows → Pa worse |

No Ig2/Pg2 checks — Ug2 is zero.

## Mode 2: Triode-Connected Pentode (`_sweep_ug2_track`)

Topology: pentode with Ug2 = Ua + offset (triode connection).

```
for ug1 in ug1_values:                    # closed → open
    place Ua = ua_values[0] and            # in the safe order; from below both
          Ug2 = ua_values[0] + offset      # are walked up under the rest bias
    walk the grid to Ug1                   # watching Pa, Pg2 and Ig2
    if a limit stands in the way → NOT STARTED (pa_first / pg2_first /
        ig2_first) + ABORT Ug1 loop
    for ua in ua_values:                   # low → high
        forecast the step (Pa, Pg2, Ig2) → a shorter step, or END the curve
        ug2 = max(0, ua + offset)
        settle Ua first, then Ug2          # Ua first → lower Ig2 transient
        read point
        if Pa exceeded → SAVE + BREAK inner
        if Ig2 exceeded → BREAK inner (point NOT saved)
        if Pg2 exceeded → BREAK inner (point NOT saved)
        SAVE point
    [optional: adaptive refine]
    if Pa/Ig2/Pg2 broke on 1st Ua → ABORT Ug1 loop
```

### Protection behavior

| Check | Action | Rationale |
|-------|--------|-----------|
| Pa exceeded | `break` Ua loop | Ua ascending, Ug2 tracks → Pa only grows |
| Ig2 exceeded | `break` Ua loop | Ug2 = Ua + offset → Ig2/Pg2 only grow along the sweep: going on would keep the screen in a growing overload for the rest of the curve, with every point discarded. Over-limit point is NOT saved |
| Pg2 exceeded | `break` Ua loop | Same as Ig2 |
| Pa/Ig2/Pg2 broke on 1st Ua | abort Ug1 loop | Same as triode — next Ug1 is more open, currents only grow |

Note: the firmware OVERIG trip fires at ADC saturation — it protects the
tester electronics, not the tube's Pg2 rating, so the soft limits above are
the only screen-dissipation protection. The **independent** sweeper keeps
the skip in its UP sweep (Ig2 falls as Ua rises past the knee — later
points recover) and breaks only in the down sweep; the statuses
`pg2_break`/`pg2_first`/`ig2_break`/`ig2_first` are shared by both sweepers.

### Order of operations for Ug2 safety

- **Start of curve**: the common order (see *Order of the supplies between
  two points*). Coming from the top of the previous curve the screen comes
  down to match the first Ua **before** the anode does — otherwise the tube
  sees low Ua with the high Ug2 of the previous curve. Coming from rest, or
  from a grid a manual session left open, the screen instead waits for the
  anode, and for the grid to be closed.
- **Within curve**: Ua set **before** Ug2 — tube briefly sees higher Ua with
  old (lower) Ug2, which reduces Ig2. Safe for upward sweep.

## Mode 3: Independent Pentode (`_sweep_ug2_independent`)

Topology: pentode with independent Ug2. **Bidirectional** Ua sweep per curve.
Uses `safe_entry_idx` memory to skip up-sweep for subsequent Ug1 after the
first one is Pa-limited.

```
for ug2 in ug2_values:                    # low → high
    start_idx = closest Ua grid point to Ug2
    move to (Ua = ua_values[start_idx], Ug1 = rest bias)   # in the safe order:
        # the anode is always commanded there, so the screen is never raised
        # over an anode a down-sweep left low
    walk the screen to ug2, the grid at rest
        pinched by Pa → walk Ua one grid point down, lower start_idx, go on
        pinched by another limit → NOT STARTED, this level and the ones above
    safe_entry_idx = None                 # reset per Ug2

    for ug1 in ug1_values:                # closed → open
        skip_up = safe_entry_idx < start_idx
        entry_idx = safe_entry_idx if skip_up else start_idx
        forecast the entry from the curves before → lower entry_idx (a guess)
        place Ua = ua_values[entry_idx]            # in the safe order; after a
            # protection trip has zeroed the screen it is walked up again first
        walk the grid to Ug1
            pinched by Pa → walk Ua one grid point down (watching the
                screen), lower entry_idx, walk the grid on
            pinched by the screen, or the screen forbids the lower entry →
                NOT STARTED (pg2_first / ig2_first / pa_first) + ABORT Ug1 loop

        ── SWEEP UP (only if not skip_up): ua_values[entry_idx → end] ──
        for ua ascending:
            forecast the step (Pa) → a shorter step, or END the up-sweep
            settle Ua
            read point
            if Pa exceeded → SAVE + BREAK (pa_broke_up = True)
            if Ig2 exceeded → SKIP (continue)
            if Pg2 exceeded → SKIP (continue)
            SAVE point

        ── SWEEP DOWN ──
        down_top_idx = entry_idx if skip_up else entry_idx - 1
        (covers ua_values[:down_top_idx+1] descending)
        build down-steps with bisection (max_step limit)
        for ua descending:
            with a screen limit set: walk Ua to the step, watching Pg2 and
                Ig2 — rests short of a limit → BREAK (pg2_break / ig2_predict)
            otherwise: settle Ua, read point
            if Ig2 exceeded → BREAK (Ig2 grows as Ua drops below Ug2)
            if Pg2 exceeded → BREAK (same)
            if intermediate (non-grid) point → skip saving (continue)
            if Pa exceeded → CONTINUE (Pa drops with Ua, skip but keep going)
            SAVE point

        [optional: adaptive refine]
        update safe_entry_idx = highest Ua where Pa was OK this curve
        if Pa broke on 1st up AND down empty → mark pa_broke_first
```

### safe_entry_idx mechanism

After each Ug1 curve, `safe_entry_idx` records the highest Ua where Pa
was acceptable.  The next (more open) Ug1 starts from this point going
down instead of re-attempting the up-sweep at `start_idx`, because a
more open grid will have higher Pa at the same Ua.

- First Ug1 at each Ug2: full bidirectional from `start_idx`
- Subsequent Ug1: down-only from `safe_entry_idx`, includes it in grid
- Reset at each Ug2 change (Pa-safe zone shifts with Ug2)

This reduces Pa-overload pulses: each subsequent Ug1 avoids re-probing
the known-bad Ua > safe_entry zone.

### Protection behavior — Up-sweep

| Check | Action | Rationale |
|-------|--------|-----------|
| Pa exceeded | `break` | Ua ascending → Pa only grows |
| Ig2 exceeded | `continue` | Ua > Ug2 zone, Ig2 drops with rising Ua |
| Pg2 exceeded | `continue` | Same |

### Protection behavior — Down-sweep

| Check | Action | Rationale |
|-------|--------|-----------|
| Ig2 exceeded | `break` | Ua dropping below Ug2 → Ig2 grows → abort |
| Pg2 exceeded | `break` | Same |
| Pa exceeded | `continue` | Ua dropping → Pa drops → keep going for good points |
| The walk down rests short of a screen limit | `break` | The readings taken on the way say the next sub-step would cross it (`pg2_break`; `ig2_predict` for the Ig2 limit — nothing was measured over it) |

### Pa abort for independent mode

A curve is fruitless (`_Curve.fruitless`) when no useful data were collected for it:
- Up-sweep stopped at first point (Pa, 1-point up_pts) AND down-sweep
  collected nothing (empty), OR
- skip_up mode with empty down-sweep (all down points were Pa/Pg2/Ig2
  skipped/broken)

On `_MAX_CONSECUTIVE_PA_BREAKS` consecutive fruitless curves, remaining
Ug1 curves at this Ug2 are skipped (marked `aborted` in summary).
Reset per Ug2: aborting Ug1 loop for one Ug2 does not skip subsequent
Ug2 levels.

### Bidirectional sweep rationale

Starting from `Ua ≈ Ug2` (where Ig2 is moderate) and sweeping in both
directions avoids the dangerous zone of low Ua + high Ug2 at the start.
Down-sweep uses step bisection (`down_max_step_v`) for gradual descent
and, with a screen limit set, walks every step in sub-steps so that it
ends short of the limit (see *Walking a supply to its target*).

## Adaptive Refinement (all modes)

After each Ug1 curve, `_refine_curve_inline()` analyses the coarse data:

- **C1**: Onset — Ia crosses threshold (0 → conducting)
- **C2**: Curvature — second derivative spike
- **C3**: Gradient ratio — slope change
- **C4**: Ig2 kink — non-monotonicity (pentode only)
- **C5**: Large Ia jump

Triggered intervals are bisected (up to `refine_max_depth` levels).
New points are measured while Ug1 (and Ug2) are still settled.

**The refinement stays inside the curve.** The analysis marks whole
intervals of the Ua grid, the one past the end of the curve among them —
and a curve that was ended short of a limit has the limit in exactly
that interval. So the new points are kept strictly between the lowest
and the highest point the curve has measured *under its Pa limit*: none
past its last point, none below its first, none towards a last point a
measured check found over the limit. Between two measured points nothing
needs to be forecast: the anode power there is below that of the upper
point, the screen power below that of the lower one. (The points of the
shorter steps that brought a curve up to a limit lie off the grid and are
not given to the refinement, so the stretch between the last grid point
and the end of such a curve is not refined either.)

Refine points are still checked against the Pa/Pg2/Ig2 limits when read.

## Hardware Protection (`_BreakSweep`)

Firmware can trigger OVERIA (Ia overcurrent), OVERIG (Ig2 overcurrent),
OVERIH (heater overcurrent), or OVERTE (overheat). It zeroes the setpoints —
the anode and the screen at once, the heater some 2.5 s later — and keeps the
error: an overcurrent until somebody turns the knob of the tester (or
switches it off and on), an overheat until the tester has cooled. There is no
UART command to clear it. While OVERIA stands the tester stays on its 20 mA
range and the anode trips no second time: a voltage sent then goes on and
stays, with nothing but the current limiter of that range behind it.

A run learns of a trip from a reading (`Er` of its snapshot) or from an
output that is refused or does not settle (`ProtectionError`); of a tester
that does not answer any more — from a port that fails after the reading has
been tried again `comm_retries` times. Either way it goes on through one
function, `_Run._ask_and_go_on`:

1. The anode and the screen are commanded to zero, whatever the tester has
   taken off by itself, and the tester is asked whether they are.
2. The user is asked (`ScanQuestion`): what happened, and whether the tester
   has confirmed that they are off. There are two answers — *go on* and *end
   the scan*; there is no point to skip to, for the tester puts nothing on
   over an error. While it has not confirmed them, the run tells them to rest
   again every two seconds, through a port opened anew (`take_off`): the line
   may be back long before anybody has come to look.
   Told to go on, the run waits for the tester to answer with its error
   cleared — up to 15 s after a trip, up to 3 s after a lost link — and asks
   again otherwise.
3. Once the tester answers without an error, what it took off is brought
   back: the anode the run measures on (`An`; the tester goes back to its
   first one), and the heater (single channel — Uh or Ih, not both), whose
   voltage is waited for, and the warm-up after it for as long as the tube was
   without. A run without a heater of its own looks up at its
   start which one stands on the tube (`with_the_heater_it_finds`: the
   setpoint, said twice the same, where a voltage or a current is really
   there), brings that one back, and misses it when it is lost. The
   bookkeeping of the anode
   and the screen starts from zero, and the grid is taken to stand wider open
   than any curve has it, so that it is commanded first whatever comes next.
   A heater that does not come back to its level ends the run, and so does
   the user who does not go on: the points it has are returned, and the
   summary names what it ended over (`ended_by`).
4. `_BreakSweep` — the current curve is abandoned (`tripped` or
   `link_lost`) and the run goes on with the next one — on the way into a
   curve as well: a limit of the tube found there ends the sweep, for the
   curves after it draw more; here none was found. A trip on the way to a new
   screen level leaves the level to be set by its first curve.

All of that is walked through on the simulated tester by the drivers of
`tools/trip_check/`: a trip at many moments of a scan and of the calibration
wizard, and two dozen scenarios in the real main window — a trip, a dead
line, a short that stays, a stop at the worst moment. Their README says when
to run them and how to read them.

## Scan Summary Event

At the end of `run_scan()`, a `scan_summary` event is emitted via the
progress callback (before return).  Structure:

```python
{
    "event": "scan_summary",
    "duration_s": 123.4,        # wall-clock scan time
    "uh": 6.3, "ih": 0.0,       # the heater the points were taken on
    "total_points": 47,          # all collected points (incl. boundary)
    "curves": [
        {"ug1": -4, "ug2": 250, "points": 16, "status": "completed"},
        {"ug1": -3, "ug2": 250, "points": 3,  "status": "pg2_break"},
        {"ug1": -2, "ug2": 250, "points": 0,  "status": "pg2_first"},
        {"ug1": -1, "ug2": 250, "points": 0,  "status": "aborted"},
    ],
    # What has ended the run before its last curve: None, or the exception -
    # HeaterNotHeldError, ProtectionError, what the port said.
    "ended_by": None,
    # Degradation counters (0 = clean scan). Filled by the io
    # helpers through the optional ``stats`` dict; the summary dialog
    # shows ⚠ lines for non-zero values even on an otherwise clean scan.
    # Of the points that are kept: a reading on the way to one is not in them.
    "settle_out_of_tolerance": 0,  # setpoints that failed to settle
    "ia_outlier_rereads": 0,       # points with unstable Ia (re-read)
    # What the run read above its limits: limit ("pa", "pg2", "ig2",
    # "ia") -> readings above it, how many of them are among the saved
    # points, and the highest reading as a share of the limit. Empty
    # when no reading of the run was above a limit.
    "over_limit": {
        "pa": {"readings": 3, "saved": 2, "worst_share": 1.47},
    },
}
```

The points of a curve are the ones the plot and the file hold of it: the
measured points, the short steps that brought it to a limit, and the
points the refinement put between them — the counts of the curves add up
to `total_points`.

`over_limit` counts every reading of the run — the ones a walk takes on
its way and does not keep as well as the points of the result — against
the limits the run was held to. The forecast and the walks are there to
keep this empty; a reading that is over all the same (an estimate can
miss) is told to the user, each limit on a line of its own.

### Curve status codes

| Status | Meaning |
|--------|---------|
| `completed` | All requested Ua points collected |
| `pa_partial` | Stopped at the Pa limit mid-curve (by the forecast, or by a measured point over it), points below available |
| `pa_first` | The Pa limit stands in the way of the curve's grid bias (the curve is not started), or Pa exceeded at the very first point; no usable data |
| `pg2_break` | Stopped at the Pg2 limit on the way down (by the forecast, or by a reading over it); the points read before are kept, those of the refinement among them |
| `pg2_first` | The Pg2 limit stands in the way of the curve's grid bias (the curve is not started), or Pg2 exceeded at the first point; no data |
| `ig2_break` | Ig2 stopped down-sweep, partial data |
| `ig2_first` | The Ig2 limit stands in the way of the curve's grid bias (not started), or Ig2 exceeded at the first point; no data |
| `ig2_predict` | The way down rested short of the Ig2 limit: the readings on the way said the next sub-step would cross it |
| `ia_break` | Stopped mid-curve under the anode current the run keeps the instrument under (a share of its 200 mA range); points below available |
| `ia_first` | The anode current of the instrument stands in the way of the curve's grid bias (the curve is not started), or it was exceeded at the very first point; no usable data |
| `tripped` | Broken off: the protection of the tester tripped on this curve; the points taken before it are kept |
| `link_lost` | Broken off: the tester stopped answering on this curve; the points taken before it are kept |
| `aborted` | Curve skipped after consecutive first-point failures |
| `user_stop` | Scan stopped by user or `_SkipPoint` on settle |

### Status determination

Status is derived from what ended the curve (`sweepers._status_of`), not from
point count: Pa `continue` in down-sweep legitimately skips some Ua points, and
fewer of them than the grid has do not indicate interruption. Priority:

1. The run was broken off in it → `tripped` / `link_lost`
2. `ctx.stopped()` → `user_stop` / `heater_lost`
3. The screen current forecast at the next anode voltage → `ig2_predict`
4. Fruitless (no usable data) → `pa_first` / `ia_first` / `pg2_first` / `ig2_first`
5. Ended by a limit → `pa_partial`, `ia_break` (the anode current of the
   instrument), `pg2_break` / `ig2_break`
6. Otherwise → `completed`

### Logging

Every curve emits one log line on completion:
- **INFO** for `completed` and `user_stop`
- **WARNING** for break-cases with exact values:
  ```
  Ug1=-4.0 Ug2=250: Pa break at Ua=259 (Pa=17.28W, limit=16.00W), 17 points
  Ug1=-3.0 Ug2=250: Pg2 break at Ua=180 (Pg2=2.45W, limit=2.40W, last safe Ua=190), 13 points
  ```
  (*Pg2 is forecast over the limit at Ua=…* where the step was not made: that
  figure was never read)

`run_scan()` also logs start configuration and end summary:
```
INFO [lm19.scan] Scan start: mode=pentode (independent Ug2), Ua=100..300/10, ...
INFO [lm19.scan] Scan end: 46 points in 2m34s, 4 curves (pa_partial=1, pg2_break=3)
```

UI logs lamp identity at start:
```
INFO [app.main_window] Starting scan: lamp=EL84 id=L1
```

Default log level is `INFO` (set in `config/app.json`).

### UI dialog

`_save_and_display_measurement` of the main window shows a `QMessageBox.information`
after saving the scan:
- **All completed**: short "Collected N points in M:SS"
- **Any incomplete**: list of problematic curves with reasons from i18n
  keys (`msg.Scan_status_*`); more than three without a single point, for one
  reason, are one line with their count
- **Stopped, or broken off**: the title says that the scan was not finished, and
  the progress bar stays where it came to
- **Readings above a limit** (`over_limit`): one ⚠ line per limit — how
  many readings, how many of them among the saved points, the highest as
  a percentage of the limit. The screen limits are named first, then the
  anode power, then the anode current of the instrument.

## Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `_MAX_CONSECUTIVE_PA_BREAKS` | 1 | Pa abort: immediate on first-point Pa break |
| `APPROACH_SHARE` | 0.95 | A shorter step aims at this share of the limit; the rest is the room for the estimate to err |
| `APPROACH_MIN_STEP_V` | 2 V | A shorter step that would move the anode by less is not taken |
| `_MAX_SHORT_STEPS` | 3 | Shorter steps between two grid points |
| `_DOWN_SWEEP_GAP_FACTOR` | 1.01 | Tolerance for step bisection |
| `_IA_OUTLIER_FLOOR` | 0.5 mA | Outlier check needs max(Ia) above this |
| Default Pa over % | 20% | From `config/scan.json` |
| Default Pig2 over % | 20% | From `config/scan.json` |

## Measured settling times (reference tester, EL84, 2026-10)

Step responses read at the ADC frame rate, Ua = Ug2 = 200 V, Ug1 = −9 V; the
"settled" time is when Ia stays within 1 % (or 0.05 mA) of its final value:

| Step | Ia settled | Setpoint read-back in tolerance |
|---|---|---|
| Ug1 +1 V (toward 0) / −1 V | 0.46 s / 0.29 s | 0.34 s / 0.24 s |
| Ug1 +3 V / −3 V | 0.79 s / 0.34 s | 0.67 s / 0.29 s |
| Ug1 −24 → −9 V (curve start) | 2.2 s | 2.16 s |
| Ua ±25 V / ±100 V | 0.32 s / 0.45 s | 0.27 s / 0.33 s |
| Ug2 ±100 V (range switch inside) | 0.64–0.75 s | 0.36–0.44 s |

Every step has a floor of ≈ 0.3 s: the firmware reports the mean of a
93 ms ADC frame, and a frame started during the transient carries part
of it. Ug1 is asymmetric. Toward negative the pump drives the node: any
step of 0.5…8 V is in tolerance 0.21–0.35 s after the command (small
steps overshoot by ~0.3 V and discharge back), 16 → 24 V in 0.35 s.
Toward 0 V the node discharges passively, and the rate falls as it
approaches 0 — the time per volt is NOT a constant (record
`ug1_settle_el84_20261004.json`, HV off, read-back at frame rate):

| \|Ug1\| band | discharge rate | time per volt |
|---|---|---|
| 16–24 V | 9.0 V/s | 0.11 s/V |
| 8–16 V | 6.2 V/s | 0.16 s/V |
| 4–8 V | 3.8 V/s | 0.27 s/V |
| 2–4 V | 2.5 V/s | 0.40 s/V |
| 1–2 V | 1.9 V/s | 0.53 s/V |
| 0–1 V | 1.4 V/s | 0.72 s/V |

A single exponential toward a rail, `t = τ·ln((Va − V_from)/(Va − V_to))`,
fits the whole range with Va ≈ +4.5 V, τ ≈ 2.7 s (rms 0.23 V); it is 15–35 %
optimistic below 2 V, where Va ≈ +3 V with the same τ is a conservative
envelope. Measured times from the command to the read-back within the
0.1 V scan tolerance: −24 → −16 V 1.06 s, −16 → −8 1.44, −8 → −4 1.16,
−4 → −2 0.90, −2 → −1 0.60, −1 → −0.5 0.62, −0.5 → 0 0.61; from the lock:
−24 → −20 0.55, −24 → −9 2.2, −24 → −2 **4.1**, −24 → −1 **4.6**,
−24 → −0.5 **5.0**. With HV on (EL84, Ua = Ug2 = 100 V) Ia settles 0–0.2 s
after the read-back is in tolerance (1 V steps −4 → −3 → −2 → −1 V: Ia
settled 0.56 / 0.68 / 0.70 s; back toward negative 0.18–0.27 s).

The settle constants shipped before these measurements (`*_settle_base_s`
0.15 s, `ug1_settle_per_volt_s` 0.1, `ua/ug2_settle_per_volt_s` 0.0025)
were below these figures everywhere, and only the setpoint verify with its
retries (re-send + base, `ug1_retries` = 2) kept the points near their
operating point. A replay of that logic on the logged steps
showed where it broke: below −8 V and
for steps from the lock to anything above −12 V the verify exhausted its
retries and the scan read the point while the grid was still moving
(−24 → −2 V: the point would be read at 2.6 s with Ug1 ≈ −6 V and Ia
0.5 mA instead of 22 mA — counted in `settle_out_of_tolerance`, the point
stored with its actual Ug1). The independent-Ug2 sweeper masked the
first-curve case by settling Ug1 twice (level entry, then curve entry);
the triode and Ug2-track sweepers settle once. For 1 V steps toward 0 in
the −4…−1 V region the retries pushed the read to ≈ 0.53 s and the Ia
error stayed within ±2.6 %, at the cost of a warning per point.

The constants now shipped — Ua 0.4 s + 0.0025 s/V, Ug2 0.45 s + 0.005 s/V,
Ug1 0.7 s + 0.23 s/V, the same in `health.json`, `srk.json` Ug1 0.23 / 0.7
and 0.7 s fixed for Ua / Ug2 — follow one rule: every wait is at least
20 % (and at least one frame) above the slowest response measured for that
parameter and step size, Ug1 along its slow direction (toward 0 V) for
every size. `tests/test_scan_settle_constants.py` holds the measurements
and pins the rule (with an upper bound of twice the requirement on Ua and
Ug2); a first envelope of Ug1 0.35 s/V + 0.6 s and Ug2 0.4 s + 0.0025 s/V
was cut back to this by the pin itself — it showed the 100 V screen step
under-waited (0.65 s for a 0.75 s response) and the −24 → −0.5 V jump
waiting 8.8 s for 5 s of need. Replayed on all logged Ug1 steps the verify
passes at the first attempt and the Ia residual stays within 0.12 mA /
0.5 %. What remains is the dependence on a model: polling the read-back
and the Ia frames instead of sleeping a computed time would end the wait
when the tube is actually settled — and let the samples be read inside the
wait (see CONFIG_REFERENCE for the keys). The tube's own thermal drift at
a 2.3 W operating point was −0.4 %/min five minutes after the heater came
on.

Ua and Ug2 move as a firmware ramp at 500–690 V/s in BOTH directions, with
the tube cut off as well as conducting (record `ua_discharge_el84_20261004.json`):
300 → 50 V is in tolerance 0.59 s after the command, the same as 0 → 300 V
(0.64 s); the step down to the next curve's first Ua costs no more than the
step up. While Ua ramps up, the Ia reading carries the charging current of
the ≈ 10 µF output capacitor (+7 mA, whatever the tube does); after the
ramp it decays ≈ +0.2 → +0.1 → +0.05 mA over the next three frames, and a
down-ramp leaves a mirror dip. Hence the two–three frames between the
read-back reaching tolerance and the first Ia sample: two frames leave
≈ 0.05 mA in the median of the three-sample read, three frames ≈ 0.03 mA.
