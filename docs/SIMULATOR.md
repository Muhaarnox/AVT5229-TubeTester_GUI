# The simulated tester

The application ships with a virtual instrument. Select the port named
**SIM**, connect, and everything works without a tester on the desk: scans
in all three sweep modes, the Health test, the calibration wizard, the
plots, the reports.

It exists for three jobs:

* **trying the application out** without hardware — any tube the
  reference has a model of goes into its socket;
* **reproducing a problem** — a specimen, a measuring-path error or a
  communication fault can be set deliberately and described exactly;
* **automated testing** — scenarios drive the real application code
  against it, faster than real time, in the project's test suite.

It behaves as the reference tester does: its answers go through the
arithmetic of the firmware, and its outputs move as fast as they were seen to
move on the bench. It does not replace acceptance there; what it cannot show
is covered under [What it does not prove](#what-it-does-not-prove).

## Using it

1. Choose **SIM** in the port list and press **Connect**.
2. Press **Simulator** next to it to open the panel.
3. On the **Socket** tab pick a tube type, give it an identity and press
   **Insert**.

The socket can be changed at any time, including during a scan — that is
what the panel is for.

### Socket

A tube is a *specimen of a type*: the type decides the physics, the
specimen decides how this particular tube differs from its siblings.

| Field | What it does |
|---|---|
| Type | Any tube of the reference with a model, with a tester card or without one (300B, KT120), chosen in the tube reference window, which offers exactly these tubes and finds them by any of their names |
| Model | Which published model computes the current (see below) |
| Preset | Loads a standard specimen into the fields below it |
| Tube ID | The name of this tube in the socket |
| Transconductance × | Scales the current at the same bias — a tired tube |
| Cathode wear | 0 is a fresh cathode, 1 puts the emission knee inside the heater sweep |
| Section 2 × | The second system of a double tube, relative to the first |

The ID names the tube in the socket. A measurement is stored under the ID
typed on the tab that takes it, as with a real tube: measure four tubes a few
per cent apart, each under an ID of its own, and the matching panel can select
a pair or a quad out of them, exactly as it would from a real box.

**Measurement noise** is the spread of the readings from frame to frame.
**Ideal instrument** takes the tester out of the result: every output stands
exactly where it is told and is read as it is, and the cathode follows its
heater at once. It is for checking a calculation; everything about how a run
is conducted has to be tried without it.

The socket also takes a **resistor** instead of a tube. That is what the
current pages of the calibration wizard are built around — they ask for no
tube in the socket, because a non-linear load cannot calibrate a current
channel. Give it the value and rating of the resistor you want to pretend
to have.

### Models

The current comes from the project's own tube models, never from a formula
invented for the simulator. Reefman is used where its parameters are
published, Koren otherwise — Koren parameters exist for every tube
offered — and where the screen current of the Reefman set is far from the
data sheet (6V6). A model named explicitly in the panel is never substituted:
if a type has no parameters for it, it is not offered.

A few tubes have no parameters of their own and are drawn with those of a
close relative. The line naming what is in the socket says whose:
`6N2P / L1 / koren (12AX7)`. Only the parameters are borrowed — the tube
is heated as itself.

A published model is a fit to datasheet curves and does not have to agree
with the catalogue's nominal current, so a "nominal" simulated tube may
read, say, 80 % of the catalogue figure. Comparisons between specimens are
meaningful; the absolute figure is the model's.

### Device

**Time.** *Instant settle* makes everything in the instrument a hundred
times faster — its outputs, its frames, its line, the cathode of its tube —
and *Speed* runs its time faster than the clock. Both take effect at once.
Neither shortens the waits the *application* performs — those come from
`config/scan.json` and are what a scan's duration is made of. Nor the warm-up
of a cold tube before a scan: it takes the seconds of the *Warmup* field of the
Measure tab, a minute or more for the first scan. With *Instant settle* the
cathode is hot at once, and the field may be set to 0. For automated
runs there is a way to virtualise those too; see
[Automated scenarios](#automated-scenarios).

**Trip levels.** `Ia max`, `Ig2 max` and `Ih max` override the levels of
the instrument, so protection can be provoked in one click instead of
hunting for a tube that will exceed the real limit. Those of the anode and
the screen are in `config/device.json`; the heater trips at the 4 A of the
firmware — `ih_max` of that file is the largest current that can be set,
and a tube heated by its voltage may take more (an 845: 3.25 A).

**Turn the knob / Restart device.** After a protection has tripped the
instrument switches everything off step by step and waits, two and a half
seconds in all; its error goes when the knob on its front is turned, or when
it is switched off and on.

### Faults

The application has a great deal of machinery for a bad day — retries, a
reopened port, a single snapshot retry, a lost heater, a tube with a short in
it, an outlier re-read, an error that stands until somebody sees to it. This
is how that machinery is walked. Everything here is off until it is asked for.

| Fault | What the instrument does |
|---|---|
| no reply | stays silent, so the read times out |
| reply cut short | drops the terminator |
| wrong checksum | sends a snapshot whose CRC does not match |
| setpoint lost | one copy of a setpoint does not arrive, and the other alone is not applied |
| port fails | raises, the way a disturbed cable does |
| Heater × | the heater supply holds this share of the voltage it is asked for, and the cathode cools down with it |
| Heater circuit open | the voltage stands and no current flows: a broken thread |
| Anode shorted to the cathode | the anode trips as soon as it is on |
| Grid touches the cathode | the grid stands at 0 V whatever it is told, and the tester raises no error of its own |
| Outlier every *n* | makes one anode-current reading in *n* wild |
| error register | trips a protection that nothing in the socket would trip |

**Exchanges** is the fault's budget: how many exchanges it lasts, `0`
meaning until it is switched off. The budget matters — the application
retries a snapshot exactly once, so one spoiled checksum is recovered from
and two are not.

The **measuring path error** table is keyed by calibration slot, not by
protocol channel, and anode current has one slot per range. Spoil a slot,
then run the calibration wizard and see whether it finds what you put
there.
The figures are in the units of the calibration — volts, amperes, milliamperes, a
bias with its minus: the same gain and offset there undo the error. The grid
and the heater are regulated by what the tester reads of them, so their
reading is what they were told and it is the output that stands off; the anode
and the screen stand where they are told and read wrong.

### State

Three columns for every channel: what was **commanded**, what is actually
**present** — the reading a perfect external meter would give, which is the
figure the calibration wizard asks its operator to type — and what the
instrument **reports**, the measuring-path error included. The difference
between the last two is the error the wizard has to recover.

Below it, the last exchanges on the wire, in both directions. A protocol
problem is unreadable without them, and this is the thing to paste into a
bug report.

## What is modelled

The tester:

* **What is read.** A ten-bit converter, sums of 64 samples and whole numbers
  with the remainder dropped, as in the firmware. The anode and the screen
  come back in whole volts, and at some voltages a volt low — at those the
  reference tester reads low (100–150 and 210–260 V, and most that are not
  round). The grid stands 0.03–0.08 V deeper than it was told and reads so.
  The heater reads as it was told, for it is regulated by its reading.
* **When it is read.** Every answer is of the last complete frame, 93 ms long:
  right after a step it tells of what stood before it, and samples taken
  faster repeat. A question takes 14 ms and a snapshot some 80 at 9600 baud; a
  question that comes while an answer is going out is not heard.
* **How the outputs move.** The anode and the screen by 690 V a second, up and
  down; the grid away from zero in no time, near zero some tenths of a volt
  past where it was told and back, and toward zero for seconds (−24 to −2 V:
  4 s); the heater by 0.65 V a second. While the anode goes up, the charge of
  its output capacitor is read as 7 mA of anode current; on the way down the
  capacitor feeds the tube, and as much of its current is missing.
* **Anode-current ranges** with the firmware's hysteresis band, in which the
  same current is legal on either range: the application must take the range
  from the reported flag, never from the value. The frame that changes the
  range is not told, and an answer waits for the next one. The relay of the
  ranges switches the limiter of the anode supply too: 30 mA on the lower
  range, 300 on the upper.
* **Protection.** What tripped goes at once, the rest in turn, a quarter of a
  second a step: the screen, the anode, the grid to its lock with the first
  anode, the heater. The error stands until the knob is turned; meanwhile
  commands are obeyed, the anode trips no second time, the screen and the
  heater do. Only an overheat passes by itself. With the first step the
  firmware sends a copy of its display that nobody asked for: 75 characters
  without a semicolon, glued to the answer of whatever was asked meanwhile.
* **One heater supply with two setpoints**: the heater goes to the one that is
  set, its voltage or its current, and the other reading is what the tube
  makes of it. With both set the two loops undo each other and the heater
  stays where it stood. A current the heater does not draw within the 15 V of
  the supply runs the supply out.
* **The commands**: a setpoint is applied when the same one arrives twice in a
  row, `!` and `?` start a new command in any state, a name it does not know is
  dropped without a word, and more than an output can give is taken for the
  most.
* **The rest state of the firmware**: after a power cycle and after the socket
  is changed every supply is at zero and the grid stands at its most negative
  bias (−24 V) — a tube just put in the socket is cut off, not wide open.
  Choosing another tube for the socket switches the supplies off, which the
  instrument does not do.

The tube:

* **Cathode emission** with a finite reserve, sized by the power of the heater:
  a tube is space-charge limited until the cathode cannot supply what the field
  asks for, after which anode and screen share what there is. Wear moves the
  knee into the heater sweep, which is what the Health test's deep emission
  mode looks for.
* **A cathode that is later than its heater**: a tube is not ready with its
  heater, and it still conducts for some seconds when that is off.
* **The heater of the card**: the tube of a type is heated as its tester card
  heats it — by voltage, or by current for a tube of a series string (PCC84,
  PCL86) — and draws its nominal current there. A tube without a card is
  heated as its data sheets say, and its cathode is sized for the first
  operating point they print.
* **The contacts of the anode**: a tube with one anode has it on the first
  contact of the tester, a double triode a system on each, a triode-pentode its
  triode on the first and its pentode on the second. The contact that is not
  selected is open: a pentode measured there is fed by its screen alone, and
  the screen takes the whole cathode current.
* **Resistor heating**, optionally: the resistance rises as the resistor
  warms, with a lag, so the later points of a calibration differ from the
  first — which is the effect worth reproducing, and the one a fit cannot
  absorb.

## What it does not prove

* **Nothing about the electronics.** Ripple, noise coupling, earth loops, the
  compression at the top of the lower range — none of that is here. A program
  that passes every scenario can still be wrong on the bench.
* **Only one tester.** The figures are those of the reference instrument with
  its firmware; another may read low at other voltages. How fast an output
  falls that a protection has cut off was not measured.
* **Nothing about the first two seconds.** A tester that has just been switched
  on shows its greeting for as long and answers nothing; the simulated one
  answers at once.
* **Nothing about a real tube.** The physics is the project's own models of
  catalogued types. Gas, leakage, a cathode-to-heater short, a
  grid-emission fault: not modelled, and the Health test's own limits are
  documented in [FEATURES.md](FEATURES.md). Nor does the tube warm up by its
  own power: while a Health test holds it at its point its current stands.
* **Nothing about the firmware.** Its arithmetic and its shut-down are written
  here once more; that the figures are still those of its source is checked by
  a test, that the source is right by the firmware's own checks beside it.

## Automated scenarios

Scenarios drive the real application code — the real serial class, the real
scan runner, the real Health test — against the simulated instrument. They
go on past the measurement, too: the plots of every tab, the working line
in each tube mode on each output circuit, the optimizer and its Pareto
front, a population of tubes matched in the Compare tab, and the trip out
through CSV, uTracer files and the PDF report and back in again.

```python
from lm19.protocol import LM19Serial
from lm19.constants import SIMULATED_PORT
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase

own = SimulatorSession()
with virtual_timebase(own) as clock:
    own.insert("EL84", "L1")
    link = LM19Serial(SIMULATED_PORT)
    link.ser = own.open_port()
    ...                      # preheat, scan, Health, calibration — the real thing
    print(f"{clock.now:.0f} s of simulated time")
```

`virtual_timebase` is what makes this fast. A simulated clock for the
instrument alone would not help: a scan's minutes are spent in the waits
the *application* performs. Inside the block, those waits advance the
simulated clock instead of costing seconds — and nothing is skipped, since
the settle loop still loops and the verify still verifies. A scan with the
real configured settle times, 74 points, takes three minutes of simulated time
and well under a second of real time.

It is for automated runs only: it replaces functions in the `time` module
for the whole process, which is intolerable while somebody is clicking
around a live window. The panel's own timing controls are the ones for
that.

To see the application itself run against the simulator:

```
py tools/sim_gui_check.py          # scans in all three modes, writes plots
py tools/sim_gui_check.py --show   # with a window on the screen
```

It scans, walks every plot tab, lays the working line over the measured
family, runs the optimizer, compares the runs against each other and
writes a PDF report, photographing each step.

Without a window, Qt has to be told where the fonts are or it paints
every string as an empty box — the tool points it at the system font
directory, and so does the test suite. A picture that comes out with
labelled axes is the sign that it worked.

## Where it lives

```
lm19/simulator/
  tube.py          a specimen of a catalogued type: emission, wear, systems
  occupant.py      what else can sit in the socket — the resistor
  firmware.py      the arithmetic and the figures of the firmware
  supplies.py      how fast the outputs move, and the cathode
  readings.py      what is made of a frame: as the tester does, or without fault
  device.py        the instrument: frames, ranges, protection, its journal
  faults.py        what the instrument can be told to get wrong
  protocol_sim.py  the wire: commands, replies, snapshot, the wire log
  session.py       the one instrument of the process
  timebase.py      one clock for the instrument and the application's waits
app/simulator_panel.py   the panel
```
