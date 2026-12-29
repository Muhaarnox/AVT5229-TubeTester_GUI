# What becomes of a protection trip

The protection of the tester may trip at any moment of a run. The tester
then takes its outputs off one after another, keeps its error until somebody
turns its knob, and obeys whatever it is sent meanwhile. These drivers trip
it on purpose, at many moments, and look at what the application does: what
stands on the tube, what the user is told, what is measured afterwards and
what is saved.

Nothing here needs an instrument: everything runs on the simulated tester
(`SIM`), and no port is opened.

| Script | What it does |
|---|---|
| `scan_trips.py` | Trips a scan at many moments of it, in the three tube modes and by the protection of the anode and of the screen, for every answer to the question the run asks. No window, simulated time |
| `wizard_trips.py` | Trips the tester every few milliseconds of what a user does in the calibration wizard: the page opens, "Measure", "Back", the stitch of the current ranges. The real wizard, simulated time |
| `window_trips.py` | Two dozen scenarios in the real main window, in real time: a trip, a dead line, a short that stays, "Stop" and the emergency stop at the worst moments, a heater the run has not switched on itself |
| `tripping_tester.py` | The tester behind all three: the simulated one, with the shut-down of the firmware after a trip |
| `headless.py` | Qt without a screen, for the two drivers with windows |

## Running

From the application folder, at lowered priority:

    py tools/low_priority.py py -X utf8 tools/trip_check/scan_trips.py
    py tools/low_priority.py py -X utf8 tools/trip_check/wizard_trips.py
    py tools/low_priority.py py -X utf8 tools/trip_check/window_trips.py
    py tools/low_priority.py py -X utf8 tools/trip_check/window_trips.py dead-line short

The scan takes half a minute, the wizard three (`--step-ms 130` for a quick
look), all the scenarios of the window eleven; `--list` names them. Each of
the scripts takes `--help`.

When to run them: after a change to how a scan, the wizard or the emergency
stop commands the outputs, learns of a trip or goes on after one.

## Reading the output

The exit code is 1 when something went wrong, and the line says what: a
voltage on the tube while a question waits for its answer, a voltage sent
over an error that was known, a point that is not what the tube draws
there, a page that says nothing of the trip. What each driver holds the
application to is at the top of its file.

Three things are told and are no fault. A command that was on the line when
the tester tripped is obeyed, and its voltage is on until the run finds out
or the shut-down takes it off: a second at most. A trip has a price in
points: the curve it came in, and the rest of the sweep when it came on the
way into a curve. And nobody takes a voltage off over a dead line: what
stood on the tube stays until the line is back, and has to be off within six
seconds of that, with the question still open.

`window_trips.py` writes into `tmp/trip_check/` in the application folder
(generated output, may be deleted at any time) and nowhere else: the stores
of measurements, the look of the window and the calibration are replaced
before the window is built. Two runs of it at once need two copies of the
application: from one folder they write into the same stores, and one reads
the other's files as its own.

## What it does not prove

The tester here is a model. Its shut-down follows the source of the firmware
(`TTesterLCD.c`) step by step: when that changes, compare the figures at the
top of `tripping_tester.py`. The tube is one of the application's own models,
and a trip comes because the script says so. How fast a real output falls,
and what a real short does, only the instrument can show.
