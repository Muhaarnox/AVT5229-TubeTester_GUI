# Looking at the application as it runs

Drivers that build the real main window, drive it through its own
controls and workers, and write pictures and text dumps of what it
shows. A test suite says the parts behave; these say what the user sees.

| Driver | What it walks |
|---|---|
| `amp_ui_check.py` | The Amplifier tab: result lines, both analysis plots, the working line on the 2D plot, the export dialog, tooltips — per locale |
| `panel_check.py` | The whole control panel per circuit and tube kind, every tooltip, the optimizer with its Pareto plot, the Top-N dialog and the three ways of applying a point |
| `scan_check.py` | A fresh scan on the simulated instrument in the three tube modes, every display mode of the scanned data, model fits, the amplifier analysis matrix |
| `loaded_check.py` | Previously scanned files: loading, the Compare tab, every display mode, model fits, the analysis matrix, LTspice verification, the PDF report |

## Running

From the application folder, at lowered priority:

    py tools/low_priority.py py -X utf8 tools/ui_check/amp_ui_check.py --locale en
    py tools/low_priority.py py -X utf8 tools/ui_check/panel_check.py --locale en
    py tools/low_priority.py py -X utf8 tools/ui_check/scan_check.py
    py tools/low_priority.py py -X utf8 tools/ui_check/loaded_check.py --only A

Each driver takes `--help`; `--only` picks scenarios. A full run of one
driver takes from a few minutes to half an hour.

## What they guarantee

- **Nothing appears on the screen.** The window is a native one that is
  never shown (the offscreen platform hides real clipping, so it is not
  used where layout matters). Message boxes are intercepted and their
  texts recorded.
- **No user data is touched.** Both measurement stores are redirected
  before the window is built; every run reports how many files landed
  in the redirected store. Test data comes from the fixtures of the
  test suite and from the simulated instrument.
- **Output is generated material.** Everything goes to
  `tmp/ui_check/<driver>/` in the application folder and may be
  deleted at any time.

## Reading the output

Look at the pictures: a dump says a label exists, the picture says
whether it can be read. `log.txt` of a run lists every scenario, the
numbers the panel showed and the intercepted dialogs.
