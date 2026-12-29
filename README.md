# AVT5229 Tube Tester GUI

Python GUI application for the LM19 (AVT5229) vacuum tube tester.  
Communicates with the device over COM port.

The tester has to run the firmware from
[AVT5229-Firmware](https://github.com/Muhaarnox/AVT5229-Firmware), 1.16.Y.12 or
newer: the stock one takes no commands from a computer. Without a tester the
application runs on a simulated one (port `SIM`).

> **High voltage.** The tester puts up to 300 V on the tube, its socket and the
> test leads. Keep your hands off them while a run goes on, and make sure that
> the voltages are off before you change a tube or a wire: the program takes
> them off after a run, but it cannot do that over a broken link. You use the
> instrument and this program at your own risk.

![Measure tab — I-V curve family with load line](docs/images/screenMeasure.png)

## What it does

- **Trace a tube automatically** — sweep Ua/Ug1/Ug2 into full I-V curve
  families, with stabilization, protection limits and optional adaptive
  refinement around the knee. → [Measure Tab](#measure-tab)
- **Judge whether a tube is still good** — a quick health test measures S/R/K
  and emission and turns them into a verdict against the type's nominals,
  with per-tube history. → [Health Tab](#health-tab)
- **Match tubes into pairs and quads** — by operating-point parameters
  (Ia/S/R) or by whole-curve similarity, with amp-class weighting and a
  printable matched-set certificate. → [Health Tab](#health-tab),
  [Compare Tab](#compare-tab)
- **Design an amplifier stage on the measured tube** — load lines and working
  lines for SE, SE-transformer, cathode-follower and push-pull (incl.
  ultralinear), distortion by three methods, and a multi-parameter optimizer
  that returns a Pareto front of THD vs Pout. → [Amplifier Tab](#amplifier-tab)
- **Cross-check the analysis and export the design** — fit a SPICE model
  (Koren / Dempwolf / Reefman), verify the stage by running it through
  LTspice, and export the `.sub` model plus ready-to-simulate schematics.
  → [Amplifier Tab](#amplifier-tab), [Export Formats](#export-formats)
- **Get it on paper and off the bench** — PDF reports and certificates, CSV /
  uTracer import-export, plus manual control and calibration of every channel.
  → [Export Formats](#export-formats), [Calibration Tab](#calibration-tab)

The full breakdown follows.

## Features

- **Works without hardware** — a built-in simulated tester on the `SIM` port, with any tube the reference has a model of in its socket, deliberate faults and a panel to drive it (`docs/SIMULATOR.md`)

### Measure Tab
- **Automated scanning** — full parametric sweep of Ua, Ug1, Ug2 with configurable ranges and steps
- **Two scan modes**: Sweep (independent Ug2) for pentodes/tetrodes and Track (Ug2 = Ua + offset) for triode connection
- **Scan stabilization** — dynamic settle times proportional to voltage change, verification with retries, per-parameter tolerance (Ua, Ug1, Ug2)
- **Ia/Ig2 averaging** — configurable number of interleaved current readings per point (Samples control in UI)
- **Adaptive refine** — optional two-pass scan: coarse sweep then automatic bisection in knee/onset/kink regions (5 physics-based criteria)
- **S/R/K measurement** — transconductance (S), plate resistance (R), amplification factor (K) via 4-point zone method with configurable averaging
- **Heater preheat** — the heater is brought up step by step and given the warmup time you set; a scan waits until the tube is warm
- **Plot types**:
  - 2D plot: Ia(Ua) curves grouped by Ug1, colored by Ug2
  - Transfer plot: Ia(Ug1) for each Ua value, with view presets
    (All / Datasheet / Load line / Custom Ua slices), working-line
    accents, and a PP composite curve
  - Heatmaps: Contour Ia(Ua, Ug1), Gm, Rp, µ, and Pa dissipation maps —
    each with a value colorbar; a **Lock scale** checkbox freezes the
    color levels so two scans become directly color-comparable
  - Curves: parametric plots of Gm/Rp/µ/Ia/Ig2/Pa vs any axis
- **Load line analysis** — visual load line with distortion calculation (HD2, HD3, Pout), Q-point and swing markers
- **Live working line** — the amplifier working line (SE/CF/PP, including the PP class-A→AB kink) follows the amp-panel controls directly on the 2D plot with debounced recompute
- **Ra sweep** — sweep load resistance to find optimal operating point
- **Safety visualization** — Pa_max hyperbola, Ua_max, Ia_max zones on plots
- **Real-time incremental plotting** during scan
- **Save/load** scan settings and measurement results; a failed save opens a recovery dialog (retry / save elsewhere) instead of dropping the data

### Manual Tab
- **Direct parameter control** — set Ua, Ug1, Ug2, Uh, Ih individually with verification
- **Live readings** — Ua, Ug1, Ug2, Uh, Ih, Ia, Ig2, An, Pa in real time
- **Single point measurement** — take individual points with table view and clipboard copy
- **Real-time Ia/Ig2 chart** — dual Y-axis rolling history (60 s), configurable appearance
- **Add manual points to main plot** or save with SRK measurement

### Health Tab

![Health tab — verdict, S/R/K and per-tube history](docs/images/screenTubeHealth.png)

- **Tube health assessment** — automated quick test with SRK + emission measurement
- **Accuracy options** — a hold at the operating point, so that the current has
  settled before it is read; bias servo (S measured at the reference anode current;
  the bias shift itself is a wear-vs-grid-contamination discriminator) and
  deep-emission sweep (Ia(Uh) curve with cathode-reserve knee detection)
- **Planned-steps preview** — the upcoming test plan (Ua/Ug1/Ug2/Uh/Ih per step) is shown before the run
- **Protection dialog** — a protection trip on the way to the operating point or during the hold there shows every measured value, both limits, and likely causes
- **Verdicts** — Strong / Good / Weak / Replace based on configurable thresholds vs tube type nominals
- **Measurement history** — persistent tracking per tube with timestamps
- **Tube matching** — two modes:
  - **Groups** — pair/quad matching by Ia, S, R (tightest-first or minimum-sum pairing; larger groups by the least overall spread or the best group first)
  - **Similar to** — rank tubes by distance from a selected reference
- **Curve-based matching** (Compare sub-tab) — full Ia(Ua) curve comparison with amp-class weighting (A/AB/B)
- **Configurable weights** — auto-switch between pentode (Ia+S) and triode (Ia+S+R) profiles

### Compare Tab
- **Multi-measurement overlay** — load and compare measurements from disk or external JSON files
- **Load entire folders** of measurements
- **Color customization** per measurement series
- **Clean legend semantics** — one solid entry per lamp in its color;
  Ug2 levels as neutral-gray line-style entries (shown only for levels
  enabled in the Ug2 filter panel)
- **Sortable table** by lamp type, ID, name, timestamp, S/R/K values
- **Details panel** with full measurement metadata
- **Export dropdown** — CSV, uTracer (.utd), SPICE (.sub), PDF for checked measurements with combined/separate modes

### Reference Tab
- **Tube reference** — opens wherever a tube is chosen for a measurement, the simulator or a model: search by any name in any script, filters, favourites; the card of a tube with its data-sheet modes, limits, pinout, socket wiring, analogs and local data sheets (`docs/TUBE_REFERENCE.md`)
- **Comparing types** — parameters, pinouts, modes and model curves of two to four tubes side by side
- **Your scans over the reference model** — with S, Ri, µ against the tester card

### Amplifier Tab
- **Amplifier topologies** — SE Resistive, SE Transformer, Cathode Follower, Push-Pull (triode and pentode variants)
- **Distortion analysis** — HD2, HD3, THD via three methods: 5-point Fourier, Chebyshev polynomial, DFT
- **Sweeps** — Ra sweep and amplitude sweep with selectable HD method
- **Three tube models** — Koren, Dempwolf, Reefman with fitting dialog and visual comparison
- **Ultralinear mode** — configurable UL tap percentage for PP pentode circuits
- **Optimizer** — three-phase (grid sweep → swing sweep → Pareto refinement via Nelder-Mead), configurable targets (min THD, max Pout, balanced) and constraints (Pa_max, Pout_min, THD cap, PP class-A power threshold); PP UL tap sweep over historical presets or a custom range
- **Pareto front visualization** — THD vs Pout trade-off plot
- **LTspice verification** — on-demand batch simulation of the analyzed circuit (Verify button): THD/HD2..HD9 from `.four`, average Ia from `.raw`, optional amplitude sweep and two-tone IMD; selectable fitter (Auto/Koren/Dempwolf/Reefman), engine vs LTspice side-by-side table
- **Grid current headroom** — Dempwolf Ig1 model for class A2 limit detection
- **Average Pa under signal** — numerical integration over sinusoidal cycle
- **SPICE export** — .sub subcircuit + .asy symbol + test/amplifier .asc schematics for LTspice

### Calibration Tab
- **Calibration wizard** — step-by-step calibration of all channels (Ua, Ug1, Ug2, Uh, Ih, Ia, Ig2);
  SET corrections are auto-derived from READ. Voltages against a multimeter;
  currents against a load resistor with the tester's own calibrated Ua/Ug2 (or
  an external voltmeter) as the reference, each Ia range on its own and the
  two ranges stitched together at the switch-over
- **Gain/offset coefficients** — stored in `config/calibration.json`
- **Feedforward** — SET corrections pre-correct every working-point command,
  READ corrections apply to every measurement (see `docs/CALIBRATION_GUIDE.md`)

### Export Formats
- **CSV** — flat table or parameter matrix, configurable separator, optional computed columns (Pa, Pg2, Ik)
- **uTracer (.utd)** — compatible with uTracer3 GUI, ExtractModel, Load Line Tool
- **SPICE (.sub)** — Koren/Dempwolf/Reefman models fitted to measured data (LTspice/ngspice compatible)
- **LTspice schematics (.asc)** — test circuits and amplifier circuits (SE, SE transformer, CF, PP)
- **PDF report** — A4 report with an options dialog (section checkboxes, Full/Brief presets), print-resolution plots, S/R/K ±%, quality, scan settings, distortion analysis; document language set by `config/app.json:report_language` ("" = English, unknown code → English with a log warning)
- **Amplifier PDF report** — results panel, harmonic spectrum, THD/Ra/Pareto plots, and the LTspice verification table (batch `.tran`/`.four` of the analyzed circuit; amplitude sweep and two-tone IMD options)
- **Matched pair/quad certificate** — PDF for a matched group from the Health Match panel or the Compare tab (Ia/S/R or curve-match basis, any report language)

### Import Formats
- **CSV** — auto-detect separator and column mapping, supports various tube tester formats
- **uTracer (.utd)** — output and transfer curves, auto-guess metadata from filename
- **CurveTraceData (.dat)** — imports raw pypsucurvetrace data (Ua/Ug1/Ia), skips limiter-clamped rows

### General
- **Lamp database** — dozens of tube types with configurable parameters, scan ranges, and device limits
- **COM port management** — auto-selection, connection check, trace logging
- **Live parameter polling** — configurable interval
- **Plot customization** — line width, colors, legend, axis limits, hover tooltips with snap-to-curve
- **Internationalization** — runtime-switchable UI language; locales are auto-discovered from `locales/*.json` (English is the fallback for missing keys), so adding a translation file requires no code changes
- **Parameter debug logging** to file
- **Application version** — shown in the window title and in the footer of every generated PDF (scan report, amplifier report, matched-tubes certificate); defined in `lm19/version.py`

## Setup

Requires **Python 3.12+**. Developed and tested on Windows 10; other systems
have not been tried. Runtime dependencies (PySide6, pyqtgraph,
pyserial, numpy, scipy, networkx) are listed in `requirements.txt`; test tooling
(pytest and plugins) in `requirements-dev.txt`.

Installing into a virtual environment is recommended — the runtime
dependencies are large.

1. Install dependencies:
   ```
   python -m pip install -r requirements.txt
   ```
   For development/testing:
   ```
   python -m pip install -r requirements-dev.txt
   ```
2. Run the app:
   ```
   python -m app.main
   ```

## Tests

```bash
python -m pytest tests/ -v
```

Smoke tests (fast critical-path subset):
```bash
python -m pytest tests/ -v -m smoke
```

## Project Structure

```
.
├── app/                  # UI layer (PySide6) — tabs, dialogs, workers, plotting
├── lm19/                 # core logic (no Qt) — scan, models, amplifier, optimizer, I/O
├── config/               # JSON configs + LTspice templates
├── locales/              # UI translations (*.json, auto-discovered; en = fallback)
├── measurements/         # saved measurements (override via config/app.json)
├── health_measurements/  # health test results
├── external_sources/     # local copies of external data and theory references
├── tests/                # pytest suite
├── docs/                 # technical documentation (see Documentation section)
├── tools/                # maintenance & benchmark utilities (see Tools section)
└── i18n_setup.py         # t(), setup(locale), locale discovery
```

## Configuration

Full reference: `docs/CONFIG_REFERENCE.md`.

| File | Purpose |
|------|---------|
| `config/app.json` | General settings (locale, serial, logging, UI defaults) |
| `config/device.json` | Hardware limits (max voltages, currents) |
| `config/scan.json` | Scan parameters (settle, verify, averaging) |
| `config/srk.json` | SRK measurement parameters |
| `config/health.json` | Health thresholds, matching weights and config |
| `config/calibration.json` | Calibration coefficients (gain/offset per channel) |
| `config/lamps.json` | Lamp database (nominals, topology, scan ranges, limits) |
| `config/lamp_limits.json` | Where the limits of the lamp database are from: data sheet and page per tube |
| `config/tube_params.json` | Reference sets: tube models and interelectrode capacitances |
| `config/tube_catalog.json` | Tube reference: names, pinouts, data-sheet modes |

### Measurements

Saved as JSON files in `measurements/<lamp_type>/<lamp_id>__<timestamp>__<name>.json`. Each file contains scan settings, zone definition, S/R/K results, and raw measurement points.

Health measurements are saved separately in `health_measurements/<lamp_type>/`.

These roots are configurable via `config/app.json`:
- `measurements_dir` — defaults to `"measurements"` (relative to the application root)
- `health_measurements_dir` — defaults to `"health_measurements"`
- `health_refs_dir` — defaults to `"config/health_refs"`; holds the Tube Health
  reference set (`type/` and `personal/` subtrees)

Absolute paths are used as-is; relative paths resolve against the application root. The directory is auto-created on first use with a one-shot WARNING in the log.

## Documentation

User guides:

| Document | Description |
|----------|-------------|
| `docs/FEATURES.md` | Comprehensive feature list with all tabs |
| `docs/AMPLIFIER_GUIDE.md` | Amplifier tab operation and theory |
| `docs/PLOTS_GUIDE.md` | Plot types and interpretation |
| `docs/TUBE_REFERENCE.md` | The tube reference: search, card, pinouts, comparing types, data files |
| `docs/CONFIG_REFERENCE.md` | Configuration files reference |
| `docs/CALIBRATION_GUIDE.md` | Calibrating the device: wizard walkthrough, verification, limits |
| `docs/SIMULATOR.md` | The built-in simulated tester: running the application without hardware |

Theory and methods:

| Document | Description |
|----------|-------------|
| `docs/SCAN_LOGIC.md` | IV-scan algorithms and sweep modes |
| `docs/AMPLIFIER_CALCULATIONS.md` | Amplifier calculation formulas |
| `docs/AMPLIFIER_THEORY_APPENDIX.md` | Theory and equations |
| `docs/SPICE_KOREN_MODELS.md` | Koren SPICE model theory |
| `docs/DEMPWOLF_EXTENDED_MODEL.md` | Dempwolf extended pentode model |
| `docs/TUBE_MODELS_COMPARISON.md` | Model comparison methodology |

For developers:

| Document | Description |
|----------|-------------|
| `docs/TESTING_SMOKE.md` | Smoke tests, developer tools, checks against LTspice |

## Tools

- `tools/extract_lamps.py`, `tools/sync_tdsl_limits.py`, `tools/revise_lamp_params_from_tdsl.py` — how the lamp database was first made: lamp definitions from the firmware source (`TTesterLCD.c`), limits and operating points from TDSL. The files have been corrected against the data sheets since, so each tool refuses to overwrite them without `--force-overwrite`
- `tools/refit_reference_models.py` — makes the Koren sets of `config/tube_params.json` again from the data sheets and measured curves, and prints each against the points of its sheet; changes no file
- `tools/parse_tubelib.py` — parses TubeLib.inc SPICE library into structured data
- `tools/compare_models.py` — compares the production tube fitters (Koren, Dempwolf, Reefman — the latter picks the better of Derk/DerkE) against measured data. Run without args to list available tube types; pass type names to filter, or `--all` to process every type
- `tools/fit_benchmark.py` — benchmarks the three fitters on all converted test datasets (`python tools/fit_benchmark.py [filter] [--real] [--no-ref]`)
- `tools/optimizer_benchmark.py` — wall-clock benchmark of the amplifier optimizer hot paths
- `tools/bench_optimizer_hd_methods.py` — speed vs physics comparison of HD methods (5point/chebyshev/auto/dft) on real pentode data
- `tools/refine_efficiency.py` — measures adaptive-refine point savings vs approximation error on synthetic pentode scans
- `tools/working_line_bench.py` — performance gate for the live working-line render path
- `tools/koren_knee_research.py` — computes the EL84 reference-calibration anchors (single source for the calibration pin tests)
- `tools/ul_cheb_vs_dft.py` — regenerates the UL Chebyshev vs DFT equivalence table
- `tools/run_suite.py` — the whole suite in two steps, the tests that start LTspice after the others; `tools/run_checked.py` — tests started only where the computer has room for them (Windows); `tools/low_priority.py` — any command below normal priority
- `tools/sim_gui_check.py`, `tools/ui_check/`, `tools/trip_check/` — drive the application on the simulated tester: pictures of its tabs, and scans through protection trips, stops and a dead line
- `tools/scan_safety_matrix.py` — what a scan and the S/R/K after it put a tube through, on the simulated tester
- `tools/stage_windings_table.py` — what the windings of the output transformer do to a stage, as a table; `tools/screen_settled_check.py` — a bypassed screen resistor under a sustained signal, checked against LTspice
- `tools/mutation_audit.py` — breaks the code on purpose to see whether a test notices

## Tube Models

Three tube model fitters, all implementing `TubeModelProtocol`:

| Model | Module | Description |
|-------|--------|-------------|
| Koren | `lm19/tube_sim.py`, `lm19/koren.py` | Classic SPICE model, LTspice export |
| Dempwolf | `lm19/dempwolf.py` | Extended model with improved knee |
| Reefman | `lm19/reefman.py` | Extended model |

SPICE export generates `.sub` subcircuit + `.asy` symbol + test/amplifier `.asc` schematics.
Templates in `config/templates/` cover 8 amplifier circuits (SE/SE-xfmr/CF/PP × triode/pentode) and a test circuit for each kind of tube.

## External Data Sources and Theory References

### Data Sources

- **Manufacturers' data sheets**
  https://frank.pocnet.net/sheets/ (Frank's Electron Tube Data Sheets), https://eandc.ru (Soviet handbook pages), https://www.jj-electronic.com
  The nominal values and limits of `config/lamps.json`, the modes and pinouts of `config/tube_catalog.json`, the level of the reference models. The sheet, the page and the address of a limit are in `config/lamp_limits.json`, of a mode or a pinout in the catalogue.

- **TDSL (Duncan Tube Data Sheet Locator)**
  https://tdsl.duncanamps.com/show.php?des=...
  Used by the first sync and revision tools; the shipped values follow the data sheets.

- **TubeLib.inc (Reefman's ExtractModel library) and Tube_IM.lib (Next-Tube)**
  https://www.dos4ever.com/uTracer3/TubeLib.inc, https://next-tube.com/libs.php
  The shape of the curves of the reference models.

- **Norman Koren model/data sources**
  https://www.normankoren.com/Audio/Tube_params.html
  https://www.normankoren.com/Audio/Tuparam.zip
  https://www.normankoren.com/Audio/Tubemods.zip
  Used for SPICE model theory, fitting references, and converted test datasets.

- **Next-Tube empirical data**
  https://next-tube.com/data.php
  Used as external measured datasets, converted into unified JSON test inputs.

- **loadline_plotter datasets (GitHub)**
  https://github.com/andmarti1424/loadline_plotter
  Digitized datasheet curves for conversion and SPICE fitting validation.

- **pypsucurvetrace / curvetracedata (GitHub)**
  https://github.com/mbrennwa/pypsucurvetrace
  https://github.com/mbrennwa/curvetracedata
  High-density measured curve datasets for conversion and regression testing.

- **Duncan SPICE model library**
  https://duncanamps.com/spicemodels.html
  Additional reference model library.

- **Intusoft VACUUM.LIB reference**
  http://www.intusoft.com
  Historical SPICE library in raw test data corpus.

### Theory and Method References

- **Koren SPICE theory (core model basis)**
  https://www.normankoren.com/Audio/Tubemodspice_article.html
  https://www.normankoren.com/Audio/Tubemodspice_article_2.html

- **Reynolds / Leach tube modeling background**
  S. Reynolds, *Glass Audio* (1993); W. M. Leach Jr., *JAES* (1995)

- **Dempwolf / Reefman extended modeling**
  K. Dempwolf, U. Zolzer (DAFx-11, 2011); Reefman Derk/DerkE (2016)

- **uTracer ecosystem and file format**
  https://www.dos4ever.com/uTracer3/uTracer3.html
  
  
## License and provenance

The code in this repository is released under the MIT license (see
`LICENSE`). The license does not cover the data of others:

- Test fixtures under `tests/spice_test_data/converted/` are derived from
  external measurement datasets, and `raw/etracer_samples/` beside them are
  files of one of these as they were published. The origin of each fixture and
  the terms stated by its source, where it states any, are listed in
  [tests/spice_test_data/SOURCES.md](tests/spice_test_data/SOURCES.md): those
  terms, not the MIT license, govern the fixture data. The `*_datasheet.json`
  set derives from loadline_plotter and is under GPL-3.0
  ([text](tests/spice_test_data/LICENSE-GPL-3.0.txt)); the eTracer files and the
  `*_etracer.json` set are (C) VT52.com, to be shared where no commercial
  interest is involved; the `*_tuparam.json` set derives from the data of the
  Tuparam program of Norman Koren, which he calls free.
- Most reference models in `config/tube_params.json` take the shape of their
  curves, and the Reefman ones their parameters, from TubeLib.inc and
  Tube_IM.lib (see above), which state no terms.

Rights holders may open an issue in this repository and any fixture will be
removed on request.

## Acknowledgments

This project was developed with the assistance of the following AI models: **Claude Opus**, **Claude Fable** (Anthropic)

