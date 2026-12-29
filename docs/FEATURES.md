# LM19 Tube Tester — Features Guide

This document describes all graphs, analysis tools, and export features available
in the LM19 tube tester application.

---

## Table of Contents

- [Graphs](#graphs)
  - [2D — Ia(Ua)](#2d--iaua)
  - [Transfer — Ia(Ug1)](#transfer--iaug1)
  - [Contour — Ia(Ua, Ug1)](#contour--iaua-ug1)
  - [Gm/Rp/µ — Heatmaps](#gmrpµ--heatmaps)
  - [Pa Map — Power Dissipation](#pa-map--power-dissipation)
  - [Curves — Universal Parameter Plot](#curves--universal-parameter-plot)
  - [Real-time Ia/Ig2](#real-time-iaig2)
  - [Compare Plot](#compare-plot)
- [Overlays & Limit Zones](#overlays--limit-zones)
  - [Pa Max Hyperbola](#pa-max-hyperbola)
  - [Ua Max Zone](#ua-max-zone)
  - [Ia Max Zone](#ia-max-zone)
  - [Load Line](#load-line)
- [Analysis Tools](#analysis-tools)
  - [S/R/K Measurement](#srk-measurement)
  - [5-Point Distortion (HD2/HD3)](#5-point-distortion-hd2hd3)
  - [Ra Sweep Analysis](#ra-sweep-analysis)
  - [IMD (Intermodulation Distortion)](#imd-intermodulation-distortion)
  - [Global Negative Feedback (NFB)](#global-negative-feedback-nfb)
  - [Tube Quality Score](#tube-quality-score)
  - [Amplifier Analysis Tab](#amplifier-analysis-tab)
  - [Tube Simulator (tube_sim.py)](#tube-simulator-tube_simpy)
- [Comparison & Matching](#comparison--matching)
  - [Matching Delta Analysis](#matching-delta-analysis)
  - [Aging Trend](#aging-trend)
- [Export](#export)
  - [PDF Report](#pdf-report)
  - [SPICE Model Export](#spice-model-export)
  - [CSV Export](#csv-export)
  - [uTracer Export](#utracer-export)
  - [JSON Measurements](#json-measurements)
  - [Compare Tab — Multi-Export](#compare-tab--multi-export)
- [Import](#import)
  - [CSV Import](#csv-import)
  - [uTracer Import](#utracer-import)
  - [CurveTraceData Import](#curvetracedata-import)
  - [eTracer Import](#etracer-import)
- [Manual Tab](#manual-tab)
- [Tube Health](#tube-health)
  - [Quick Health Test](#quick-health-test)
  - [SRK Measurement (Health)](#srk-measurement-health)
  - [Emission Test](#emission-test)
  - [Reference Sources](#reference-sources)
  - [Plan Settings](#plan-settings)
  - [Steps / Measurement Points Table](#steps--measurement-points-table)
  - [Health History](#health-history)
  - [Tube Matching](#tube-matching)
  - [Data Storage](#data-storage)
- [Calibration](#calibration)
  - [Calibration Tab](#calibration-tab)
  - [Calibration Wizard](#calibration-wizard)
  - [Manual Edit](#manual-edit)
  - [Live Readings](#live-readings)
  - [Calibration Data](#calibration-data)
- [Scan Settings](#scan-settings)
- [Simulated Tester](#simulated-tester)
- [Tube Reference](#tube-reference)
- [Scan Stabilization](#scan-stabilization)
  - [Dynamic Settle](#dynamic-settle)
  - [Verification with Retry](#verification-with-retry)
  - [Per-Parameter Configuration](#per-parameter-configuration)
  - [Ia/Ig2 Averaging (Samples)](#iaig2-averaging-samples)
  - [Pg2 (Screen Grid Power) Protection](#pg2-screen-grid-power-protection)
  - [The Anode Current Range of the Instrument](#the-anode-current-range-of-the-instrument)
  - [Safe Down-Sweep (Pentode Mode)](#safe-down-sweep-pentode-mode)
  - [Adaptive Refine (Two-Pass Scan)](#adaptive-refine-two-pass-scan)
  - [When a Scan Stops and Asks](#when-a-scan-stops-and-asks)
  - [The Heater of a Run](#the-heater-of-a-run)

---

## Graphs

### 2D — Ia(Ua)

**Tab:** `2D` on the main Measure screen.

Output characteristics of the tube. Shows anode current (Ia, mA) vs anode
voltage (Ua, V). Each curve represents a fixed grid voltage (Ug1). Color
encodes the screen grid voltage (Ug2) using the viridis colormap.

**Ug2 display modes:**
- **Ug2 as color** — continuous colormap by Ug2 value (default).
- **Ug2 families** — each Ug2 value as a discrete color with legend.

**Ug2 display filter:** A checkable combo box (`ug2_display_combo`) selects
which Ug2 values are visible on the 2D, Transfer, and Curves plots, the list of
the lamps (`lamp_display_combo`) which measurements: a curve is seen while both
leave it ticked, and the labels, the legend lines, the colour scale and the
marker go with the curves (`app/plotting/line_filters.py`). Toggling
checkboxes is instant — all curves are pre-rendered and their visibility is
switched without recomputation or re-drawing. The filters have no effect on
Contour, Gm/Rp, and Pa map plots (these use the separate `ug2_calc_combo`
for single-slice selection).

**Ug2 level for calculation** (`ug2_calc_combo`, "calc:"): the one
measured screen level the maps and the amplifier analysis read. Until
somebody chooses a level, the list stands on the level nearest to the
catalogue screen voltage of the tube whose data are shown — the tube of
the series, not the tube selected for the next run; the highest level
where the catalogue names none (`grids.level_to_start_with`). It does
not stand on the lowest level, which the list begins with: a power
pentode is all but cut off there, and an analysis of that slice
describes no stage anybody would build. A running scan brings its
screen levels one by one, and the list follows them by the same rule. A
level somebody chose — the user, a settings file, an applied optimizer
point — stays for as long as the data have it; when it is gone, the
list returns to the catalogue rule. The comparative report draws a scan
of several levels at the level found by the same function.

**Overlays:** Pa max hyperbola, Ua/Ia max zones, load line (see below).

### Transfer — Ia(Ug1)

**Tab:** `Transfer` on the main Measure screen.

Transfer characteristics. Shows anode current (Ia, mA) vs grid voltage
(Ug1, V) for each anode voltage. Each curve is a fixed Ua.

The slope of each curve is the transconductance S = dIa/dUg1 (mA/V).

**Rendering:** Transfer is drawn the way Curves is (`FamiliesDrawing`), always
Ia over Ug1 (`PlotRenderer.render_transfer`).
Data is grouped by `series_id` (like Curves), not by `(lamp_type, lamp_id)`:
the same lamp in two modes (e.g. triode-connected and pentode) is two
families of curves.

**The stage of the amplifier panel:** with the load line switched on, its
points, the rest point and the shaded swing (for a pair also the composite curve)
stand over the curves here and, with Y=Ia over X=Ug1 or Ua, on the Curves plot. It
is a layer of its own and follows every change of the panel. With a cathode winding
the points stand at the grid-to-cathode voltage, as the curves do, not at the drive.
Where the swing goes past the last curve its ends are not drawn: the panel says that
there is no room for it. A stage computed on a tube model has them where the model does.

**Color coding:**
- by the `Ug2 mode` switch, as on the 2D plot. `Ug2 as color` — colour is the
  screen voltage (viridis), of one measurement and of several; those shown from
  Compare are told apart by the style of their lines. Tubes without a screen, or
  with it on the anode, have a colour each.
- `Ug2 families` — a colour for each screen voltage of one measurement; of
  several, colour is the tube, with a shade for each screen voltage.

**Ug2 display filter:** Shares the same Ug2 display toggle as the 2D plot:
toggling its checkboxes instantly shows/hides the corresponding curves
without recomputation.

**View presets & Ua filter:** The `View` combo selects which Ua slices
are shown: All / Datasheet (a few spread slices; a slice at an anode
voltage of zero is left out — with nothing on its anode a tube draws
nothing, and most scans start at zero) / Load line (slices
near Ub) / Custom (checkable Ua combo). Only the chosen slices are drawn —
several measurements of thirty slices each would take most of the time for
what nobody sees; one chosen later is drawn then. The list of the slices is one for
all the measurements on the plots, hidden ones too: a tube not taken at a voltage of
the list gives the points between its own. With the working line active,
accents are applied: the slice nearest Ub is labeled `≈Ub`, curves
outside the signal swing are dimmed, and the dynamic curve gets a halo. Another Ub
moves the label and the slices of `Load line` once its field is left alone.

**PP composite:** For push-pull analysis a folded composite transfer
curve Ia_comp(Vg) = Ia_A(Vg) − Ia_B(2·bias−Vg) is drawn (solid direct
branch + dashed mirrored branch) — the gap between branches visualizes
even-harmonic cancellation.

**Use cases:**
- Visual evaluation of transconductance (S).
- Comparing linearity at different operating points.
- Tube matching assessment via overlay.

### Contour — Ia(Ua, Ug1)

**Tab:** `Contour` on the main Measure screen.

Color intensity map of Ia across the Ua/Ug1 plane for a selected Ug2 slice.
Bright areas = high current, dark = low current. The second line of the title
of a map names the measurement (with several on the plots) and the screen
voltage its points were taken at; a map without a picture says why.
When load line is active, Q-point and swing endpoints are shown as markers.

**Controls:**
- `Ug2: … calc:` of the plot options — the screen level the maps are drawn
  for, one of those the series of the `Lamps: … calc:` list was measured at.

### Gm/Rp/µ — Heatmaps

**Tab:** `Gm/Rp/µ` on the main Measure screen.

Left plot: **Gm** — transconductance map: Gm = dIa/dUg1 (mA/V).
Right plot: **Rp** or **µ** — switchable via combo above the plot.

- **Rp** — plate resistance: Rp = dUa/dIa (kΩ).
  Where a curve FALLS with the anode voltage (the kink of a tetrode, a drift of
  the reading) the cell is empty: there is no ordinary resistance to show.
- **µ** — amplification factor: µ = Gm × Rp (dimensionless).

Color intensity indicates the magnitude. Axes: Ua (V) vs Ug1 (V).
Tooltip shows the primary value + Ia at cursor position.
µ tooltip additionally shows Gm and Rp components.
When load line is active, Q-point and swing path are overlaid.

**Colormap selector** — the **Colormap** list of the View window
switches the color scheme of all heatmaps: viridis (default), plasma,
inferno, magma, cividis. The colormap change also re-luts every heatmap
colorbar and the Ug2 colorbars of the 2D, Transfer and Curves plots.

**View window** (the **View…** button of Plot Options) — a window that
stays open beside the plots and holds how the 2D, Transfer and Curves
plots are drawn: line width, the line style of the first overlay,
markers (size, hollow, every N-th point), curve labels (on/off, detail, level
naming), the palette of the tubes (standard / colour-blind safe /
greys), the colormap and its cut for print, the lock of the map scales,
grid density, text size, the legend (hide, corner, measurement names),
a preview in greys, and three presets — *Screen*, *Print, colour*,
*Print, black-and-white*. Every choice is applied at once
(`PlotStyleDialog.changed` → `PlotManager.apply_look` →
`PlotRenderer.apply_look`); the look itself is the frozen dataclass
`lm19.plot_look.PlotLook`. The window opens with the defaults of
`config/view.json` (fields `view_*` of the config, checked by
`lm19.plot_look.view_defaults`) and its reset returns to them; **Save
as defaults** writes the current choices there
(`app_config.save_view_settings` — the only config file the program
writes; `config/app.json` is read only). Curve labels keep off the
legend (`CurveLabels.avoid`). See PLOTS_GUIDE.md, “The View window”.

**Colorbars & Lock scale** — every heatmap (Contour, Gm, Rp, µ, Pa)
shows a value colorbar with its unit label; bars follow autoLevels on
each render and hide when the map has no data. The **Lock map scales**
checkbox (the View window) freezes the current levels of all maps, making two
scans directly color-comparable; unchecking re-renders with autoLevels.
Note: the Rp/µ scales run between the 5th and the 95th percentile of the map;
the maps and the hover tooltips hold the values as computed.

### Pa Map — Power Dissipation

**Tab:** `Pa map` on the main Measure screen.

Heatmap of anode power dissipation Pa = Ua × Ia (W). Bright areas indicate
high dissipation. If a Pa_max limit is set, a contour line marks the safe
operating boundary; its label gives the limit and the tube it is of.
Tooltip shows Pa + Ia at cursor.
When load line is active, Q-point and swing path are overlaid.

**Use cases:**
- Visualizing the safe operating area.
- Identifying hot spots in the operating space.
- Checking Pa at Q-point vs Pa_max limit.

### Curves — Universal Parameter Plot

**Tab:** `Curves` on the main Measure screen.

A single large plot with selectable Y-axis parameter and X-axis variable.
Replaces the former dedicated Ig2 tab and extends functionality with
derived parameters and flexible axis combinations.

**Y-axis options:** Gm, Rp, μ (mu), Ia, Ig2, Pa, Pig2, Ia/Ig2 ratio.
**X-axis options:** Ua, Ug1, Ug2 (Ug2 only for raw parameters).

**The stage of the amplifier panel** is drawn over the curves of Ia, as on the
Transfer plot.

**Multi-Ug2 support:** Shares the Ug2 display toggle with 2D and Transfer.
All Ug2 groups are pre-rendered with distinct color palettes; toggling Ug2
checkboxes instantly shows/hides individual groups without recomputation.
When the Y/X axis selection changes, Curves are fully re-rendered and the
Ug2 visibility filter is re-applied.

**Use cases:**
- Viewing Ig2(Ua), Ig2(Ug2), and all other screen grid characteristics.
- Analyzing transconductance (Gm), plate resistance (Rp), and μ across
  the operating space.
- Checking plate dissipation (Pa) and screen dissipation (Pig2) limits.
- Evaluating Ia/Ig2 ratio for pentode safety analysis.

### Real-time Ia/Ig2

**Panel:** Available on the Manual tab.

Live chart of Ia and Ig2 as a function of time (seconds). Updated
continuously while the device is connected. Configurable line colors
and widths.

### Compare Plot

**Tab:** `Compare` tab.

Overlay of multiple saved measurements on a single Ia(Ua) plot. Each
measurement is a separate color (customizable by double-clicking the Color
column). Hovering over curves shows a tooltip with Ua/Ia values.

**Legend:** color and line style are independent axes with separate
entries — one solid entry per measurement in its color, plus
neutral-gray entries per Ug2 level (see below). An entry names the
**lamp** — its type and ID; the name of a measurement is free text
(every unsaved scan is called "scan"), so it names a line only where the
file names no tube. Entries that read alike are told apart by the
**section** of the tube where they were taken on different ones
("ECC82 L2 · 1", "ECC82 L2 · 2"), then by the name of the measurement,
then by their turn (" (2)"). The lists of series of the main window
("calc:" and the Lamps filter) follow the same rule: a series shown
from Compare reads "<lamp ID> · <name>", and two sections of one lamp
shown together carry their section in the legends of the main plots.
The gray Ug2 entries: one per Ug2 level
showing its line style (only for levels enabled in the Ug2 filter
panel, and only when there is more than one level). Measurements whose
Ug2 setpoints differ within the cluster threshold (default 2 V) are
drawn, styled, and filtered as one Ug2 level.

**Controls:**
- `Show on main plot` — sends the rows selected in the table (not the ticked
  ones) to the main Measure tab as overlay curves.
- `Reload measurements` — reads the store again; the ticks and the colours of
  the rows stay, and so do the rows that are not of it: those of external
  files, and a scan the disk has refused.
- `Load external`, `Load folder` — files from anywhere. A single file is
  ticked at once; one that is no measurement is refused with the reason, and
  one loaded again takes the place of its row.
- `Export ▾` — dropdown menu with CSV, uTracer, SPICE, and PDF export for
  checked measurements (see [Compare Tab — Multi-Export](#compare-tab--multi-export)).
- `Line width` spinner — adjusts curve thickness.

---

## Overlays & Limit Zones

These overlays are available on the 2D plot via checkboxes in the Plot
options panel.

The limits are those of the tubes whose curves are in sight. Of the tube chosen
in the window the values are those of the fields, auto-filled from the lamp
configuration; of any other tube, those of its own card. With several tubes on
the plot every limit has its own line with the name of its tube, and nothing is
shaded; a scan under way has its own from its start.

### Pa Max Hyperbola

Draws the hyperbola Pa = Ua × Ia = const on the 2D plot. The red shaded
area above the curve is the danger zone of the only tube on the plot.

### Ua Max Zone

Draws a vertical red line at the maximum anode voltage. The area to the right
is shaded red for the only tube on the plot.

### Ia Max Zone

Draws a horizontal red line at the maximum anode current. The area above is
shaded red for the only tube on the plot. The value is the limit the data
sheet prints, for most tubes that of the cathode current (Ia + Ig2). Where no
sheet prints one, the field goes to the range of the instrument, and the data
of such a tube are drawn without the line.

### Load Line

Draws the DC load line from (Ua=Ub, Ia=0) to (Ua=0, Ia=Ub/Ra). Intersections
with the Ia(Ua) curves show the operating point for each Ug1.

**Parameters:**
- **Ub** — supply voltage (V). Auto-filled from nominal Ua, with Ra and the
  bias of the card, while there are no data to compute a stage on: a lamp
  chosen for the next run leaves the stage of the measured one as it is.
- **Ra** — load resistance (kΩ). Auto-filled from lamp config.
- **Ug1₀** — quiescent grid bias (V) for distortion analysis.
- **Swing** — half-swing amplitude (V). 0 = auto (max symmetric).

When active, the info bar above the plot shows the Q-point parameters
(Ua, Ia, Ug1), HD2/HD3 distortion percentages, and output power.

**Q-point on the plots of its tube:** When load line is active, the Q-point
marker (red dot) and swing endpoints (orange triangles) are shown on the
heatmaps (Contour, Gm, Rp, µ, Pa map) while they are of the tube of the stage. A
connecting line shows the signal path through the operating space. On the
Transfer plot, the swing range is shown as a shaded region between Ug1 min/max
with a dashed Q-point line, while the curves of that tube are in sight.

### Clear Dialog

The **Clear** button opens a dialog listing all data series on the plot
(current scan + overlays from Compare). Each series shows its name — that of
the lists of the plots, with the lamp it is of — and point count. The user can
check individual series for removal or click **Remove All** to clear everything;
the limits that are ticked stay on the empty plot. Unchecked series remain.
Series removal is instant (direct item removal, no full re-render).

### Series Visibility Toggle

The **Lamp display** combo (checkable) controls which series are visible on
the 2D plot. Toggling a checkbox instantly shows/hides the series via
`setVisible()` — no re-render needed. The snap-to-curve marker automatically
filters to only visible series.

---

## Analysis Tools

### S/R/K Measurement

**Panel:** `S/R/K zone` on the main Measure screen.

Measures the tube's key small-signal parameters at the operating point:

| Parameter | Meaning | Unit |
|-----------|---------|------|
| **S** | Transconductance (Steepness) dIa/dUg1 | mA/V |
| **R** | Internal plate resistance dUa/dIa | kΩ |
| **K** | Amplification factor (µ = S × R) | — |

**The zone** is set with the lamp: ±10 V of anode voltage around the point
of its card and 0.4 V of grid bias, with the bias of the card in the middle:
what is measured there stands beside the values of the card. Where the instrument does
not reach that far around the point — a tube specified at 350 V, or at zero
bias, like the triode of an ECL82 — the zone keeps its size and lies inside
the reach. A zone less than 5 V or 0.2 V wide has no slope to measure: the
button says so before anything is switched on.

**Three methods:**
1. **From scan data** (default) — the slopes of the scanned curves at
   the centre of the S/R/K zone, the operating point
   (`slopes_at_zone_centre()`), read the way the amplifier analysis reads
   them at its rest point.
   - All the curves around the point are read together, and a reading
     counts by how near it stands: in full at the point, not at all
     100 V of the anode from it (farther in a sparse scan, nearer where
     a triode is close to its cut-off). The anode is read to a whole
     volt; R of the curve nearest to the point, by the readings in a
     window, went up and down by several per cent with which of them the
     window happened to hold.
   - **A triode, and a pentode with its screen on the anode** — the
     current goes by one voltage: that of the grid and a share, 1/µ, of
     that of the anode, and by about its power three halves. The curves
     are fitted by that law: S is its slope at the point, R follows from
     S and the share. The share may change a little along the curves, as
     that of a real tube does.
   - **A pentode with a screen supply of its own** — S is the slope across
     the grid levels of their currents at the anode voltage of the point,
     by a cubic through two to four of them on each side. For R the curves
     are taken to be of about one shape along the anode, each as high as
     its grid lets it, and to drift: a scan enters a curve at the voltage
     of the screen, goes up from there and then down, and the tube warms up
     meanwhile. (The way is known, so the order the points are kept in does not
     matter: a scan with the refinement on sorts them.) The halves of a curve of a real EL84 miss each other by one
     or two per cent at the screen voltage, which is the point of its card,
     and R read without that was up to twice too high.
   - **±** — how sure the figures are. The same curves are read again
     forty times with the noise of the tester in them (half a volt of the
     anode, 0.02 V of the grid, 0.05 mA or 0.16 % of the current), and
     the line tells how far the figures go apart. Two scans of one EL84
     differ by about as much. R of a small pentode, megohms, may stand
     there with ±100 %: the tester does not see so small a slope.
   - Read at one point, the figures do not depend on how the scan spread
     its readings — an even grid, the short steps under a limit,
     refinement or a finer grid.
   - The `~` mark: the zone holds no reading of the scan, or its centre
     lies on the outermost level the curves give there or at the end of
     them (the slope is then that of one side). A centre beyond the outermost
     level by more than 0.1 V, or past the end of every curve, gives no
     figures: the line says the zone centre is outside the scanned
     curves.
2. **Measured separately (classic)** — measures at 4 corner points after scan
   (checkbox "Measure" in the zone panel).
3. **Measured with sweep (mini-scan)** — sweeps Ug1 from min to max with a
   configurable step, measuring at 2 Ua values for each Ug1 (checkboxes
   "Measure" + "Sweep" in the zone panel).

**Measurement implementation** (methods 2 & 3): `measure_srk()` uses the same
`_set_param_with_settle` and `_read_measurement_point` helpers as `run_scan`,
ensuring consistent settle/verify/averaging behaviour across all measurement
modes.  Each parameter (Ua, Ug1, Ug2) is set with dynamic settle time and
automatic retry, and the result is verified against a strict tolerance —
`OutputNotThereError` is raised on failure. After settle, a full 7-field point
(ua, ug1, ug2, ia, ig2, uh, ih) is read via `_read_measurement_point` with
N-sample Ia/Ig2 averaging.  The tester's anode selector is set before any
voltage: to the anode selected on the panel for a measurement started by
hand, to the one the scan ran on after a scan.  The three supplies are moved
in the same order
as at the start of a scan curve, decided by where they stand (see
*Order of the supplies between two points* in [SCAN_LOGIC.md](SCAN_LOGIC.md)):
the grid is closed first and opened last, the screen comes down before
the anode and goes up after it.  From rest that is anode → screen → grid;
after a scan that ended with the grid more open than the zone, the grid is
closed before anything is raised.

**Within the limits of the scan** (methods 2 & 3). The corners of the zone
are operating points nothing has read: a catalogue point with a margin
around it. A tube that draws more than its type puts the upper corners over
the limit. So a measurement is held to the same limits as a scan: the
`Pa max` and `Pg2 max` of the card with the allowances of the scan controls,
the screen-current limit and the anode current the instrument measures up to
(see *The Anode Current Range of the Instrument* below), as they stand when
it is started by the **Measure** button, or as the finished scan was held to
them when it follows a scan.

Before a corner is measured the zone is *fitted* under those limits
(`fit_zone_to_limits()`), the way a scan walks into a curve: the grid
from rest to the lower bias at the lower anode voltage, on to the upper
bias, then the anode up to the upper voltage — each in sub-steps with a
reading after each, stopping short of a limit (see *Walking a supply to
its target* in [SCAN_LOGIC.md](SCAN_LOGIC.md)). A reading over a limit is
taken once more: a single wild one does not stop the walk. Where a walk stops, the
zone is narrowed to what was reached:

- its **upper anode voltage** first;
- its **upper grid bias** when that bias leaves no room above the lower
  anode voltage (less than 5 V) — the bias is brought half-way down and
  the anode is tried again;
- the lower corner is never moved.

The S/R/K label then says so — *zone narrowed by the Pa limit: Ua
200–261 V, Ug1 −8.3…−7.1 V* — and the saved measurement keeps the zone
that was measured (`_zone`) with the limit that narrowed it
(`srk_zone_narrowed_by`). The zone spinboxes are left as set. If the
lower corner itself cannot be reached, or less than 5 V of anode and
0.2 V of grid is left, nothing is measured and a message names the limit
and where it stands in the way; after a scan the S/R/K are then computed
from the scan data, as after any failed measurement.

Every corner reading is also checked against the limits, and one found
over a limit ends the measurement.

**A stopped scan is not measured.** With *Measure* ticked the corners of
the zone are measured when a scan has run to its end. A scan that was cut
short — by its Stop, by the emergency stop, by a heater that failed —
starts nothing: its outputs stay off, the S/R/K are computed from the
points it took, and the label says so. They can be measured by the button
afterwards.

**A stopped measurement has no result.** Stopped — by the emergency stop
or by another stop — the measurement gives no S/R/K, however many corners
it read: an emergency stop switches the outputs off under its corners,
and three corners of four are not the zone asked for. The label says
*S/R/K measurement stopped — no result*, without a dialog. A measurement
that followed a scan keeps the scan, with the S/R/K computed from the
scan data and the label saying the measurement was stopped. Each
measurement starts without the results of the one before: a measurement
that ends without its own leaves none for the details dialog or the
points button.

**The catalogue values in brackets** are those of the connection the data
were taken in. A pentode's card gives as K the amplification factor of the
first grid to the screen (µg1g2 — EL84: 19), not S × R of its anode (11 ×
40 = 440): next to the K = S × R of a pentode with its own screen supply
the brackets show no K.

The fitting costs readings — about fifteen, at the settle times of the
S/R/K measurement — and is done once, before the first of the N repeats.

When `ug1_step > 0` (sweep mode), Ug1 is stepped through the full zone
range instead of using only the two corner values. This produces many more
data points for the linear regression, significantly improving precision.

R of a pentode with its own screen supply is one over the slope along the
anode, averaged over every grid bias of the measurement; the bias of a point is
the one it was asked at, for the steps of the sweep are no larger than the
readings of the grid wander by. Where that slope is lost in the noise of the
readings — a tube of megohms, such as EF86 — there is no R: S stands alone, with
a dash for R and K and the reason under the line.

Every point measured counts, at the corners as in the sweep: each was verified
to stand where it was asked for, within the tolerances of `config/srk.json`
and `ug1_verify_tolerance`. A tester reads its outputs a little off them —
the grid by hundredths of a volt, the anode by a volt — and loses none.

**Controls:**
- Zone boundaries: Ua min/max, Ug1 min/max, Ug2.
- **N** — number of measurement repeats for averaging. What is averaged are the
  slopes that were measured, S and 1/R, and K is one over the other: a repeat
  whose slope over the anode was all but lost in the noise has a huge R, and the
  mean of the resistances went after it.
- **Measure** checkbox — measure SRK separately (not from scan data).
- **Sweep** checkbox — enable Ug1 mini-scan (step from `config/srk.json: ug1_step`).
- **...** button — shows detailed results dialog. Its **Copy** puts each
  S, R and K on the clipboard with its ± (per cent) in the next column,
  the AVG row with the mean ± of the runs.
- **Save** button — saves current SRK + manual points as a measurement.

#### Sweep Mode Precision Analysis

The sweep mode (`srk.json: ug1_step > 0`) improves S/R/K measurement precision
by replacing the classic 4-point measurement with a multi-point linear
regression across a dense Ug1 grid.

**Hardware foundation (ATmega16):**

| Component | Resolution | Notes |
|-----------|-----------|-------|
| Ug1 ADC (ch7) | 10-bit, ~0.036V/LSB | 64-sample hardware averaging |
| Ug1 charge pump | Comparator feedback | ug1set = round(val × 1024 / Vref) |
| Ug1 protocol | 0.01V (hundredths) | Raw value 0–2400 = 0.00–24.00V |
| Ia ADC (ch4) | 10-bit, 2 ranges | 64-sample hardware averaging |
| Ia protocol | 0.01 mA (IA_HW_SCALE) | Software N-sample averaging + calibration |
| Ua PWM | ~0.97V/step (Timer1) | 10-bit duty cycle |

**Step size vs. reliability:**

| Ug1 step | ADC LSB diff | Zone 0.48V → points | Reliability |
|----------|-------------|---------------------|-------------|
| 0.04V | ≥1 LSB (min 1, avg 1.2) | 13 Ug1 × 2 Ua = 26 | Good (min reliable) |
| 0.06V | ≥1 LSB (min 1, avg 1.75) | 9 Ug1 × 2 Ua = 18 | Good |
| 0.08V | ≥2 LSB always | 7 Ug1 × 2 Ua = 14 | Ironclad |
| 0.4V (classic) | ~11 LSB | 2 Ug1 × 2 Ua = 4 | N/A |

**Precision comparison (S = dIa/dUg1):**

| Method | Points | Error of S against that of the corners | Notes |
|--------|--------|-----------------------|-------|
| Classic 4-point | 4 | 1 | Two Ug1: the whole width of the zone, nothing averaged |
| Sweep 0.08V step | 14 | 0.80 | 7 Ug1 |
| Sweep 0.04V step | 26 | 0.63 | 13 Ug1 |

**Why 0.04V is the minimum reliable step:**

The ATmega16 charge pump for Ug1 uses a comparator-based feedback loop:
the firmware computes `ug1set = round(val × 1024 / Vref)` and drives the
charge pump until the ADC reading matches `ug1set`.  With Vref ≈ 3.6V and
a 10-bit ADC, one LSB ≈ 0.036V.  Two Ug1 values that produce the same
`ug1set` are physically indistinguishable — the hardware will settle to
the same voltage.  At 0.04V step, each step changes `ug1set` by at least
1 (verified across the full 0–24V range).  At < 0.04V, some steps may
produce identical `ug1set` values and thus identical physical voltages.

**Why sweep helps precision:**

S = dIa/dUg1 is computed by linear regression.  With 4 points, one ADC
noise spike shifts the slope significantly.  With 26 points any single
outlier has minimal effect.  The points inside the zone say less of the
slope than its two edges, so the error does not fall as 1/√N: with n grid
voltages evenly spread it is √(6(n−1)/(n(n+1))) of that of the two edges.
The ± beside S is worked out so.

**Error sources:**

1. **ADC quantization** — ±0.5 LSB on Ia (~0.005 mA at 20mA range).
2. **Charge pump ripple** — ~0.02V p-p on Ug1 (averaged by 64 HW samples,
   effective noise < 0.005V).
3. **Tube non-linearity** — linear regression assumes S ≈ const in zone;
   smaller zone reduces non-linearity error but fewer points.
4. **Settle time** — dynamic settle (per_volt_s + base_s) ensures voltage
   stabilization before measurement.  Insufficient settle → measurement
   at wrong Ug1 → systematic error in S.

**Recommended configuration:**

```json
{
  "ug1_step": 0.04,
  "samples": 5,
  "settle_per_volt_s": 0.23,
  "settle_base_s": 0.7
}
```

(keys of `config/srk.json`)

With these settings and a typical zone (ΔUg1 = 0.48V), the measurement
takes ~45 seconds (26 points × ~1.7s per point) vs ~7s for classic mode.

### 5-Point Distortion (HD2/HD3)

Computed automatically when the load line is active. Uses the 5-point method:

Given the load line intersections at Ug1 values from -swing to +swing around
the bias point Ug1₀ (the bias itself: between two measured grid levels the
ordinates are read between them, and with a fitted model as the source
they are read off the model), computes:
- **HD2** — 2nd harmonic distortion (%).
- **HD3** — 3rd harmonic distortion (%).
- **Pout** — output power (mW).
- **THD** — total harmonic distortion (%).

Results are shown in the load line info bar.

With the bias and both ends of the swing on three measured grid levels
and no level between them, the curves are read along straight lines
there and the third harmonic is not read — its ordinates lie on the
chords. HD3 then shows as a dash, THD is the second harmonic alone and
is marked "(HD2 only)", and the panel says why. Such a THD is no bound
either way: the third harmonic is missing from it, and three points
give the second only roughly. The sweep plots leave a gap in the HD3
curve at such points. To read it:
widen the swing, move the bias, scan with a finer Ug1 step, or use a
fitted model, which reads its own ordinates.

### Ra Sweep Analysis

**Button:** `Ra sweep` (next to load line parameters).

Opens a dialog showing how HD2, HD3, and output power change as the load
resistance Ra is swept from a fraction to several multiples of the nominal Ra.
The sweep is of the circuit on the amplifier panel, and its title and axes name
the load as that circuit does: the anode load of a single tube, Raa of a pair, and
of a cathode follower the external load Rl — at the cathode resistor it has, for
the rest current runs through that one; its output power there is the part Rl
receives.
Besides its own even grid it sweeps the loads of the load plot of the
Amplifier tab that fall inside its range — the load of the panel among
them — so on the same curve its least is never behind the mark of the
plot.

**Outputs:**
- Two charts over the load, that of a pair at the winding resistance of the
  panel. The loads left out are counted above them, by the reason.
- Top chart: HD2, HD3 and THD vs Ra (kΩ); a load whose third harmonic
  was not read is a gap in the HD3 curve.
- Bottom chart: Output power (Pout) vs Ra (kΩ).
- Status bar: Ra values for minimum THD and maximum Pout; a minimum THD
  that is the second harmonic alone is marked "(HD2 only)", and an
  extreme on the first or last drawn load is marked "(end of the drawn
  loads)" — the curve may go on past it, so it is no extreme found. The
  notes on the load plot of the Amplifier tab say the same.

With the swing on auto, the sweep holds the swing the stage reads at the
load of the panel for every load — left to each load's own widest, the
rows would be those of different stages; a stage with no figures at the
load of the panel has no swing to hold, and the dialog says the reason
the stage gives there instead of drawing rows. The title names the swing
the rows were read at (on the measured curves — which need not be the
swing the panel reads on a model).

The dialog sweeps the series the panel analyses — with the second tube
of a pair made of two — not every series on the plot. Loads whose
figures are not to be trusted are left out and counted in the dialog,
and so are loads where the measured curves do not hold the swing of the
panel: the method would read a smaller swing there — another stage,
which drawn among the rest would pass for the asked one (each kind of
load is counted on its own line). The swing and load sweeps of the
Amplifier tab follow the same rule. When no load has figures, the
dialog says that it sweeps the measured curves (whatever the source of
the panel) and why: the reasons the loads were left out for, or else the
reason the measured curves give at the load of the panel, with the
figures it names (for example the span of the grid levels the load line
crosses).

Helps find the optimal Ra for best distortion/power trade-off.

### IMD (Intermodulation Distortion)

The SMPTE two-tone figure of a single-ended stage: 60 Hz and 7 kHz mixed
4 : 1, their sum peaking at the swing the harmonics were computed at.
- **IMD2** — the side tones one low tone away from the high tone, as a
  share of the high tone (%).
- **IMD3** — the side tones two low tones away (%).

With a tube model the two tones are solved on the stage sample by
sample; on measured curves they pass through the curve of the crossings
themselves — a monotone piecewise cubic through every crossing, not a
polynomial fitted to them — with four measured levels inside the swing
at least. The crossings always enclose the swing, so its ends are read
between two levels, never past the last one. The line of the Results panel
names the standard, the peak drive and which of the two it is. A stage
without figures says why: too few measured levels inside the swing, no
harmonic figures at this swing, a circuit that did not solve everywhere
— or a push-pull pair, which is not put through the two tones.

### Global Negative Feedback (NFB)

The **NFB** tick and its depth in dB (Parameters row of the Amplifier
panel) put feedback around the one single-ended stage analysed — with a
resistive or a transformer load.
- **Gain, Zout, DF** — with the loop closed (small signal): the gain falls
  by the depth asked for, the output impedance by that of the loop without
  the load.
- **THD** — the closed loop solved at the output the stage gives without
  feedback: on the tube model sample by sample, or on the measured curves
  with their levels referred to the input. The line names the drive the
  loop takes and its depth at this swing. The distortion divided by the
  feedback factor is not shown: at a large swing it comes out several
  times too good.
- **A loop Chebyshev cannot solve on the curves** — its reading jumps as
  a crossing enters the window, and the search may find no drive with
  the same output — is read by 5-point, with the feedback and without
  it; the line says "by the 5-point method" and names the method that
  could not.

A loop that cannot be solved shows no distortion figure and says why
(the measured levels end before the drive needed; too few of them inside
the drive — the loop moves every level along the input axis by its
share of the anode swing, so they stand farther apart there, and a model
is the remedy, not a smaller swing; transformer windings on measured
curves need a model). On a model the loop is solved on the branch of its
rest point: a loop that drives the grid tens of volts positive as the
anode rises — where a screen behind an unbypassed resistor collapses —
has solutions of no real stage there, and the solve starts from the
anode wave of the stage without the loop. Around a push-pull pair and a cathode
follower feedback is not computed: the controls are greyed out and say so.
The optimizer and the THD-vs-swing plot do not account for the feedback;
with it on, the status of a run and the axis of the plot say so.
Idealised: one stage, no phase shift, no question of stability.

### Tube Quality Score

**Display:** in the zone panel, on the row above the S/R/K label. What the
row has no room for ends in an ellipsis; the tooltip has the whole of it, with
the scale of the verdicts.

**The S/R/K label** shows each value that is known by its figure and a
dash only for one that is not (a zone that gives S and no R shows S).
The catalogue values in brackets are those of the connection the values
were taken in — the triode connection's where the card gives them, none
where it gives none or the screen stood away from the anode — on both
paths: S/R/K computed from the scan and measured at the corners. The
tooltip of the line has all of it, also what the row is too narrow for.

The verdict is of the scan it was read off: when a lamp of another type is
chosen, it goes, and comes back with its own; a new scan takes it off.

Compares measured parameters to the tube's datasheet nominal values:
- **Ia %** — the anode current AT the catalogue operating point /
  nominal Ia × 100%.
- **S %** — measured transconductance / nominal S × 100%.

**The current is read at the catalogue point itself.** Where a point
was measured there (the readings of one setpoint: within a volt of the
anode voltage), it is that point. Otherwise the current is read between
the measured points around the catalogue point: along the anode voltage
on the curves of the two grid levels around the catalogue grid voltage,
then between those two curves (by the root of the current: it goes about
as the square of the drive) — and, for a pentode with its own screen
supply, between the two screen levels around the catalogue screen
voltage. The grid of the tester stands a little below what it is told,
-2.07 V for -2.00: the curve set to the catalogue voltage is brought to
it, by its neighbour, so its figure is of the catalogue point even where
the next hotter curve ends short of it. The report says "read between
the measured points" for such a figure.

**A scan that does not reach around the catalogue point gives no Ia %.**
A hot curve is stopped by its power limit short of the catalogue anode
voltage; the current of some other measured point — the next grid
level, a lower anode voltage — is the current of another regime and is
not put in its place. The label then says "card point not measured",
the report prints a dash with a footnote, and the verdict is given by S
alone (none without S).

**Verdicts:**
| Score (avg) | Verdict | Color |
|-------------|---------|-------|
| ≥ 110% | Strong | Blue |
| ≥ 80% | Good | Green |
| ≥ 50% | Weak | Orange |
| < 50% | Replace | Red |

Computed automatically after each scan completes and measurement is saved.

### Amplifier Analysis Tab

**Controls:** "Amplifier" tab in the left panel (AmpControlPanel).
**Plots:** "Amplifier" tab in the main plot area (AmplifierTab).
**Menu:** `File → Operating point` navigates to this tab.

Integrated amplifier design analysis that replaces the old Operating Point dialog.
Activate by enabling the Load Line checkbox in Plot Options.

**UI structure:**
- Left panel "Amplifier" tab — collapsible sections: Circuit, Source & Data,
  Parameters (includes NFB), Optimizer (collapsed by default), Results.
- Main area "Amplifier" tab — two plots via QStackedWidget:
  - Page 0: THD vs Amplitude + Distortion vs Ra (default)
  - Page 1: Pareto front (shown after optimizer runs)
- Parameters Ub/Ra/Ug1/Swing are bidirectionally synced with Plot Options.
- A change of a setting is analysed at once. A stage whose last analysis took
  longer than a sixth of a second — one on a Dempwolf model, a screen resistor
  without its capacitor — is analysed when its field has been left alone for a
  quarter of a second; a report, or a check in LTspice, asked for meanwhile
  waits for that analysis.
- Computation engine (AmplifierEngine) is pure Python, no Qt dependency.
- All three plots have crosshair + tooltip (QLabel on viewport, like CurveMarker).

**Features:**
- **THD & Pout vs Amplitude** — sweep signal level, showing how distortion
  grows with output power. The most practical graph for amplifier design.
- **Distortion vs Ra** — sweep load resistance to find the optimal Ra.
  Supports HD4/HD5 display and Gain/Zout/Pa curves via checkboxes. With
  several data sources the "min THD" / "max Pout" marks stand on the
  curve of the source the tools compute with (the ticked model, else the
  measurements) — the curve Optimize Ra picks its load from — and say
  which it is. With a swing set the plot shows the loads that hold it
  even where the load of the panel itself has no figures. The curve runs
  through the load of the panel and reaches it also above the range the
  plot spans by default (a voltage stage of several hundred kΩ). The
  notes of the marks stay inside the plot: they lean to the side the
  axes leave room on, sit above a point low on the plot and below one
  high on it, and the two notes of one point stand one over the other.
- **Auto Q** — automatically finds the bias point that minimizes THD.
  Supports model path for more accurate DFT-based sweep. It computes the
  stage the panel shows — at the screen level of the window, or at the
  voltage given to a series without screen readings; when a pentode
  model has no screen voltage to run at, it says so instead of setting a
  bias found for a tube cut off. A push-pull pair is computed as a pair, at
  the swing the panel shows, with both tubes inside the limits of the card at
  rest and under the signal.
- **The line of a stage under a signal that lasts** — a winding holds no direct
  voltage, and a curved tube rectifies: a single-ended stage with a
  transformer (and a cathode follower) swings around the point of its MEAN
  current, not around its rest point. The panel, the sweeps, the optimizer and
  the LTspice check read it there, on the model and on the measured curves
  alike.
- **The model the tools run on** — Auto Q, Optimize Ra and the Optimizer
  compute the analysed series with the model ticked for it in *Data
  source* (the first one that belongs to the series), exactly as a
  push-pull pair is computed; with no model ticked they run on the
  measured curves. A model fitted to a scan is a series of its own, so
  ticking it is what tells the tools to use it.
- **A series without screen readings** — a pentode model needs the screen
  voltage its series was measured at; when the points read none, the
  analysis asks for it (prefilled with the catalogue value of the tube)
  and keeps the answer for that series while the data on the plots stay
  — Optimize Ra, Auto Q, the Optimizer, the exported amplifier schematic
  and the live load line use it too. The list of screen levels for
  calculation offers the voltages a screen was measured at only (the "0"
  such a series reads is no level), and no warning of "levels mixed"
  is given for a series that has no screen levels to mix. A series
  measured at one screen level is told, when the level asked for holds
  none of its points, that the figures are of the curves of its level.
  Cancelling the request clears the plots, the warnings and the report
  data of the last analysis — they were of another stage.
- **Optimize Ra** — finds the load resistance that minimizes distortion.
  It sweeps the anode load of one tube, so it is not offered for a
  cathode follower (no anode load) and for a push-pull pair (its load is
  Ra_aa — the Optimizer sweeps that); the button is greyed out and says
  why. It picks the least THD of the load plot of the Amplifier tab —
  the same source, HD method and swing as the figures of the panel —
  over its own range of loads together with the loads of the plot that
  its range factors take in, the load of the panel among them (also when
  the absolute limits of the range stop short of it), so its pick is
  never worse than the "min THD" mark and a second press never moves to
  a worse load. When its range factors and its absolute limits do not
  overlap, it sweeps nothing and a dialog names both ranges.
  When no load of the sweep
  has figures, a dialog says why (the reason the panel gives at its own
  load, or that the HD method of the panel reads none of the loads) and
  nothing is set; when the least THD stands at the end of the swept
  loads, the load is set and the status line says it is no minimum
  found — the curve may go on falling past it. That line leaves at the
  next press and once the stage (with the screen level of the window) or
  the data on the panel change — not when only what the panel shows
  changes; a later message in the line stays.
- **Multi-parameter Optimizer** — grid sweep + swing sweep + parallel Pareto
  refinement. Searches Ub × Ug2 × Ug1 × Ra × Swing space. Background thread
  with progress bar and Cancel; a run of more than a couple of seconds says
  about how long it still takes, by the pace of its own stages (a pair whose
  taps and cathode windings are swept takes minutes). Click on Pareto point to
  apply parameters.
  The screen voltage is swept over the screen levels the tube was
  measured at, with a model as well, so that a point can be shown next
  to the measured curves. A run computes the stage the panel shows (the
  screen level of the window, or the voltage given to a series without
  screen readings); a pentode model with no screen voltage to run at is
  not run, and the status line says why. Points whose figures cannot be trusted (a
  cycle the circuit did not solve all the way, harmonics above the
  fundamental, a pair read mostly beyond its scan) are left out, and the
  status line says so. The dissipation a point is weighed by is that of
  its rest point. The anode of a transformer stage stands near Ub and swings
  above it: without a model the stage is read off the measured curves, as the
  panel reads it, and as far as they go — curves that end at the supply leave
  nothing to offer, and the status line says so. Where the curve of the bias
  ended before the rest point (a hot one is cut short at the dissipation
  limit; a pair rests at Ub too) the
  figure is marked `≈` wherever it is printed (the table, the status line,
  the box beside the cursor, the report) and the run says so: read along
  the slope the curves end with, it is an
  estimate, for a triode usually too low. Of a pair of different tubes the
  hotter one is weighed, and the one nearer to its cut-off names the
  class. The same rule
  guards the results panel — a red
  line above figures that are not those of a working stage — and the
  sweep plots: such points are not drawn, and the panel says how many.
  An optimizer result is kept only while the panel shows the circuit,
  the series and the data it was computed for, their source, the HD method and
  the limits it was held to; a change of any of them,
  a new run or a cancel clears the Pareto plot, the lists and the
  warnings of the run behind the ⚠ indicator. Of a pair on measured curves the
  run says when the swing of its best point holds few of them, and up to what
  its THD goes with the noise of the tester in the readings once more: the least
  of thousands of stages is the one whose errors cancel. The bias
  is searched over the grid levels the series was measured at; a point
  on measured curves is refined on the curves of its own screen level, a model
  ticked beside them or not — the two give one stage two figures, and a point
  found on a model is refined on the model;
  after a point is applied the panel computes it on its own and the
  status line says when its figures are not those of the list. The
  mode line names what a run would be computed on by the rule the run
  goes by, and where its screen stands: the screen levels of the series
  analysed (those a run sweeps), else the voltage of the stage, named,
  where a model with a screen is computed on data that read none, else no
  screen. A transformer stage and a cathode follower with a fitted model are
  computed on it at one supply as well — their bias sets the line of the load —,
  and the line says so; the Ug2 range acts for a run on a model over measured screen
  levels alone, and its fields are grey and say why elsewhere; the list of
  candidates marks and selects the point the run
  chose, shows Pa and the class of each point, says what each column is and
  names the load as
  the circuit does (so do the status line and the box beside the cursor
  of the Pareto plot); a point is printed as closely as the fields hold it;
  the Pareto plot is scaled by the points one can
  pick and shows the THD limit of the run; a "Min THD" run without a
  minimum power says that its optimum is the smallest signal.
- **Fields that do not act are greyed out and say why**: the anode load
  of a single tube for a pair and a follower, the screen settings (tap,
  series resistor with its supply and capacitor, tap sweep, screen
  range) for a triode — by the series analysed, not by the lamp picked
  for the next scan. The "Min class A power" row is shown for a pair
  alone.
- **THD-cap constraint** — "THD max %" spinbox (0 = off). Combined with the
  Max Pout target it answers the datasheet question "Pout at X% THD": points
  over the cap stay eligible for the swing sweep (THD falls with reduced
  swing), and refinement pushes output power up to the cap boundary. If the
  cap alone rejects everything, a dedicated error suggests raising the limit.
- **HD method selection** — 5-point, Chebyshev, or DFT. Applies to both
  sweeps (amplitude and Ra) and single-point analysis.
- **Results panel** — Q-point parameters, HD2/HD3/THD (+ HD4/HD5 if available),
  Pout in Watts, IMD, headroom, voltage gain, output impedance,
  auto-bias cathode resistor Rk, the check against measured S/R/K. The Q-point is the
  rest point of the stage with every method; the mean point under
  signal (DFT) is shown beside it when the two differ. A stage that
  could not be computed names the reason — too few curves crossed, with
  how far the scan went, included. A transformer stage on measured
  curves rests where the DC line of its winding meets the curve of the
  bias; a curve the scan cut short before that (a hot curve stopped at
  its dissipation limit, a scan that ends below the supply) is continued
  along the curve above it (a triode) or the slope of its end (a pentode,
  no farther than it was scanned) — the rule
  a pair's curves follow — and the panel says of either that the rest
  point was read beyond the scan when it lies more than two volts out: the
  rest current and the dissipation are an estimate then. Curves
  that give no rest point at all give no figures, with that reason.
  The DC input (anode plus screen) and
  the efficiency share a line; an efficiency above 100 % is not shown —
  the line keeps the DC input and says that the output power came out
  above it, so the operating point lies outside what the data cover
  (`amplifier_report.efficiency_line`).
- **Grid levels as read** — the grid voltage a scan reads back with
  every point is gathered into levels (the readings of one curve are
  one level) and kept to a hundredth of a volt, not rounded to a tenth.
- **Data source selection** — analyze current scan, overlay measurements,
  or imported data. Mode indicator shows measurements vs fitted model.
- **Ug2 filtering** — correct pentode analysis with screen grid voltage filtering.
  Ug2 displayed in Source & Data section and Q-point results. The list of
  levels is that of every series on the plots, the stage is computed at a level
  of its own series: one measured at 250 V alone stays at 250 V when the list is
  put on the 200 V of another, and the panel says so; a triode, and a pentode
  measured with its screen on the anode, have no level at all.

**Circuit topologies:**
- **Single-Ended** — resistive or transformer load, full SE analysis.
- **Cathode Follower** — gain ≈ 1, very low Zout (≈ 1/gm). Computed as
  a stage with all of its output fed back to the grid: the rest point on
  the cathode resistor Rk, the signal on Rk ∥ Rl (external load through
  a capacitor). Ug1 is the grid-to-cathode bias, the swing is the drive
  against ground; the results give the cathode and the grid against
  ground and the output swing. Gain = μ·R / (ra + (μ+1)·R) with
  R = Rk ∥ Rl, Zout = ra/(μ+1) ∥ Rk. The output power is that in
  Rk ∥ Rl; with an external load a line of the results gives the part
  Rl receives.
- **Push-Pull** — composite characteristic, even harmonic cancellation,
  balance error analysis, PP-specific power calculation (Pout = Ia_pp × Ua_pp / 4).
  Supports matched pair (mirror) and mismatched pair (from overlay data).
  **The second tube of a mismatched pair is the user's choice** in the
  `Tube B` list: every measurement on the plots but the analysed one (a
  tube makes no pair with itself). The program neither makes the choice
  nor changes it: a redraw, another screen level or another source leave
  it, and it is found by what was measured when the measurements are
  shown under other numbers. Without it — not chosen yet, taken off the
  plots, made the source — the pair has no figures, and the panel, the
  line on the plot, the optimizer and the load sweep say so; the figures
  of a matched pair do not stand in. The results name both tubes, and say
  so when they are of two types; with several series on the plots the line
  above the 2D plot names whose stage it is. Both screens of a pair are fed from
  one supply: a tube B measured at another screen voltage (more than 5 V
  from that of tube A, or with its screen on the anode) is refused with
  both voltages named (`lm19/amp_pair.py`).
  **A pair of two different tubes is computed on their measured curves**
  whatever source is ticked — a tube model describes one of them: the
  panel names the measured curves as the source and says a ticked model
  is not used; DFT asked for such a pair says why it fell back to
  5-point; the advice for anodes swinging past the curves is a scan of
  both tubes, not a model. Each tube rests at its own point: the panel
  gives the rest current and the anode dissipation of tube A and of tube
  B, and the difference of the two rest currents — it flows through the
  transformer at rest.
  Below the lowest measured level of a tube its current is read on to
  cut-off (normal for class AB: the other tube carries the signal there), so a
  pair is driven as far as its tubes were measured UPWARDS, and the order of
  two different tubes changes nothing. When a tube still carries a visible
  share of the signal (> 15 % of its amplitude) at its lowest level, a ⚠ line
  recommends a scan to a deeper Ug1. So it does for figures solved on a model, of
  a pair or of one tube: below the lowest measured curve the model alone says how
  the tube closes, and it closes smoothly. The tail follows the space-charge 3/2 law
  fitted from the two lowest curves; between two levels the root of the current
  is read, which runs nearly straight there.
  **Both tubes solved together, on the curves as on a model.** The
  composite characteristic of a pair is the joint solution of the two
  tubes on their measured curves: each is read at its own anode voltage
  (the anode of the working tube falls, the idle tube's rises), so the
  tube's internal resistance and the knee of a pentode are in the
  numbers. Curves and model agree within a few percent. Real scans are
  taken as they come: a hot curve left after one point is held at it, a
  curve taken in two runs is joined, and a point is used only where both
  tubes stand on measured grid levels. Where the anodes swing outside
  the scanned anode voltages the curves are continued along their end
  slope, and when a visible share of the signal (> 15 % of its
  amplitude) is read that way a ⚠ line says by how many volts — scan a
  wider range of Ua or fit a model. With a fitted model of a matched
  pair the Auto method solves the pair from the model (panel numbers,
  amplitude sweep and the optimizer's grid alike). A swing left on auto
  means the same for every method: as far as the tubes were measured
  around the bias. The amplitude sweep of a pair solved from its model
  runs to the positive limit of the drive (grid current or the last
  measured level), not to where one tube is cut off — in class AB that
  is half of every cycle — and past it to the swing of the panel, as that
  of a single tube on its model does. 5-point and Chebyshev read a pair
  without windings off its measured curves whatever is ticked: the results
  name the curves then, and say that the model had no part. On the 2D plot the line of a pair is the path
  of the joint solve: on the model when there is one, on the measured
  curves otherwise; the info line names the source.
  **A swing with no measured level between the bias and its ends gives
  no 5-point figures.** Between its levels the composite is read along
  straight lines; with the bias and the swing ends on three levels and
  none between them, the odd harmonics — the ones a pair keeps — read
  zero whatever the tube. The pair then gets no figures and that reason
  (on the panel, on the line of the 2D plot and in the report): widen the
  swing, move the bias in from the edge of the measured levels when they
  hold the swing, or scan with a finer Ug1 step. The sweeps leave such
  swings out.
- **Auto swing of a single-ended stage** — the same rule: a swing left
  on auto is the reach of the measured grid levels around the bias, on
  the drive axis, for the methods that read the crossings and for the
  DFT on a model alike (a cathode follower is then driven ten times
  further than its grid moves against the cathode).
- **When a signal is too small** — a method that reads the curves
  needs a fundamental above one count of the measured current
  (0.01 mA); a method that solves the stage from a model only above the
  residual of its solve, for a single tube and for a pair alike. The
  5-point result is marked "insufficient signal" when it delivers less
  than a ten-thousandth of what the tube dissipates at rest — a share,
  so that a voltage amplifier at its working drive is analysed like an
  output stage. The optimizer drops a point by the same share.

**Windings of the output transformer** (SE Transformer and Push-Pull;
formulas — `AMPLIFIER_CALCULATIONS.md`, use — `AMPLIFIER_GUIDE.md`):
- **Screen tap** — turns of the screen winding as a percentage of the
  anode winding, −100…+100 %. Positive: the ultralinear tap (the screen
  follows the anode), 100 %: triode connection, negative: the winding is
  reversed (unity-coupled and "super pentode" arrangements).
- **Cathode winding** — a feedback winding in the cathode lead, entered
  the way the transformer's datasheet prints it. A selector gives the
  form: percent of the anode turns, ohms (cathode to cathode for a pair,
  the single winding otherwise), or percent of the whole
  anode-plus-cathode winding — the load field then means the whole
  winding too. A line under the field shows the winding in all three
  forms, the load the tube works into and the share of the swing fed
  back to the grid. Switching the form keeps the winding and rewrites
  the numbers.
- Both act through a fitted tube model of a matched pair: the model is
  evaluated at the voltages the electrodes really have, the load line is
  that of the whole winding, and the share of the screen current that
  flows through the windings counts as load current. Without such a
  model the windings are dropped as a whole and the panel says so; the
  5-point method on a pair works on the measured composite and reports
  that it leaves the windings out.
- **Without a model, where the measured curves stay valid** — a triode
  (no screen), or a pentode whose screen winding is equal and opposite
  to the cathode winding (the screen rides on the cathode) — the
  windings are computed on the curves themselves: the tube gets the
  larger load, each measured level is placed at the drive that reaches
  it (for a pair, the joint solution of both tubes gives the cathode
  voltage that is added to the level), and the stage parameters read
  off the curves or taken
  from SRK are corrected for the local feedback. A mismatched pair is
  always computed without windings.
- **Results** add the load the tube sees next to the load of the anode
  winding, the effective internal resistance, the drive the stage needs
  (grid to ground) against what reaches the grid (grid to cathode), the
  swing of the cathode against ground (for the heater–cathode rating)
  and of the screen against the cathode. A ⚠ line appears when the
  screen leaves the screen voltages the tube was measured at. A screen
  winding in anti-phase may turn the output impedance negative: the gain
  and Zout are those of that stage, and a load it would latch on is said.
- **2D plot** — the working line is what the anode does; markers show
  the actual grid-to-cathode (`gk`) and screen-to-cathode (`g2`)
  voltages under the drive voltage; dashed curves are the tube with its
  windings at constant drive, each running on to its own marker; with a
  cathode winding the info line names the load of the tube and of the
  anode winding.
- **Optimizer** — the windings are part of the stage it optimizes
  (push-pull and SE Transformer). Push-pull can sweep them: the screen
  tap by presets or a range, the cathode winding by a range. A stage
  whose measured curves stay valid with the windings (see above) is
  optimized on the curves. A run that cannot compute with windings (a
  pentode on 5-point or without a tube model, a mismatched pair)
  optimizes the stage without them and says so; every point
  carries the windings it was really computed with, and applying a
  point — Pareto click, Apply best, Top candidates — applies them
  together with its load, "none" included. A point is applied as
  precisely as the fields hold it; its screen voltage goes to the
  measured screen level it belongs to (a run sweeps the screen over
  those levels), and a point computed at a voltage that is none of them
  — a Ug2 range with no measured level in it — is reported in the
  status line (the panel then shows another stage). A push-pull pair is
  optimized at one screen voltage — the level the analysis stands on:
  its Ug2 range fields are greyed out and say so. The load of a
  cathode follower is written into its Rl field.
- **Models and series** — a fitted model answers for the series it
  was fitted to: the data sources offered are the models of the series
  being analysed; the mode of a fit, of a SPICE export and of an
  LTspice verification is that of the series, not of the scan setup;
  the kind of tube (triode or not) is read off the analysed points. A
  pentode model fitted to a triode-connected scan is read along the
  line of that scan. A new scan and the removal of a series take their
  models with them. A push-pull pair is computed on the ticked model of
  its series, and its results name what it was computed on. A model of
  the reference that was not fitted to the data is named with its tube —
  "Koren KT88" over the scan of an EL84 — in the results, on the plots,
  in the report and in the comparison with LTspice.
- **Tools** — Auto Q sweeps the stage with its windings, Optimize Ra
  does so for the SE Transformer circuit. A load written back into its
  field (an applied optimizer point, a click on the Ra plot, Optimize
  Ra) keeps the turns of the cathode winding: in ohms its figure moves
  with the load. The Ra-sweep dialog of the plot runs on the measured
  curves and says in its title that it leaves the windings out.

**Screen resistor** (SE, SE Transformer and Push-Pull; formulas —
`AMPLIFIER_CALCULATIONS.md`, use — `AMPLIFIER_GUIDE.md`):
- **A resistor in series with the screen of a pentode**, the voltage it
  is fed from (the anode supply unless entered) and a capacitor across
  it. The screen then stands below its supply by the drop of its own
  current instead of on the screen voltage the tube was measured at.
- **Without the capacitor** the screen follows its current at every
  moment: the screen voltage is solved inside the stage model, and the
  local feedback through the screen shows in gain, power and
  distortion. **With the capacitor** the resistor sets the rest point
  only; the screen keeps under signal the voltage it rests at.
- **Results** — what feeds the screen, the screen voltage and current
  at rest, the drop, the dissipation of the resistor at rest and under
  signal; the range the screen moves over (no capacitor). The screen
  dissipation is counted at the voltage the screen really has.
- **The model against the scan.** Where the screen current has a part in
  the figures — a resistor in its lead, a screen tap, a cathode winding —
  that of the model is compared with the measured one over the way of the
  stage, and the results name both when they are more than 20 % apart.
- **Two states of a held screen** (capacitor). The numbers of the panel
  are those of a burst of signal: the capacitor still holds the drop of
  the rest current. Next to them the results give the state a signal
  that lasts settles the screen in — the capacitor then holds the drop
  of the mean screen current: the screen voltage and its shift, the
  mean screen current, the dissipation of the resistor, and the
  distortion and the power there with their method. The THD vs
  Amplitude plot draws that state as a second pair of curves in a pen
  of its own (dotted with one data source, dash-dot-dot with several).
  The settled drop is found by a bracketed root search and agrees with
  an LTspice run of the settling circuit (distortion within 0.6 %,
  power within 0.2 %; 1–2 % for the single-ended transformer stage). A
  resistor common to both screens of a pair with a capacitor across it
  is entered as twice its value per tube.
- Needs a fitted tube model (of a matched pair in push-pull); without
  one the resistor is dropped and the panel says so. Not computed for a
  cathode follower. The optimizer leaves it out and reports that; Auto
  Q and Optimize Ra sweep the stage with it. The Ra-sweep dialog of the
  plot says in its title that it leaves the resistor out. LTspice
  verification puts a real resistor (and capacitor) into the netlist.

**Stage parameters:**
- SE: Voltage gain Av = μ × Ra / (ra + Ra), Zout = ra ∥ Ra.
- CF: Gain ≈ 1, Zout ≈ 1/gm.
- PP: HD2 cancellation, balance_error metric.
- Priority: model gm/ra → numerical → SRK (with cross-check).
- **Cross-check with measured S/R/K.** S, R and K measured on the tube
  stand beside the ones the stage is computed with, in a line under the
  gain, and the tag of the gain says whether they agree: `[S/R/K ✓]`, or
  `[S/R/K ⚠ 45%]` from a difference of 20 % on. They are taken from the
  record of the analysed measurement or, for the current scan, from the
  S/R/K button pressed since — when they are of the same tube in the same
  connection and were measured where the stage rests: the middle of the
  S/R/K zone within 15 V of the anode and 1 V of the grid of the rest
  point, at the screen voltage of the stage. S/R/K computed from the scan
  are not shown there: they are the slopes of the same curves. A stage
  with a resistor in series with the screen has none beside it.
- Off measured curves gm and ra are the slopes of the curves AT the rest
  point, read the way the S/R/K of a scan reads them: ra does not move
  with how the scan spread its readings (a straight line through the
  readings around the rest point of a triode read it from a tenth low to
  a third high, and a pentode resting between two levels a fourth high).
- A model gives its own internal resistance, megohms included. Measured
  curves cannot resolve one above 999 kΩ: the limit is used and a ⚠
  line says that the gain shown is a lower bound.
- With transformer windings: gain, Zout and ra are given as seen from
  the anode winding — the way the load is specified; SRK is compared
  with the tube alone, at the voltages its electrodes have in the stage.

**Load line models:**
- Resistive: Ia = (Ub − Ua) / Ra
- Transformer (AC/DC): separate DC and AC load paths.
- Cathode Follower: rest point on Ia = (Ub − Ua) / Rk, signal line
  through it with the slope of Rk ∥ Rl.
- Push-Pull: each tube sees Ra_aa / 4 effective load.

### Tube Simulator (tube_sim.py)

Test and demo utility that generates realistic measurement data from
theoretical Koren tube models. Uses the reference sets of
tube_params.json, which give the currents the data sheets print
(`docs/SPICE_KOREN_MODELS.md`, section 7.1).

- Supports triodes, pentodes, triode-connected pentodes.
- Gaussian noise injection for robustness testing.
- Used by the test suite (~250+ amplifier/optimizer tests) for reproducible results.

---

## Comparison & Matching

### Matching Delta Analysis

**Button:** `Matching` on the Compare tab.

Select exactly 2 measurements (checkboxes), then click "Matching".

Opens a dialog showing:
- **Delta Ia curves** — difference in anode current between the two tubes (the
  first less the second, as the title says) at
  each Ua point, a curve for each grid voltage the two are compared at (see
  "Tubes scanned at different grid voltages" below), the screen voltage by the
  colour. Shows both absolute (mA)
  and percentage plots; the percentage — from 0.5 mA up, below that a step of
  the reading is over 2 %.
- **Match score** — quantitative matching, by the amplifier class of the match
  row (the line names it), so that the window and the table give one figure:
  - Mean Δ, Max Δ and weighted RMS Δ in mA (a point weighs as the root of its
    current, and by the class at the knee).
  - Match % (100% = identical curves).

Two measurements that cannot be laid over each other are refused with the
reason: another connection of the tube, no screen voltage in common, grid or
anode voltages that do not meet — with the voltages of each — or no curves at
all.

**Use cases:**
- Push-pull pair matching.
- Quality control — comparing tube to a reference.

### Curve-Based Tube Matching (Compare Tab)

**Match settings row** (always visible below toolbar):
Mode, Class, Sections, Size, Algorithm, Max Δ, Min pts,
[Match Groups ▾], [Clear].

Group measurements into matched pairs by comparing full Ia(Ua) curves.
Distance metric: `100 - match_pct` from `compute_matching()`.
Same `lamp_id` → distance = ∞ (tube cannot match itself).

**What a curve is** depends on how the screen was fed
(`curve_matching.curve_points()`):

- a screen with a supply of its own — a curve is a pair of grid and
  screen voltage, so a pentode scan at several screen levels is compared
  level by level;
- a screen tied to the anode (triode connection), or a tube without a
  screen — a curve is a grid bias alone. Such a screen reads another
  voltage at every point; read as part of the curve it would make each
  point a curve of its own, and no two measurements would share one.

**Tubes scanned at different grid voltages.** Two scans seldom stand on one
lattice: one was taken at −11, −10 … −1 V, the other at −12.3, −11.3 …
−2.3 V. The currents are compared at the grid voltages of either scan inside
the range of the other: what a tube draws at a grid voltage it was not
measured at is read between its two curves around it — the root of the
current along a straight line, since the current goes about as the square of
the drive (`lm19/curve_family.py`). Two scans of one tube stand within half a
per cent of each other whatever the lattices, and a stronger tube as far as on
one lattice. Past the curves that were measured nothing is read: tubes whose
voltages do not meet are no pair, and are named with the voltages of both.
Where much hangs on the shape between two curves — a wide step of the grid,
one of the two curves all but cut off — the Δ is given with how much it may be
off (`Δ=12.3% ±3.5`, ⚠) in the table, the summary, the CSV and the
certificate; a scan with a smaller step of Ug1 tells more exactly. How close
two curves are *drawn* as one (`ug1_cluster_threshold`) has no say in this.
Two scans taken in different steps of the anode voltage (25 V and 10) are
compared at the voltages both were measured at: a curve bends between points
25 V apart, and read along a straight line there one tube differed from itself.
Where these are too few to tell the curve (steps of 10 V and 12 share one
voltage in five) the curves are read between their points, as for one step.

**What is never paired**, whatever the curves: two measurements of one
lamp; tubes known to be of different types; measurements taken in
different connections of the tube (pentode / triode-connected / triode);
and triode-connected measurements whose screens stood at different
distances from the anode (`Ug2 = Ua + offset` with offsets more than 5 V
apart).

**A lamp is matched once — by its latest full measurement.** A lamp with
several measurements on the table is still one lamp: the matching takes
the latest measurement of each lamp in each connection (of a tube with
two sections — the latest of each section) and leaves the older ones
out; the summary says how many were left out. What is matched are curves: a
record of S, R and K alone, saved after the scan, does not stand in the way of
the scan, nor do points taken by hand, fewer than **Min pts** asks two tubes to
share — such records are counted in a line of their own, and a lamp that
has nothing else is named among those left over. Nor does a short check scan
replace a full one: when the latest scan has more than four times fewer points
than the fullest scan of that lamp, the latest of the full ones is taken, and the
summary names the lamp with the dates and the numbers of points of both. Whether a tube has two
sections is told by its measurements: a lamp whose files name one
section, or none (older files do not name it), is one lamp; of a lamp
measured on two sections a file that names neither cannot be given to
one of them and is left out. Matched measurement by
measurement, a lamp would turn up in several pairs at once. To match by
another measurement, take the newer ones off the table or use **Selected**
with the rows you mean. "Find similar" ranks the other lamps — each by
its latest measurement — against the very measurement that was clicked, and
names it; a measurement without curves is refused with the reason.

**Sections of a double tube** (the **Sections** list of the Match row;
the same modes, words and explanation as in the Health match). What
stands for a tube with two systems in one envelope depends on the
circuit:

- **Both (1↔1, 2↔2)** — the default. The curves of section 1 are
  compared with section 1 of the other tube, section 2 with section 2;
  the pair is as far apart as its **worse** section, compared over the
  fewer of the two numbers of shared points, and the summary gives the
  distance of each section.
- **First only / Second only** — only the measurements of that section
  are matched (a measurement that names no section is of the first one).
- **Mean of the two** — the sections work in parallel: the tube is the
  mean of the curves of its two sections (on the curves both have, over
  the anode voltages both cover).

A section is never matched to the other section of another tube: tubes
measured on different sections are no pair in any mode. A lamp with one
measurement is matched as before. A tube matched by both sections or by
their mean marks both its rows; the CSV export and the certificate give
a row to each of its measurements (with the section in an **An**
column), and the plot of the certificate draws the curves of each
section. "Find similar" on a row of the section the list does not take
is refused with the reason. The list starts on "Both" and holds for the
session (no configuration key).

**Δsec column** of the table: how far apart the curves of the two
sections of ONE lamp are — this measurement against the latest
measurement of the other section of the same lamp in the same
connection, by the same measure as the Δ of a curve match, with the
amplifier class and the "Min pts" of the Match row (changing them
re-reads the column). Click the header to sort the lamps by it; a lamp
measured on one section, and two measurements that share too few
points, show a dash.

**Groups of three and more** are formed inside what can be compared at all
(a type, a connection), by one of the two rules described under
[Tube Matching](#tube-matching) — the list beside "Algorithm" offers them once
the size of a group is not 2. Every two tubes of a group are within Max Δ; one
that cannot be compared with a neighbour costs its neighbours no group.

**Amp class weighting** (Class combo):

| Class | Weight | Delta thresholds (excellent/good/fair) |
|-------|--------|---------------------------------------|
| A | Ia (linear) | ≤2% / ≤5% / ≤10% |
| AB (default) | √Ia | ≤5% / ≤10% / ≤20% |
| B / Guitar | uniform | ≤8% / ≤15% / ≤30% |

A match keeps the class it was made for: the summary names it, and the
colours, the summary and the certificate go by it whatever the list says later.

Class A weights the operating point heavily (knee irrelevant).
Class AB balances operating region and knee/cutoff.
Class B treats entire curve equally (crossover region critical).

**Three source modes:**
- **All** — match all loaded measurements.
- **Visible** — match only rows passing current filters.
- **Selected** — match only highlighted rows, those of them in sight.

**Mode filter:** Pent / TriC / Tri / All — prevents mixing pentode and
triode-connected measurements (different curve shapes, incomparable).

**Table columns** (in order): Show, Type, ID, Name, Mfg, An, Δsec, Mode,
SRK, Timestamp, Color, Sel, Grp.  An is saved in `scan.an`;
files of the first versions show empty An.  Mfg is the manufacturing date (YYYY-MM, sorts
chronologically); empty cell rendered as `—`, and so is an S, R or K that was
not measured; what is missing stands last whichever way a column is sorted.  ID
and Name stretch; An is
fixed 28px.  Sel (●) and Grp columns appear after matching.  Rows
colour-coded by group.  Grp shows group number, Δ%, point count, and ⚠
for low overlap or a Δ that may be off; the tooltip of a row left over says
why it is in no group.  Colour thresholds depend on amp class.

**Partial overlap handling:** Curves with different Ua/Ug1 ranges are
compared only on the overlapping region:
- ≥30 common points: normal comparison.
- 10–29 common points: valid but flagged ⚠ (low overlap).
- <10 common points: incomparable (distance = ∞, not grouped).

**Summary panel:** Left of plot after `Match Groups`.  QTextEdit with coloured
HTML — what was matched and for which class, groups with Δ, quality tier,
point count (of a group of three and more, the fewest of its pairs), and
member IDs; under them the tubes in no group, each with why: the closest one
is taken or farther than Max Δ, too few tubes left for one more group, no
voltages in common, no curves, no other tube of its type.
A lamp that is in the match more than once — measured in two connections — is
told with its connection: `E1 (TriC)`. The tubes "Find similar" has found are
ranked, `#1`, `#2` …, and the lamp they were compared with is named in the
summary, the copied text and the CSV. A match that cannot be made takes the old
one away.
Text is selectable.  Copy/Export buttons below; the CSV has the reason in its
**Note** column.

**Ug2 filter panel:** Right of plot (always visible).  Checkboxes for
each clustered Ug2 level across all checked entries.  All/None buttons.
State persists across entry add/remove.  Curves with < 2 points skipped.

**Filters:** Type (lamp type combo), Regex (ID/Name search; an expression not
finished is looked for as plain text, and the field says so), Group
(appears after matching). Context menu: right-click → "Find similar".
**Save checked** takes the rows with a tick, as the plot and the exports do;
**Remove highlighted** takes the rows chosen by a click.
The filters hold whatever redraws the table — a header, `Reload`, a row
removed, a finished scan — and the marks of a match with them. A file just
loaded or imported is always in sight: a filter that would hide it is taken
off. What is done to the selected
rows (`Remove`, the main plot, a match) is done to those in sight: "select
all" takes the hidden ones too.

**A match holds no longer than the measurements it was made of.** A row
removed, a file loaded again with other figures, dead points cleaned out — the
group of such a measurement is a group no more, and what is left of it stands
among the tubes without one ("match again"). `Reload` reads every measurement
anew, and with nothing left of a match its summary, its filter and its marks
go. A file loaded again keeps the tick and the colour of its rows, and the plot
shows what it holds now; one that reads as it did changes nothing. A file that
cannot be read is no row of the table: `Reload` has a ⚠ then, and its tooltip
names the files.

**Logic module:** `lm19/curve_matching.py` (`match_curves()`,
`build_curve_distance_matrix()`), `lm19/match_groups.py`
(`group_by_distance_matrix()`).
**Matching engine:** `lm19/quality.py` (`compute_matching()` with
`amp_class` parameter) on the curves of `lm19/curve_family.py`.

### Aging Trend

**Button:** `Aging trend` on the Compare tab.

Select multiple measurements of the **same tube** (same type + ID), then click
"Aging trend".

Opens a dialog showing:
- **Ia at operating point** over time — read at the point the card of the tube
  gives for the connection of each measurement.
- **S (transconductance)** over time.
- Both plotted measurement by measurement, in the order of their timestamps,
  with a line for each connection (pentode, triode-connected, a screen so many
  volts off the anode). How many measurements carry no S/R/K, and how many do
  not reach the point, is said below the plots.

**Use cases:**
- Monitoring tube degradation.
- Predicting remaining useful life.
- Deciding when to replace a tube.

---

## Export

### PDF Report

**Menu:** `File → Export PDF` (also Compare tab `Export ▾ → PDF`).

The report of the main window is about ONE measurement — the series the
*Lamp (calc)* selector names (`PlotManager.report_series`): the plots
are redrawn with that series alone while their pictures are taken, the
record read is the one of that series, and the tube, the lamp and the
mode in the title are those of its data, not of the tube chosen for the
next run. The pictures keep the axes of the window while the series fills half
of them (sheets of tubes of one type stay on one scale); a smaller one gets
axes of its own, a plot you have zoomed is pictured as it is
(`PlotRenderer.axes_for_one`). A report made in Compare draws the curves itself:
each named at its end, the screen voltages in a legend.

An options dialog opens first (`app/report_options_dialog.py`):

- **Sections** — checkboxes for each report section (source of truth:
  `REPORT_SECTIONS` in `app/report_sections.py`): nominal parameters, scan
  settings, measured S/R/K, quality verdict, distortion analysis, the
  I-V curves plot and the transfer plot. Sections whose data is missing
  are greyed out with the reason in the tooltip (e.g. "Enable the
  working line to get distortion analysis").
- **Presets** — `Full` / `Brief` (one-page summary).
- **For a black-and-white printer** (the scan report of the main window
  only) — while the pictures of the report are taken
  (`PlotManager.print_look`) its plots are drawn with what a print
  needs and nothing else (`LookPreset.for_print`): the tubes in greys,
  the Ug2 colour scale without its light end, a marker shape per tube,
  lines and markers not smaller than those of the *Print,
  black-and-white* preset. Labels, grid, legend and text size are the
  user's. The plots on the screen come back as the user set them, also
  when the export fails.
- **Don't ask again** — export silently with the same settings until
  restart. Permanent defaults live in `config/app.json`:
  `report_sections` (CSV of section ids), `report_ask`,
  `report_bw_print`.

The language of every report and certificate is set by `config/app.json:
report_language` ONLY (no UI selector): `""` = English; a code with a
`locales/<code>.json` file switches the document language (dropping in a
new translation file needs zero code changes); an unknown code falls
back to English with a WARNING in the log. The words inside a picture of
a plot stay in the language of the program: the picture is the plot of
the window.

Dialog choices are remembered for the session; config files stay
read-only for the UI.

Report content (`build_report_lines`):

- **Title** — the tube, the lamp ID, the section of a double tube and the
  mode the measurement was taken in (pentode / triode-connected / triode),
  then the name of the
  measurement and when it was taken. The date of the document itself
  stands in the footer of every page.
- **Run** — the heater setting, the scan (ranges and steps of Ua, Ug1
  and Ug2; `Ug2 = Ua + offset` for a triode-connected run), the number
  of points, the protection limits the run was taken under and how many
  curves it stopped at a limit (Pa, Pg2, Ig2) — read from the record of
  the run.
- **Catalogue point and limits** of the tube in the mode of the
  measurement (`LampConfig.nominal_for(mode)`). A pentode card may carry
  a `triode_connected` block; without one the nominal and the verdict
  of a triode-connected measurement are left out, with the reason.
  The catalogue gives that connection with the screen **on** the anode:
  a measurement whose screen followed the anode at a distance (more
  than 5 V — the median of `Ug2 − Ua` over its points) is another
  connection with other currents, and is compared with nothing either —
  the report, the verdict label of the window and the comparative
  report say "the screen stood at Ua − 50 V" as the reason. The distance
  is read off the points where the record of the run does not hold it
  (files written before it was recorded).
- **Table** *parameter | measured | nominal | % of nominal*, with
  footnotes saying where and how each figure was obtained: the catalogue
  point the current was read at (and whether it was measured there or
  read between the measured points around it), the zone and the method
  of S, Ri and µ. A scan that does not reach around the catalogue point
  prints a dash for the current and says so. Numbers are printed to
  three significant digits with a true minus sign.
  - A triode-connected pentode is compared by its cathode current
    (anode and screen together): that is the current a catalogue gives
    for the connection. Its S and Ri — measured on the anode current
    alone — are printed and not compared.
  - µ = S·Ri is compared with the catalogue factor of a triode only:
    the factor a pentode card carries is the amplification of the screen
    against the grid, another quantity.
  - S/R/K are those of the record of the scan. A standalone S/R/K run
    made after the record is newer and is printed instead, with its zone
    and the number of its runs.
- **Verdict** with the percentages it goes by and the thresholds of its
  classes.
- **Stage of the working line** (when the line is shown): the circuit
  in words, Ub, the load, the bias, the drive and who chose it, Ug2;
  the distortion figures with the method that gave them — or, when the
  analysis gave none, one visible line with the reason — and the
  Q-point. Figures the window marks as not to be trusted carry the same
  "⚠ … not to be trusted" line, with its reason, just before them; a
  third harmonic the 5-point method did not read is a dash, the THD is
  marked "(HD2 only)" and a line says why. With the section switched off
  the working line is hidden on the pictures too.
- **Pictures** of the I-V and the transfer plots.

How a picture of a plot is taken (`render_plot_pixmap`, `app/exports/pictures.py`):
the plot is laid out at one fixed landscape size (`PRINT_PLOT_SIZE`,
16:10) whatever shape it has in the window, so that every picture has
the same proportion and its text the same size on paper; the labels of
the curves are laid out anew for that size; the picture is taken again
while painting it still moves the axes (an axis learns the width of its
numbers when painted). The picture is rendered 1600 px wide by the
pyqtgraph `ImageExporter` (falls back to a screen grab loudly if the
exporter fails). A plot shown in greys for a look at it is pictured in
its colours.

A picture is drawn across the page; one that does not fit under what
the page holds starts a new page instead of being shrunk into the room
left. Every page carries a footer with its number.

A write failure (file locked by a PDF viewer, missing directory) raises
and reaches the user as an error dialog that names the reason and the
file in plain words — never a false "PDF saved". Uses Qt's built-in
`QPdfWriter` — no external dependencies.

**From Compare.** One checked measurement gives its report as above (the
nominal and the verdict of ITS tube in ITS mode when the program knows
the tube). Several checked measurements give a choice: a report each
into a folder, or one comparative report.

### Comparative Report

**Compare tab:** `Export ▾ → PDF` with several measurements checked →
*One comparative report* (`app/compare_report.py`).

Nothing is merged: every measurement is a row of one table and is
scored against the catalogue values of its own tube in its own mode, so
tubes of different types and one tube in two connections can stand side
by side.

- **Table** — tube and lamp (with the section of a double tube), name of
  the measurement, when it was taken, mode, the measured point the current was read at, Ia (the
  cathode current of a triode-connected pentode) and S, each with its share
  of the nominal under it, Ri and µ of the record, and the verdict beside the
  figure it goes by: the mean of those shares. Notes under it say what each
  kind of tube is compared with and the scale of the verdict.
- **Plot** — the curves of all the measurements on one plot, a colour,
  a line style and a marker per measurement.
  - A scan taken at several screen voltages is drawn at ONE of them —
    the nearest to the catalogue point of its tube, the highest when the
    catalogue names none; the legend names the voltage. The families of
    several screen levels of several tubes on one plot cannot be told
    apart.
  - A measurement whose screen follows the anode is drawn by its grid
    voltages alone.
  - A marker stands at a few points of a curve, not at each, and the
    markers of different tubes stand at different points.
  - The legend stands above the curves: the current axis is raised by
    the room it takes.

The plots a document draws itself (this one, the plot of a certificate,
the per-lamp plot of the *separate* reports) carry the grid voltage at the ends
of the curves — tubes scanned at other voltages than each other lie on one
plot. Curves of one voltage that end in one place share a label, here as on the
plots of the window; where they end
apart each has its own, in the colour of its tube. They are drawn in black on
white, and take what the user chose in the *View* window: the colours
of the tubes, the line width (never a hairline), the size of the
markers and whether they are hollow, how many points apart they stand,
the grid and the size of the text.

### Amplifier Analysis PDF Report

**Button:** `Export PDF` in the Amplifier panel's Results section.

Exports the last analysis (`app/amp_report_pdf.py`, QTextDocument-based)
in the configured report language (`report_language` — the panel itself
stays in the UI language):

- **Title** — the tube, the lamp, the section of a double tube and the
  mode of the data that were ANALYSED (a measurement shown from Compare
  brings its own, whatever the lamp selector says), and the second tube of
  a mismatched pair by what the lists of series call it: its lamp and the
  name of its measurement.
- **Header** — the data and what the figures were computed on, the
  stage in words (`app/stage_text.py`, the same text the measurement
  report uses): circuit, Ub, the load of that circuit (Ra, Raa of a
  pair, Rk and Rl of a follower), windings, bias, the drive and who
  chose it, Ug2; the HD method asked for and the one used.
- **Results** — the text of the panel, rebuilt in the document
  language.
- **Harmonics** — a table of every computed harmonic in per cent of the
  fundamental and in decibels, with the source and the method it is of; what
  is below 0.001 % is the rounding of the solve and is not given as a figure.
- **LTspice verification** — the comparison table, rebuilt in the
  document language. A verification belongs to the stage it ran for:
  the section is offered beside that stage alone, else greyed out with
  the reason (not run, still running, not finished, of another stage).
  The table names its columns in words, says
  what the simulated model is, prints a dash where the reference value
  prints as zero, and names the working files without their folder.
- **Optimizer** — what it was asked (target and constraints), the
  points it offers, and whether the stage analysed is its best one: told
  by all the point is given by — circuit, Ub, bias, screen voltage, load,
  drive, windings — as closely as the fields of the panel hold it. The
  load is named as the circuit has it (Ra, Raa, Rl).
- **Pictures** — THD and Pout against the drive, distortion against the
  load, the Pareto plot of the optimizer (pictures of the plots of the
  window, taken as described above).

The same options dialog applies (own section set, remembered separately
from the scan report); sections without data are greyed out with the
reason. A figure never parts from its caption at a page break, two
figures share a page, and every page carries a footer with its own
number (`app/pdf_doc.py` lays the pages out — the comparative report and
the matched-tubes certificate are printed by it too). The text of these
documents is laid out for the printer, so a point of text is a point on
the page; their tables are opened by one piece of markup
(`pdf_doc.TABLE_OPEN`).

### LTspice Verification

**Button:** `Verify in LTspice` in the Amplifier panel's Results section
(requires LTspice at the standard install path and measurement data).

Simulates the analyzed circuit in LTspice batch mode
(`lm19/ltspice_verify.py`). The fitter combo next to the button selects
the simulated model: `Auto (as analyzed)` follows the analysis source;
an explicit Koren/Dempwolf/Reefman choice always runs a fresh fit of
that type (the table basis names it). By default a model fit is
exported to a `.sub`,
a purpose-built netlist reproduces the engine's idealization — not its
formulas — (fixed V-source bias, ideal choke / perfectly-coupled PP
output transformer), and a 1 kHz sine at the analysis drive is run
through `.tran`/`.four`. The comparison table (THD, HD2/HD3, fundamental
Pout, average Ia) labels the basis of both columns. Options:

- **Amplitude sweep** — additional runs at 25/50/75% drive, each against
  the engine's THD-vs-drive sweep read at its drive (between the rows of
  the sweep, as its curve is drawn); a drive outside the rows of the
  sweep gets a dash — the nearest row would be the figure of another
  drive.
- **Two-tone IMD** — SMPTE 60 Hz + 7 kHz (4:1), the same two tones at
  the same peak drive as the IMD line of the panel, IMD2 and IMD3 with
  the panel's two decimals. LTspice has the reactances of the circuit,
  the analysis does not; the table says so.

Transformer windings are real windings: a screen tap and a cathode
winding are inductors on the same core as the anode winding (a negative
tap is a reversed winding), so the electrode voltages and the share of
the screen and cathode currents in the load come out of the circuit
itself — the simulation is an independent computation of the stage, not
a replay of the engine's laws. The winding resistance entered for the
stage is in the netlist as well and acts on the rest point only, as in
the engine. The load, the winding resistance and the windings are those
of the analyzed circuit (Ra_aa and Ra_dc/half for push-pull).

When the engine could not apply the windings — no tube model of a
matched pair, or the 5-point method on a pair — while the simulation has
them, the engine column is labelled "without the windings" and its
amplitude sweep is not offered as a reference.

An engine THD the 5-point method read without the third harmonic (no
measured level between the bias and the ends of the swing) is the
second harmonic alone: the table marks it "(HD2 only)" — in the stage
row and in each row of the amplitude sweep where it applies — and the
difference from the simulation is then no error of the engine.

When the analysis ran on a model source, the verification exports THAT
loaded model as-is (`export_spice_from_model`, no refit) — the table
basis says `loaded <type> model`. Otherwise a fresh fit of the analyzed
series' points is used and labelled accordingly.

The netlist calls the tube model with the pins the model has: a
scan taken triode-connected together with a pentode model is refused
with a message instead of failing inside LTspice on a node count that
does not match.

**A pair of two different tubes** is simulated as two: the netlist holds
two models, each made the way the first is — from the points of its own
tube, or its own loaded model — and the table names both, with the error
of each fit and the mean current of each tube. A second tube no model can
be made of is a refusal that names it: two copies of the first would be
another pair.

**A verification belongs to its stage** (`app/stage_check.py`): the tube
(its readings or its model), the second tube of a pair, every parameter.
Its table stands beside that stage alone. When anything of it changes, or
the plots are cleared, the table is taken off and its place says so; the
same goes for a stage changed while LTspice was running. The engine's
column is that of the analysis the verification was started from. A new
run takes the last one off whatever comes of it: after one that failed
there is none.

Runs on a background worker with Cancel. The figures of the stage are
those of the run at its own drive: a verification stopped before it says
that it was not finished and shows only the runs made, each at its drive.
The result becomes the `LTspice verification` section of the amplifier
PDF report. Working files live in
`%TEMP%\lm19_verify_*` (one directory per run; override:
`ltspice_verify_dir`); the bulky `.raw` waveforms are deleted after
parsing, the netlist/`.log`/`.sub` stay for traceability.

### Matched Pair/Quad Certificate

**Buttons:** `Certificate…` in the Health tab's Match panel and in the
Compare tab's match row (enabled while the match holds a group of tubes: tubes
left without a pair, or ranked against one by "Find similar", are none).

Generates a PDF certificate for one matched group
(`app/match_certificate.py`). A certificate is read by somebody who was
not at the bench, so it says what its figures are:

- **Title and group line** — the tube type, the group number, its size
  and δ with its quality tier.
- **Out of tolerance** — a group whose tier is worse than *good* still
  gets its document, under a banner saying in so many words that the
  tubes are listed together and are not a matched group.
- **Tiers** — the thresholds δ is read against (for a curve match they
  depend on the amplifier class).
- **How well δ is known** (Health) — the `±` of the match (see "How well Δ is
  known" under [Tube Matching](#tube-matching)); a tube whose repeated tests come
  out apart is named under the table with its figures.
- **What δ is** — for Health: the largest distance between two tubes of
  the group, the distance being the weighted difference of Ia, S and R
  as shares of the mean of the two compared (the weights and the matching
  protocol are those of the match the group came
  from); for Compare: 100 minus the match of the full curves over the
  points two curves share, weighted for the amplifier class.
- **Conditions** — the operating point and the mode (Health), the scan
  mode (Compare). A Health pool measured with the bias servo says so,
  with the range of the biases the tubes of the group needed (the point
  names the plan bias, and the Ia of each tube is the reference current
  the servo brought it to); under the strict protocol it adds what the
  Match panel says of such a pool — Ia barely tells the tubes apart. Under
  the shared-bias protocol the tubes are given at the plan bias instead, and
  the document names those whose S and R were recalculated to it.
- **Tubes** — a row per lamp: ID, measurement, manufacturing date and
  - Health: Ia, S, R, the deviation of each from the group mean in per
    cent (a dash for a figure that was not measured), the index; under the
    table what the index was taken against — the data sheet, or a reference
    of the type by its name. Indices taken against different references, or
    each against a baseline of its own, are figures of no one scale: they are
    no column of the table, but stand in a line that says so, each with its
    reference; nor is an index counted otherwise than a test counts it now
    (with an asterisk in the history). Then the spread within the group and, for
    the shared-bias protocol, the predicted imbalance of the quiescent currents.
    A tube whose test ran over its anode rating or on a cold heater is told of
    below, as the history does by its ⚠. A voltage the records do not hold is a
    dash;
  - Compare: the current of each lamp at the catalogue point of the
    tube, read off its curves at that point — measured there or between
    the measured points around it (a dash when the scan does not reach
    around it or the catalogue has no values for the mode), and S of
    the record.
- **Quad** — the pairwise table and the split into two pairs with the
  smallest larger δ, recommended for the two arms.
- **Plot** (Compare) — the curves of the GROUP's lamps only (other
  checked lamps never leak into the document), drawn like the plot of
  the comparative report: a colour, a line style and a marker per lamp,
  one screen level per scan, named in the legend.

The shared report-options dialog picks the sections; the certificate
language follows `config/app.json: report_language`. There are no
free-text fields by design.

### SPICE Model Export

**Menu:** `File → SPICE export`.

Fits a vacuum tube model to the measured data and exports a SPICE subcircuit
file (`.sub`). A dialog (`SpiceExportDialog`) lets the user choose the model
algorithm and optionally generate an LTSpice test schematic. The files written
beside it (`<name>_B.sub` — or `.lib`, where the file was named so — and the
schematics) are asked about when they are there. With a schematic the name has
to be in Latin letters: LTspice finds no file a schematic names in another
alphabet, and the program asks for another name before it writes anything.

**Topology auto-detection:** The model type is selected automatically based
on `tube_params.json`. For pentodes in triode connection (`ug2_mode =
"triode_connected"`), the triode model is used.

**Model algorithms:**

| Algorithm | Triode | Pentode | Best for | Source |
|-----------|--------|---------|----------|--------|
| **Koren** | 5 params (µ, Ex, Kg1, Kp, Kvb) | 6 params (+Kg2) | Triodes, in the form every simulator and library uses | Norman Koren, 1996 |
| **Dempwolf** | v2 + grid current | v2 + current splitting | Triodes (the closer of the two on 72 of 80 sets), pentodes (~80%) | Dempwolf et al. |
| **Reefman** | — | Derk/DerkE | Pentodes (alt.) | D. Reefman |

All models use unified pin naming: `A, G, K` (triode) or `A, G, K, G2`
(pentode), ensuring compatibility with a single LTSpice symbol.

Fitters use adaptive bounds based on estimated µ — low-mu power triodes
(6S19P, 6C33C, µ < 8) get wider parameter ranges. Reefman requires ≥ 3 Ug2
levels for reliable current splitting.

Benchmark: `python tools/fit_benchmark.py [filter] [--real] [--no-ref]` —
compare all three fitters on 86+ test datasets.

**Koren triode model** (5 parameters, 3-pin: A, G, K):

| Parameter | Description |
|-----------|-------------|
| **mu** (µ) | Amplification factor |
| **Ex** | Current exponent (replaces classical 3/2) |
| **Kg1** | Cathode current scale |
| **Kp** | Pinch-off (Region A control) |
| **Kvb** | Knee voltage factor (V²) |

**Koren pentode model** (6 parameters, 4-pin: A, G, K, G2):

All triode parameters plus:

| Parameter | Description |
|-----------|-------------|
| **Kg2** | Screen current scale |

The pentode equation uses `arctan(Ua/Kvb)` for the characteristic knee
and a separate screen current source `Ig2 = (Ug1 + Ug2/mu)^Ex / Kg2`.

**Fitting method:**
`scipy.optimize.least_squares` (Trust Region Reflective), bounded, 5000–8000
evaluations.

A Koren triode sets out from its own readings — the plane `Ia^(1/ex)` makes over
the grid and the anode voltage gives µ and Kg1 — and from the reference set of
the tube where `tube_params.json` has one; the nearer of what they come to is the
fit. A pentode sets out from the reference set.

**What a measurement does not give.** The file also needs the
interelectrode capacitances and the grid resistor; they are the reference's,
for the tube the data were taken on — not for the one selected for the next
run. The message after the export says whose they are, and warns when the
tube has no set of its own (they are then another tube's, which the header of
the file names too) or when the reference has none at all — no sheet prints
them, or it does not know the tube — and the file goes without. So does the
file of a pentode scanned in triode connection, unless the reference has the
capacitances of that connection too (KT88, 6SJ7): most sheets print those of
the pentode connection only, and with the screen on the anode they are
others. The anode pin of such a file carries the current of the screen as
well, as the wire to the anode of a stage does; the message says by how much
it reads above the curves of the anode. A reference model laid over a scan and exported as it is is of
the tube of the reference, capacitances included, and carries no
manufacturing date: that is of the lamp measured. When Compare writes several
files at once, it names only the files that depart from the ordinary.

The header of a file says where its numbers are from: the data sheet of the
capacitances; of a reference model written as it is, the document of that
model; of a fit to a scan without a screen current, the set its `Kg2` was
taken from.

**A fit is made to measured points.** The curves a fitted model leaves on
the plot are that model, not a measurement: a fit to them would report
its error against itself. A model picked as the source of the export
therefore stands for the measurement it was fitted to — its points are
fitted, in the mode they were taken in, and the RMS and the point count
of the message are those of the measurement. The same holds for tube B
of a push-pull pair. "Export loaded model" writes the model as it is,
without a fit: it is offered for whichever source of the list has one on
the plots. A model with no measurement behind it on the plot can
only be written as it is; asked to be fitted, the export says so and
writes nothing. Reefman, a model of a tube whose screen has a voltage of
its own, is greyed for a triode and for a pentode in triode connection.

**A loaded model with a pin for the screen, of a tube scanned with its screen
on the anode** (Dempwolf, or a reference model laid over such a scan) holds only
with that pin joined to the anode the way the screen stood in the scan. The file
is written, the message says how to join it, and no schematic is drawn: in one the
screen would stand at a fixed voltage, and the tube would be another. For a tube of
three pins let the export fit a Koren model.

**The source starts on the series the Amplifier panel analyses, and the
circuit on that of the panel** — the schematic is of its stage. The list of sources holds every series on
the plot by the names of the other lists, the current scan among them
(unsaved, it has no label of its own).

**The exported `.sub` file includes:**
- Comment header with fit quality (RMS / max error in mA).
- Fitted parameter values.
- Model SPICE equations (E1/G1 for triode, E1/G1/G2 for pentode).
- Interelectrode capacitances (if available in reference database).
- Grid current model (R + diode).
- Convergence resistors (1 GΩ).

Compatible with LTspice, PSpice, ngspice, and most SPICE simulators.

**LTSpice test schematic generation:**

When enabled in the export dialog, generates alongside the `.sub` file:
- `.asc` — test schematic with DC sweep (V1 = Ua, V2 = Ug1, V3 = Ug2 for
  pentode). Sweep parameters are extracted from measurement data.
- `.asy` — tube symbol (rectangle with labeled pins matching `.SUBCKT` order).
  A symbol the user has drawn over is replaced only after a question.

The user can open the `.asc` file in LTSpice and immediately run a DC sweep
to verify the fitted model visually. Templates are in `config/templates/`.

**Amplifier schematic export:**

When enabled in the export dialog, generates a complete amplifier circuit `.asc`
with the fitted tube model, ready for simulation in LTSpice.

Circuit types (each as a triode and a pentode template):
- **Single-Ended** — Ra load, cathode bias: the Rk that gives this tube the
  bias of the panel at this load, and the supplies higher by the drop
  across it (Ub of the panel is from anode to cathode); a capacitor holds the
  cathode for the signal. DC sweep around the rest of the stage by default,
  `.tran` with the swing of the panel and `.ac` as commented alternatives.
- **SE Transformer** — output transformer of coupled inductors
  (`K1 L1 L2 0.9995` — the leakage of a good output transformer), the
  load on its secondary, transient run.
  L_primary computed from Ra and f_low: `L = Ra / (2π × f_low)`.
  L_secondary from turns ratio: `L2 = L1 × Rload / Ra`.
  Parameters: Rload (4/8/16 Ω speaker), f_low (20 Hz default).
- **Cathode Follower** — anode direct to Ub, the Rk of the panel in the
  cathode, the load Rl behind a capacitor, transient run. The bias is
  the grid-to-cathode voltage of the analysis: the grid source stands
  on a net that holds the rest voltage of the cathode. The screen supply
  of a pentode follower is tied to the cathode.
- **Push-Pull** — two tube instances (X1, X2) on a real output
  transformer: a centre-tapped primary (two coupled halves, the primary
  sized by Ra_aa), the load on the secondary, antiphase drive, transient
  run.
  Supports matched pair (same model) and mismatched pair (two different
  `.sub` models with separate `.include` directives). Tube A and Tube B
  selected from available measurement series in the export dialog, which
  starts on those of the amplifier panel; the source is not offered for
  tube B.

**The transformer stages and the follower carry the operating point of
the analysis.** SE Transformer, Push-Pull and Cathode Follower are
written with the bias Ug1 of the Amplifier panel on the grid source and
with its swing as the drive (left on auto — the swing the analysis
took); in a transformer stage the cathode goes straight to ground or to
its winding. The exported schematic is therefore the analysed stage:
run in LTspice it delivers the output power the analysis shows (within
1.6 % for a pair and 0.4 % for a follower on the checked stages; a
single-ended stage gives less by what the copper of its winding takes,
4.6 % at 200 Ω and a load of 5.2 kΩ, 0.5 % with next to none). The run
settles to the mean current of the signal first, and its last 20 ms are
kept.

**The screen of a pentode schematic.** Its supply is the screen voltage
the stage was analysed at (the Ug2 level selected for calculation, or
the voltage given to a series without screen readings; the middle level
of the scan only when there is neither). A screen
resistor of the panel is written into the SE, SE Transformer and
Push-Pull schematics — one per tube, between what feeds the screen (the
supply, or the screen winding) and the screen, with the capacitor
across it when one is set — and the supply is then the voltage the
analysis feeds the resistor from. The capacitor is sized to hold the
screen for the whole run, the state the numbers of the panel belong to
(checked in LTspice: within 1.7 % of the analysis single-ended, 1 % for
a pair).

**Windings in the schematic.** The screen tap and the cathode winding of
the Amplifier panel are written into the schematic of a transformer
stage as extra windings on the same core: inductance by the square of
the turns, a share of the winding resistance by the turns, phased so
that the cathode rises when the anode falls and a positive tap makes the
screen follow its own anode (a negative one is the same winding
reversed). A triode gets no screen winding; a circuit without a
transformer gets none at all.

All templates use parameters from the Amplifier control panel (Ub, Ra,
Ra_dc, Ug2, Ra_aa, the Rk and Rl of a follower). The subcircuit name is derived
from the save filename, allowing multiple exports of the same tube type
with distinct names.

Every exported schematic is checked by LTspice itself in the test suite:
its netlist must leave no pin or net hanging loose, both tubes of a pair
must sit on their own inputs, a transient run must show the windings
delivering their turns ratios in the right phase, and the transformer
stages — with and without a screen resistor — and the cathode follower
must deliver the power of the analysis.

**LTSpice round-trip validation:** automated tests verify that exported models
produce identical Ia values when simulated in LTSpice batch mode (Koren,
Dempwolf, Reefman × triode/pentode). Parser: `lm19/ltspice_raw.py`.

**Technical documentation:** See `docs/SPICE_KOREN_MODELS.md` for Koren model
reference, `docs/TUBE_MODELS_COMPARISON.md` for algorithm comparison.

### CSV Export

**Menu:** `File → Export CSV`.

Exports the current measurement data (or multiple measurements from Compare tab)
as a CSV or TSV file. `File → Export` takes measured points only — the scan
or, without one, the measured series shown on the plot. The curves a
fitted model put on the plot are never among them (this holds for the
uTracer and SPICE exports of that menu too). Each measurement goes under
its own tube, lamp ID, name, date, S/R/K and mode: the lamp selector and
the lamp panel describe the next run. Several go out as from the Compare
tab (*Multi-export* below).

**Options dialog (CsvOptionsDialog):**

| Option | Values | Notes |
|--------|--------|-------|
| **Format** | Flat table (default) / Matrix | Matrix = parameter grid (Ua × Ug1) |
| **Separator** | Semicolon (default) / Comma / Tab | Semicolon is for the Excel of a country that writes 12,5: the figures have a decimal comma and the file the mark of a UTF-8 text. With a comma or a tab the figures have a point. Tab produces .tsv |
| **Include computed** | Pa, Pg2, Ik columns | Flat format only |

**Flat table format:**
- Comment header with metadata (tube type, lamp ID, the section of a double
  tube, name, timestamp, mode, SRK values, and what the scan set the grid to:
  `# Ug1 set: -12.3 V by 1 V` — the readings stand some hundredths of a volt
  off it, and by this the curves keep their names when the file comes back).
  A date that is that of a file and not of the measurement is said to be one:
  `# Date of the file: …`.
- Columns: `Ua`, `Ug1`, `[Ug2]`, `Ia`, `[Ig2]`, `Uh`, `Ih`, optional `Pa`, `Pg2`, `Ik`.
- Triode mode omits Ug2 and Ig2 columns.
- A reading a point does not have is an empty cell, not a zero.

**Matrix format:**
- Parameter selector: Ia, Ig2, or Pa.
- The rows and the columns are the levels the scan was taken at, told apart
  the way the curves of the plots are — not the readings, which differ by
  their noise from point to point.
- One block per level of a screen on its own supply; one block for a triode
  and for a pentode with the screen on the anode (`at Ug2=Ua`, with the offset
  where there is one).
- Header row: Ua values. Each row: `Ug1=<value>` followed by the parameter at
  each Ua; a cell the scan has no reading in is empty.
- Readings taken at one setpoint more than once share a cell: it holds their
  mean, and a comment above the block says how many cells do.
- A matrix is a table to look at: the program does not take it back.

**Multi-export** (from Compare tab):
- "All in one file" — single CSV with extra `Series`, `Lamp_Type`, `Lamp_ID`, `Mfg` columns.
  A comment for each measurement says its date, tube, ID, section, mode and
  when the tube was made; by it the import takes the measurements apart again.
  (A measurement may be called `#2 after 10 h`: a line that has the cells of the
  table is a row of it, whatever its first cell begins with.)
- "Separate files" — one file per measurement in a selected folder. The name
  of the file says the section of a double tube
  (`ECC83_L1_section2_scan.csv`), as those of the `.utd`, `.sub` and PDF files
  Compare writes several of at once do. What the ID or the name repeats is said
  once: an import, whose ID and name are those of its file, is `EL84_L1.csv`.
- Measurements of one lamp under one name are told apart by the section of
  the tube, then by their turn: `scan · 1` and `scan · 2`, `scan` and
  `scan (2)`. Two lamps keep a name they share: the ID stands beside it. A
  matrix names its measurement in the header of each block.

**Manufacturing date (`mfg_date`)** is an optional per-measurement field
(`YYYY-MM`). When present:
- Flat / matrix CSV: extra header comment `# Manufactured: YYYY-MM`.
- Multi-CSV: dedicated `Mfg` column (always present in schema; empty cell
  when source measurement has no date) and the comment of the measurement. A
  table processor makes a date of its own of the cell ("May 62"): the import
  goes by the comment.
- PDF report: header line `Manufactured: YYYY-MM` (hidden when empty).
- SPICE `.sub`: comment `; Manufactured: YYYY-MM` near the top.
- uTracer `.utd`: not exported (foreign format, schema fixed).

### uTracer Export

**Menu:** `File → uTracer (.utd)...`

Exports the current measurement as a `.utd` file compatible with uTracer3 GUI,
ExtractModel, Load Line Tool, and utMax.

**Options dialog (UtdExportDialog):**

| Option | Values | Notes |
|--------|--------|-------|
| **Curve format** | Output (default) / Transfer | Output = Ia(Va) with Vg stepping; Transfer = Ia(Vg) with Va stepping |

The dialog shows the resulting matrix dimensions (rows × columns) and a note
that Vs (screen voltage) and Vh (heater) are not stored in the `.utd` format —
Vs is encoded in the filename by convention (e.g. `EL84_250.utd`).

**One file — one tube at one screen voltage.** The format carries a single
matrix. A scan taken at several screen voltages is written as one file per
voltage (`EL84_150.utd`, `EL84_200.utd`, `EL84_250.utd`) into a folder you
choose, and the dialog says so before the export is confirmed; a single
file goes where you name it. Without a scan on the plot, every measured
series shown there is exported on its own, named by its tube type and tube
ID, and by the section of a double tube (the curves of a fitted model are not a
measurement and are left out). Nothing
is merged: levels or tubes written into one matrix would overwrite each
other cell by cell. A tube without a screen voltage of its own — a triode,
or a pentode scanned with the screen tied to the anode — is one file named
`<tube_type>.utd`.

**Output format details:**

- **Header (line 1):** `Va (V) Ia (mA)` for triodes, `Va (V) Ia (mA) Is (mA)` for pentodes.
- **Step line (line 2):** stepping parameter values, e.g. ` Vg = -4 V  Vg = -2 V  Vg = 0 V`.
  For pentodes, each step value appears twice (Ia + Is columns).
- **Data rows (lines 3+):** running variable value followed by current values.
  Voltages use adaptive precision (integer, 1dp, or 2dp). Currents use 3 decimal places.

**Screen current (Ig2/Is):** Automatically included when any point has
`|ig2| > 0.001 mA`. Negative Ig2 (secondary emission) is preserved.

**The matrix stands on the levels of the scan.** A scan reads its setpoints
back with every point, and the readings of one setpoint differ by their
noise (25.0 and 25.3 V, −7.05 and −7.06 V). Rows and columns are the
levels those readings gather into, not the readings themselves; several
readings of one cell are written as their mean. A tester may read one setting
of the anode a volt lower on some of the curves (240 V as 239): it is one row,
by the rule of the CSV matrix.

**The anode voltages of the matrix are those the curves have in common:**
a voltage where most of the curves that run past it were measured. A
point at a voltage only its own curve was measured at — the last point a
scan gives a curve just short of a limit, a point added by refinement on
that curve alone — would be a row of zeros for every other curve, in the
middle of what was measured of them; it is not written, and the message
after the export says how many measured points the files do not carry.
The CSV export carries every point. Curves that meet at no voltage at
all (data without a common grid) keep a row per voltage, as measured.

**Cells without a reading.** The format has no empty cell: where a curve
was cut short (a limit reached), the cell is written as 0.000 mA, and the
message after the export says how many of the cells of the matrix that
is. Other programs read such a cell as zero current.

**Filename suggestion:** `<tube_type>_<Vs>.utd` for pentodes (e.g. `EL84_250.utd`),
`<tube_type>.utd` for triodes.

**Round-trip compatibility:** Files exported by LM19 can be re-imported via
`File → Import → uTracer (.utd)...`: Ia and Ig2 come back to the 0.001 mA
of the format, Ua and Ug1 as the levels of the matrix. Vs and Vh must be
re-entered on import (not stored in `.utd`); cells without a reading are
not imported (see uTracer Import). Nor has the format a place for a screen that
followed the anode at a distance (Ua − 50 V): the message after the export says
so, and the CSV export carries it.

**See also:** the pages of the uTracer, <https://www.dos4ever.com/uTracer3/uTracer3_pag14.html>.

### JSON Measurements

All measurements are automatically saved as JSON files in:
```
measurements/<tube_type>/<lamp_id>__<timestamp>__<name>.json
```

Each file contains:
- Metadata: timestamp, tube_type, lamp_id, name, optional `mfg_date` (YYYY-MM).
- Scan settings: ua/ug1 ranges, uh, ih, the Ug2 mode and the screen
  controls of that mode only — the ug2 range of a screen on its own
  supply, the offset (`ug2_offset`) of one that follows the anode,
  neither for a true triode; whether the curves were refined
  (`refine`) and how many current samples a point was read from
  (`ia_samples`); the protection limits the run was taken under
  (`pa_max_w`, `pa_over_pct`, `pig2_max_w`, `pig2_over_pct`). Files
  written before carry every control whatever the mode, and are read
  as before: each key is taken only in the mode it belongs to.
- `curve_outcomes` — how the curves of the run ended: the number of
  curves per status (complete, stopped at Pa, at Pg2, at Ig2, by the
  user). The measurement report prints both.
- Zone parameters.
- S/R/K values and individual results.
- Full array of measurement points (`ua`, `ug1`, `ia`, optional `ug2`,
  `ig2`, `uh`, `ih`; `ia_range` = the firmware range the anode current
  was measured on, 0 = 20 mA / 1 = 200 mA, present when all samples of
  the point came from one range).

The scan controls stay editable while a scan is running, so the file
distinguishes two kinds of fields:

- **Run description** (tube type, topology, Ug2 mode, voltage ranges,
  heater setpoints) is captured when the scan **starts**. Re-arming the
  controls for the next run mid-scan does not rewrite what the finished
  measurement says about itself. The after-scan SRK measurement likewise
  runs with the started scan's Ug2 mode and heater expectations.
- **Measurement labels** (name, lamp ID, `mfg_date`, the bounds of the
  SRK zone) are read when the scan **finishes** — typing them in while
  the scan runs is the normal workflow. How the screen was driven inside
  the zone (a triode, a screen following the anode and its offset) is
  that of the started scan, and the file records the zone the S/R/K
  values were computed in. A zone lying between two grid levels of the
  scan is read from the levels on both sides of it (the label carries
  “~”). The timestamp marks completion (file names and history sort on
  it). **Another tube type chosen while the scan runs ends that**: from
  then on the panel and the zone are of the next run, and the scan keeps
  the labels and the zone as they stood for its own tube — whatever is
  typed for the next one. When its tube is chosen again before it ends,
  only what is changed from then on counts: an ID put right there goes into
  the file, with the date beside it; a date or a name put right leaves the
  ID of the scan; an ID that was typed for the other tube and still stands
  in the field does not count. The program never writes into the
  ID and the name itself (a date comes with an ID it was given for): what
  stands there is for the next run.

From then on the scan on the plot is of that lamp: its reports, its SPICE
and CSV files carry the ID and the date of the record, whatever is typed
on the lamp panel for the next one. S/R/K measured by the button after the
scan go into its report when they were taken on the same lamp and the same
section. A new scan takes the record of the one before away together with
its points, and so does `Clear`, with its verdict and its S/R/K; a run that
failed and was not saved keeps its points and its own record on the plot.

S/R/K of a tube that is not the one chosen any more are shown with its
name (`EL84: S: 10.14 …`), and the line comes back when that tube is chosen
again. What the line shows is what `Save` writes: S/R/K measured by the
button, with the zone and the connection they were measured in. (S/R/K that
belong to a scan are in the file of the scan, which is saved by itself.)

**`Save` writes what was measured by hand under the lamp it was measured
on**, its type and its ID — the S/R/K and, when they are included, the
points of the Manual tab. Measured while another lamp stood on the panel,
each is asked about: under that lamp; under the one on the panel now, when
its type or ID has just been put right or was typed only after the
measurement; or not at all. S/R/K that are in the file of a scan are not
written again under another lamp. A file is of one connection: S/R/K
measured in another than the points (the tube triode-connected, the points
at a fixed screen voltage) become a file of their own. The points show
their connection where the anode was moved between them; else it is that of
the radio button on the Measure tab. With nothing measured by hand it says
so and writes no file.

A file may write “no reading” as a null (converters of third-party data
do, for a screen current that was not measured): the key is then read
as absent. A point without a reading of Ua, Ug1 or Ia makes the file
unreadable — it is refused with a message, not loaded in part.

### Compare Tab — Multi-Export

**Button:** `Export ▾` dropdown on the Compare tab toolbar.

All four export formats are available directly from the Compare tab for
checked measurements:

| Action | Format | Extension |
|--------|--------|-----------|
| CSV | Flat table or matrix | `.csv` / `.tsv` |
| uTracer (.utd) | uTracer measurement matrix | `.utd` |
| SPICE export | Koren triode/pentode model | `.sub` |
| Export PDF | Measurement report | `.pdf` |

**Single measurement checked:** Opens the standard export dialog (same as
from the File menu).

**Multiple measurements checked:** A dialog asks how to export (uTracer
`.utd` is not asked: a file holds one tube at one screen voltage, so
measurements are always written each on its own):

- **Combined** — merge all points into one file and open the standard export
  dialog. Useful for aggregate analysis or a single SPICE model fitted to
  combined data. The manufacturing date goes into the file only when the
  lamps share it.
- **Separate** — select a destination folder, then each measurement is
  exported as an individual file with auto-generated names
  (`<tube_type>_<lamp_id>.<ext>`). Files are never overwritten — a `_1`, `_2`
  suffix is added if a file already exists. Errors per file are collected and
  reported at the end; an export that has written none is reported as failed.

**Format-specific notes for separate export:**

- **UTD:** A single format dialog (output/transfer) is shown once and applied
  to all files; a measurement taken at several screen voltages gives a file
  per voltage (`<tube_type>_<lamp_id>_<Vs>.utd`).
- **SPICE:** The model type is asked once, then each file gets its own
  model fit (auto-detected topology). The subcircuit is named after its file,
  so that two lamps of one type can stand in one schematic.
- **PDF:** Each PDF carries a print-resolution render of ITS OWN lamp's
  curves (one curve per Ug1/Ug2 level), plus the shared report-options
  dialog (sections, language).
- **CSV:** Uses the existing CSV multi-export dialog with "All in one file"
  or "Separate file per measurement" options.

---

## Import

**When it was measured.** The date of an imported measurement is the one its
file names: a `# Date:` comment or a column of dates of a CSV, `Date / time` of
a CurveTraceData file, a date in the comments of an eTracer file. A file that
names none (a `.utd` has no place for one) gives the date the file has on the
disk, and everything that shows it says whose date it is: the import dialog,
the description, a tooltip in Compare, the reports. The record keeps the source
under `timestamp_source` and the moment it was brought in under `imported_at`.
Measurements imported before are left with the date they have.

**What cannot be read is said.** Lines that hold no whole reading are counted
and named in a message; a file whose readings cannot be numbers is refused with
the point and the value. A number written as text (`"48.0"`) is read as the
number it is. A text file may be UTF-8, UTF-16 or in the code page of this
Windows.

**Which tube it is.** The type typed in the import dialog is looked up in the
tube reference by any of its names: `6П14П`, `el84` and `6BQ5` are all saved as
`EL84`, where the reference and a match look for them. The line under the field
says what tube it is, or that nobody knows it; a name of two cards (`ECL82`) is
left as typed. The kind of the tube and its heater voltage follow the type until
they are set by hand.

**How its screen was fed.** The mode offered is what the file reads, or says, of
the screen; where it holds nothing of one, that of the tube: a triode for a
triode and for a tube nobody knows. A pentode without a screen voltage in the
file is asked for one. With "triode-connected" the screen of every point stands
where its anode does.

**The same file again** is the same measurement: it takes the place of the one
imported before. Where the readings differ — the file has changed, or points
were cleaned out of the measurement — the program asks first; "No" keeps both,
and each of the two is known when it comes again.
The same file under another ID or name is another measurement.

What has just been imported is ticked in Compare and drawn.

### CSV Import

**Menu:** `File → Import → Import CSV`.

Imports measurement data from CSV or TSV files produced by other tube testers,
spreadsheets, or LM19's own CSV export.

**Workflow:**
1. Select a `.csv` or `.tsv` file.
2. **CsvImportDialog** opens:
   - Auto-detects separator (tab, semicolon, or comma).
   - Shows a preview table (header + first 10 data rows). A file may come
     without a line of headings: a first line with a number in a mapped column
     is a reading like the rest.
   - Each column has a dropdown to map it to an LM19 field (`Ua`, `Ug1`,
     `Ug2`, `Ia`, `Ig2`, `Uh`, `Ih`) or `skip`.
   - Column mapping is auto-filled from header names (supports aliases:
     `Va` → Ua, `Vg` → Ug1, `Vs` → Ug2, `Is` → Ig2, `Vh` → Uh, etc.).
   - Under each mapped column stands the **unit** it is written in. It is
     read off the header where the header names one in parentheses, in
     brackets or after a comma (`Ia (A)`, `Ua [kV]`, `Ia, mA`), also by its
     name (`Amps`) or in Cyrillic letters: V, mV, kV for voltages; mA, A, µA
     for currents; A, mA for the heater current. A header without a unit is
     taken as volts, milliamps and (the heater) amps — set another unit
     there if the file uses it; one with a unit the program does not know is
     named under the table. The values are converted on import.
   A file may write its grid without the minus (`7.3` for −7.3 V). Where no
   grid voltage of it is negative and the anode current falls as that number
   grows, the program asks whether to take the voltages with a minus; Enter
   says yes, and the description of the measurement says that it was done.
3. **ImportMetaDialog** opens for metadata not in the file:
   - Tube type (text).
   - Lamp ID (text).
   - Name (text) — default is the source file name (stem).
   - Description (multiline text) — prefilled from import metadata when available.
   - Ug2 voltage (V) — for files without a Ug2 column.
   - Uh heater voltage (V) — for files without a Uh column.
4. Imported points are added to the **Compare tab** as a new measurement entry.
   From there they can be overlaid on the main plot and analyzed.
5. The imported measurement is auto-saved to `measurements/<tube_type>/` using:
   `<lamp_id>__import_csv__<source_stem>.json` (no timestamp in file name).
   On collision, `_1`, `_2`, ... suffixes are appended.

**Supported sources:**
- LM19 CSV export (round-trip): the tube, the ID, the section, the name, the
  date and the mode come back with the points. A file of several measurements
  comes back as several, after one question that lists them.
- uTracer data exported via Excel/spreadsheet.
- Generic tube tester CSV with voltage/current columns.
- Comment lines (starting with `#`) are automatically skipped.

### uTracer Import

**Menu:** `File → Import → Import uTracer`.

Imports `.utd` files from the uTracer tube tester software ("Save Measurement
Matrix" format).

**Supported formats:**
- **Output characteristics** — X = Va (anode voltage), stepping by Vg (grid voltage).
  Each step produces an Ia(Va) curve at a fixed Vg.
- **Transfer characteristics** — X = Vg, stepping by Va.
  Automatically converted to LM19's standard output format.
- **Screen current (Is)** — imported as Ig2 when present in the file.
- **Screen on the anode** — a file that names the two as one (`Va=Vs`) is
  imported as a triode-connected pentode.

**Other kinds of measurement.** The uTracer also saves curves taken over the
screen or the heater voltage, or stepped in it. Such a file does not say what
the anode or the grid stood at: it is not imported, and the message names the
two voltages it was taken over.

**Cells without a reading.** The format has no empty cell, and a curve cut
short is stored with zeros in its place. The anode current of a tube falls
neither as its anode voltage rises nor as its grid voltage rises, so a zero
is such a cell where a lower anode voltage of the same grid level reads a
current (the curve was cut short above), or where a more negative grid
level reads a current at the same anode voltage (the curve was entered
from above and stopped before its low end — the hot curves of a pentode).
A reading is more than 0.01 mA. Such cells are not imported, and a message
says how many were left out. A zero with no current read below it either
way — the foot of the coolest curve, a curve of zeros (the tube is cut
off) — is a reading.

**Workflow:**
1. Select a `.utd` file.
2. **ImportMetaDialog** opens for:
   - Tube type — auto-guessed from filename (e.g. `EL84_250.utd` → type `EL84`).
   - Lamp ID — default is source file name (stem).
   - Name — default is source file name (stem).
   - Description — prefilled with parsed .utd metadata (format, Is presence, dimensions, filename).
   - Ug2 (V) — guessed from filename suffix (e.g. `_250` → Ug2=250V).
   - Uh (V) — not stored in .utd format, prefilled from lamp config if tube type is recognized.
3. Points are added to the Compare tab.
4. The imported measurement is auto-saved to `measurements/<tube_type>/` using:
   `<lamp_id>__import_utd__<source_stem>.json` (no timestamp in file name).
   On collision, `_1`, `_2`, ... suffixes are appended.

**See also:** the pages of the uTracer, <https://www.dos4ever.com/uTracer3/uTracer3_pag14.html>.

### CurveTraceData Import

**Menu:** `File → Import → CurveTraceData (.dat)...`

Imports raw `.dat` files from pypsucurvetrace/curvetracedata.

**Workflow:**
1. Select a `.dat` file.
2. LM19 parses measured columns from CurveTraceData:
   - Ua from PSU1 measured voltage.
   - Ia from PSU1 measured current (A → mA conversion).
   - Ug1 from PSU2 measured voltage.
   - Rows with limiter flag (`PSU1 limiter = 1`) are skipped.
3. **ImportMetaDialog** opens with prefilled values:
   - Tube type — guessed from path (`.../<tube>/data/*.dat`) or filename.
   - Lamp ID — from sample name/file stem.
   - Name — from sample name/file stem.
   - Description — prefilled from `.dat` metadata (`Sample`, `Date / time`, parsed point count).
   - Ug2 (V), Uh (V) — user-adjustable.
4. Points are added to the Compare tab and auto-saved to:
   `<lamp_id>__import_curvetracedata__<source_stem>.json`
   (collision-safe via `_1`, `_2`, ... suffix).

### eTracer Import

**Menu:** `File → Import → eTracer (.csv)...`

Imports CSV v2.0 files exported by eTracer curve tracer (Essues Technologies).

**Format:** Groups of 6 rows per curve-set: HV1_V, HV1_I, HV2_V, HV2_I, NEGV, SWEEP_SOURCE.
Header comments contain format version, ETD config path, sweep settings.

**Workflow:**
1. Select a `.csv` file exported by eTracer software.
2. LM19 parses:
   - Ua/Ia from HV1 rows, Ug1 from NEGV row.
   - Ug2/Ig2 from HV2 rows (for pentode and triode-connected modes).
   - Topology auto-detected: `triode` (HV2 off), `triode_connected` (HV2 linked), `pentode` (HV2 swept).
   - Trailing `nan` values stripped; incomplete curve-sets skipped.
3. **Heater voltage** resolved by priority:
   - Lamp config (if tube type is known).
   - Companion `.etd` file (if present next to CSV — extracts `HEATER_V`).
   - User input in ImportMetaDialog.
4. **ImportMetaDialog** opens with prefilled values:
   - Tube type — from CSV filename, cleaned of `_triode`/`_pentode` suffixes. Falls back to ETD header for filenames with spaces.
   - Topology/ug2_mode — auto-detected from HV2 settings.
   - Description — format version, curve count, sweep ranges.
5. Points are added to the Compare tab and auto-saved to:
   `<lamp_id>__import_etracer__<source_stem>.json`

---

## Figures and Fields

The program writes a decimal point everywhere — in its fields, tables, plots,
reports and files — whatever the language of Windows. Typed or pasted, a comma is
taken for it in any field. (The *Export CSV* dialog can write a file for an Excel
that expects a decimal comma.)

## Manual Tab

The Manual tab allows direct control of tube parameters:

| Control | Description |
|---------|-------------|
| **Ua, Ug1, Ug2** | Set voltages individually or all at once |
| **Auto** (beside each value) | Every change the user makes to the field goes to the tester by itself, 0.3 s after it: a typed value — on Enter, the arrows and the wheel — when they stop. A figure left without Enter stays in the field and is not sent, whatever was clicked; Enter in a field just emptied sends nothing, and the wheel leaves a figure still being typed alone. What is sent is the whole figure of the field: after a reset, which does not touch the fields, one arrow puts back the voltage shown there. A reset, `Apply All`, the tick taken off and a port opened or closed cancel what still waits. A field filled by `From Lamp`, `Read All` or a record of Tube Health is not sent either: it waits for `Apply All` |
| **Uh, Ih** | Set heater voltage/current; 0 switches the heater off, both its setpoints. Only the one the switch stands on can be set: the field of the other is not in force |
| **Anode (An) + Set** | Independent local anode selector on Manual tab (1/2) with explicit Set. Any switch of the anode takes the screen and the anode to 0 first and waits for them to come down: switched under voltage, the relay left the screen fed beside an anode with nothing on it. They stay off — the status line says so |
| **From Lamp** | Load the nominal parameters of the selected lamp and the anode its card measures with; nothing goes to the tester until `Apply All`. A voltage the tester does not reach (350 V of a 6L6G) is told, with what stands in the field instead |
| **Read All** | Read the setpoints the tester holds into the fields as they were asked for, the anode and the way the tube is heated: `Apply All` after it changes nothing |
| **Reset HV** | Screen and anode to 0, grid to the cutoff bias (keeps heater) |
| **Take Point** | Capture a single measurement point |
| **Add to Main Plot** | Send manual points to the 2D plot, as a series of the lamp (type and ID) that stood on the Measure tab when they were taken; taken on several lamps, they are of none of them |
| **Save** | Save the points (when included) and the S/R/K measured last as a measurement of its own, under the lamp they were measured on, with the anode and the date the lamp was made; points of two anodes are two measurements |

A bias typed without its minus is taken as negative. A supply that is to be off
is told a plain 0, whatever its correction makes of one.

The real-time chart shows Ia and Ig2 over time with configurable colors.
`Apply All` sends parameters in a safe order, the anode first and the
screen last: `Ug2 = 0 -> Ua = 0 -> An -> heater (its other channel to 0) ->
Ug1 -> Ua -> Ug2`. `Auto` knows no order — it sends one field at a time —
which is why a card or a record is not sent by it: a screen fed before its
anode, or with the anode of the card not switched to, takes the whole
cathode current. A pentode whose card has its one anode on the other
position of the switch is asked about before anything is applied, by
`Apply All` and by the `Set` button (or `Auto`) of one voltage alike; who has
said yes is not asked again of that tube on that anode. A voltage sent by
itself goes to the anode the switch shows: the tester, which a run may have
left on the other one, is put there first.

**Over an error of the tester nothing that feeds the tube goes out.** The
protection of the tester takes its setpoints off once and holds the error
until its knob is turned; the anode does not trip a second time. So the
tester is asked before the anode, the screen or the heater is commanded —
by a `Set` button, `Auto`, `Apply All`, the test values of the Calibration
tab, the heater fields of the window — and while the error stands the
value is not sent: the status line names the error and says to turn the
knob. Zeros, and the bias of the grid, go out at any time.

**What is sent by hand is confirmed.** The tester drops a command with a byte
spoiled on the way without a word. So it is asked whether it holds what it was
told — a voltage, a zero, the bias, the anode — and told once more if it does
not; what does not get there is named in the status line, and `Apply All` stops
at it: 250 V do not follow a bias that has not come.

**A screen without an anode is told of.** With the anode taken off by its `Set`
button, or the screen put on alone, the screen takes the whole cathode current:
7.75 W on an EL84 of 2, and the protection of the tester does not see it. The
status line says so, with the power and the limit of the card, for as long as
the screen draws a current. It says so, too, of a screen that takes more than the
card of the chosen tube allows beside an anode that has its voltage. Nothing is
done about either: on this tab the user does what he likes.

The heater is guarded at two levels, because `Apply All` commands the
heater and the HV in one shot — on a cold or starved tube the anode
voltage lands on an unemissive cathode.

**Inline marker (advisory, 5 %).** A warning glyph appears next to the Uh
or Ih field whenever that setpoint is off the selected lamp's rated heater
by more than `HEATER_NOMINAL_TOLERANCE_PCT` — the same band that drives
the off-nominal badge in the live panel. The tooltip names the lamp and
its rating. A value dialled into the channel the lamp is not heated
through is flagged too. The marker is re-judged on every spinbox edit and
whenever the selected lamp changes.

**Apply All gate (blocking, `app.json: manual_heater_tolerance_pct`,
10 %).** Before commanding anything, `Apply All` checks two independent
things and reports every failing one on its own line of a single dialog:

1. the setpoint against the lamp's rated heater — a 1 V setpoint held
   perfectly steady still starves a 6.3 V cathode, and an over-driven
   setpoint cooks it;
2. the live reading against that setpoint — a deliberate reduced-heater
   experiment is legitimate, but only once the tube has settled there.

Both comparisons are two-sided. Zero setpoints (Apply All would switch
the heater off) and a wrong heater channel for the lamp get their own
lines. Declining applies **nothing at all**, and a heater that cannot be
read blocks the whole action rather than putting HV on an unknown
filament. The individual `Set` buttons are deliberately left ungated -
they are the expert path, and auto-apply would pop a dialog on every
spinbox edit.
Common UI terms (`Ua`, `Ug1`, `Ug2`, `Uh`, `Ih`, `An`, `N`, `X`, `Y`, units)
are now centralized in the `common` i18n dictionary and reused across tabs.

---

## Tube Health

**Tab:** `Tube Health` — separate tab for quick assessment of tube wear
and remaining useful life without a full curve scan.

The tab uses a two-panel layout with `QSplitter` (default ratio ~1:2).
The left panel contains setup, plan, live display, actions, and results.
The right panel contains the history table and the unified steps/measurement
points table.

**The lamp** of a test is chosen on this tab, for itself: the Measure tab goes
its own way. A lamp just scanned need not be typed again: **From the scan**
beside the section puts here the type, the ID, the section and the manufacturing
date of the lamp of the last scan, also when its curves have been cleared off the
plots since. The button is off until a scan has been made since the start.

### Quick Health Test

**Button:** `Quick Test` in the Actions group.

Performs a fast multi-point measurement at the tube's operating point to
evaluate key health metrics:

| Metric | Meaning | Source |
|--------|---------|--------|
| **Ia%** | Anode current vs reference (%) | OP measurement |
| **S%** | Transconductance vs reference (%) | Ug1 sweep (S phase) |
| **R%** | Plate resistance vs reference (%) | Ua sweep (R phase) |
| **K%** | Amplification factor vs reference (%) | K = S × R; a pentode with its own screen supply — µg1g2 = S ÷ Sg2 (below) |
| **Rh** | Heater resistance score | Uh / Ih at OP |
| **Ig2/Ia** | Screen grid ratio (pentodes) | OP measurement |
| **Emission** | Cathode emission reserve | Ia(reduced Uh) / Ia(100% Uh); the reduced level comes from the plan (default 80%) |

**Composite Health Index** — weighted average of individual scores
(shipped `config/health.json` weights):

- Ia 35%, S 40%, Rh 10%, Emission 15% (if enabled).
- Every score is a percentage of the reference, clamped to 0…130. A
  percentage on the 130 ceiling reads **≥130** wherever it is shown —
  the history (and its copy and CSV), the result panel, the
  plan-current figure of the bias servo: the tube's own figure is that
  or more. The column still sorts by the number.
- Screen weight is **0** by default: the ratio is still measured and
  stored, it just does not enter the index until the weight is raised.
- Missing metrics are excluded and weights renormalized (configurable).
  For lamps with `ih = 0` in `lamps.json` there is no `Rh` reference, so
  the index runs on Ia/S/Emission renormalized over 0.90. While that is so of
  every card, the Index tooltip says that Rh is not counted.
- R% and K% are measured and stored but carry no weight. K% compares the
  same quantity on both sides: a triode and a triode connection compare
  K = S × R with the reference's K; a pentode with its own screen supply
  compares its µg1g2 (S ÷ Sg2, the µg2 column) with the reference's
  µg1g2 — the K a data sheet gives a pentode is that factor (EL84: 19),
  not S × R of its anode (440). A measured reference keeps the µg1g2 of
  its test; one saved before it did has none, and a pentode compared with
  it has no K%. Records already saved keep the K% they were saved with.
- **The Ia component is the current at the PLAN bias.** With the bias
  servo on, the measuring point is moved until Ia equals the reference,
  so `Ia%` there reads ~100 by construction; the index scores the
  plan-point current instead (`metrics.ia_plan_pct`), otherwise a worn
  tube would keep a third of the index at full marks. Without a servo
  move both are the same current. Servo measurements saved by earlier
  versions scored the servo-point current, so their index reads higher
  than a new run of the same tube would: the history marks it with an
  asterisk, and the tooltip gives the index as it is counted now.
- **The current is compared at the bias the reference stands at.** The grid
  of the tester stands some hundredths of a volt off the bias it was told —
  up to a fifteenth of the current of a tube with its point at −2 V, and a good
  tube read as worn. The current read is brought along the tube's own S to
  the bias of the data sheet, or to where the grid stood when a reference of
  the tester's own was read (`reference.ug1_off_v`; one saved without it does
  not tell, and the two currents are compared as they were read). The current
  shown, saved and exported is the one that was read; the tooltip of Ia and
  Ia% names the one that was compared (`health.compared_current`). An index
  saved without this has its asterisk where it moves by more than 1.
- The formula has one definition (`lm19.health.index_weights`), read by
  both the computation and the Index tooltip, which lists the weights in
  force and the verdict thresholds.
- The index is the tube's condition relative to its reference, not its
  remaining life: end of life is a threshold on a parameter (e.g. gm
  falling to 50–70% of nominal, depending on tube type and function),
  and the time to reach it varies several-fold between tubes of one
  type (see Sources at the end of this document).

**Verdict scale:**

| Index | Verdict | Colour |
|-------|---------|--------|
| ≥ 90% | Strong | Blue |
| ≥ 75% | Good | Green |
| ≥ 55% | Weak | Orange |
| < 55% | Replace | Red |

Thresholds are configurable in `config/health.json`. A worn cathode holds the
verdict down whatever the index (see *Emission verdict*); the colour of a row
and the filter of the history by the verdict go by the same word.

**Test sequence:**

1. (Optional) Auto-preheat check — verifies heater voltage/current is at
   least `preheat_required_ratio` (default 95%) of nominal and that the last
   warm-up ran to its end; a heater that is off, lower, or whose warm-up was
   broken off is warmed up by itself with auto preheat on, else after a
   question. The tube warms up with nothing on its anode and screen: what the
   Manual tab has left there goes off first. A value set low by hand in the
   fields of the Measure tab no
   preheat brings higher: once the heater stands at it, the test asks
   whether to measure there.
   The preheat is that of the tube chosen on this tab: its heater
   and warm-up from its card. Only when the Measure tab stands on the same
   type do the heater fields there apply, which may hold a value set by hand.
   One on its way back up — the emission step of the test before has just
   given it its whole voltage back — is waited for by the test itself.
   A heater the tube before left on — above the most this card allows, or
   held by the other heater setpoint of the tester — is not measured on:
   the tube is heated anew, by itself with auto preheat on, else after a
   question. Choosing another tube while the warm-up runs gives the test
   up and switches the heater off.
   **The heater is watched to the end of the test.** Every reading is
   checked against the heater the test started on; one that has moved by
   more than 5 % of it (0.2 V or 0.02 A at the least — the step of the
   reading) ends the test, and nothing is saved. A tube that cools down reads as a worn one:
   its emission falls with the heater, and the record would say so. The
   points of the emission test, where the test itself lowers the heater,
   are checked against what it asked for.
2. **OP phase — soft-start with Pa/Pg2 protection** (see below).
2a. **The hold at the point** (`Hold at the point` in the plan, with its
   seconds) — the tube stands at its operating point before the first reading of
   it. The heater warms the cathode alone; the rest of a tube is warmed by its
   own current, and for some minutes the current goes with that. Of seven EL84
   and an ECC82 held on the tester the current read at once was up to 5 % off
   the one it came to, and after three minutes none was off by more than 1 %.
   Meanwhile the point is read once a second or so: the live values, the time
   left and how far the current has gone are shown; the powers, the grid and
   the heater are looked at with every reading, as on the way there, and the
   stops act at once. A tube over its power is read there, as it was before there
   was a hold, but it is not kept: its anode is let up to the share of its rating
   set beside the seconds (`Pa ≤`, 120 % at first — a strong sound EL84 stands at
   110 % at its catalogue point), its screen up to 110 %. Above that the hold
   ends, the test goes on, and the result, the history and the record
   (`health.op_hold.cut`) say which power it was and what the limit. One that
   climbs over the limits of the way (`pa_safety_pct`, `pig2_safety_pct`) ends
   the whole test with the same dialog as there, and the dialog says how long the
   tube had stood at its point. Whether the tick is set at first, how many
   seconds it is and both limits are in `config/health.json`
   (`op_hold_enabled_default`, `op_hold_s`, `op_hold_pa_pct`,
   `op_hold_pig2_pct`); the program does not write there.
   The record keeps how long the tube stood and how its current went, a figure
   for every ten seconds (`health.op_hold`), and the seconds in
   `conditions.hold_s`; a test saved without them was read at once. Tests held
   for different times — by more than a fifth of the longer — are of tubes that
   are not equally warm: the plan and the result say so where that is the test
   and its reference, and a match where it is two tubes of a group.
2b. **Bias servo** (optional, `Bias to reference Ia` in the plan) —
   walk Ug1 in `bias_servo_step_v` steps until Ia crosses the reference
   current, then bisect inside the last step (never wider — the bracket
   is at most one step), and leave the tube there so every later phase
   measures at that point. Transconductance is a function of anode
   current, so S taken at a bias where Ia has drifted is not comparable
   with a reference measured elsewhere on the same curve. The stepped
   approach bounds overshoot to one step's worth of current (S·step);
   walking up additionally stops at `bias_servo_pa_ceiling_pct` of the
   trip limit of the anode power or of the screen power, whichever comes
   first, and takes no step that would go over it — by the last two probes,
   the first one by the S of the card — so the protection remains a backstop
   rather than the expected stop. The last step is then halved until the
   current is within `bias_servo_tol_ma` of the reference, or within 2 % of
   it where that is less (half a milliampere is no tolerance for an ECC83 of
   1.2 mA), or the bracket is as narrow as the grid can be told apart, 0.04 V.
   The servo goes no nearer to zero than the steps of S leave room for; where
   it cannot go on - there, or at the end of its excursion - it stays if it
   has come within 5 % of the current, and goes back otherwise. Each probe
   still passes the same Pa/Pg2 check as the OP ramp, the excursion is
   bounded by `bias_servo_max_shift_v`, and a trip restores the safe
   lock. The excursion limit is per-tube:
   `bias_servo_shift_margin × |ref − Ia| / lamp.s`, capped by
   `bias_servo_max_shift_v` — one park-wide constant was too small for
   a 6L6 and far too wide for a 12AX7; the applied limit is stored as
   `bias_servo.shift_limit_v`. The required bias itself is reported as
   `bias_shift_v` — a shifted bias with intact transconductance points at
   grid contamination rather than at wear.
   With the servo on, `Ia%` reads ~100 by construction (measured at the
   reference current), so the plan-point deficit is preserved separately:
   `metrics.ia_plan_pct` / `raw.ia_plan_ma` — shown as a suffix in the
   Result Ia line and in the history Δbias tooltip, and it is the figure
   the index scores for Ia. In the points table
   the servo rows are *Servo: probe* (tag `bias_servo`), *Servo: OP*
   (`bias_servo_op`, the ONE accepted measuring point, coloured
   like the OP row) and *Servo: back* (`bias_servo_restore`, back to the plan
   after a failure). SRK is always measured around a single point — the accepted
   one, or the plan bias when the servo is off or failed. If the reference current is
   unreachable inside the allowed excursion, the plan bias is restored
   and the status is shown next to Ia instead of silently measuring at
   the wrong point.
   A **reference made of such a test** holds the current of the plan as its
   current, and the one the servo had brought the tube to beside it: S, R and
   K are of that one. A test with the servo goes to it; a test without says
   that its S % and R % compare two currents.
   Saved `conditions` keep the PLAN bias plus a `bias_servo` flag — the
   servo outcome is per-tube data (`health.bias_servo.ug1`), so servo
   runs of differently worn tubes stay matchable against each other.
   Whether servo and fixed-bias runs share a match pool is the matching
   protocol's to say: Strict keeps them apart, Shared bias pools both at
   one operating point, Individual bias takes servo runs only.
   A failed servo run was measured at the plan bias and therefore
   counts as a fixed-bias run.
3. **S phase** — sweep Ug1 around OP (central difference or multi-point
   linear regression for transconductance S). Every point counts by the bias it
   was read at. A step that would take the grid to 0 V is cut to the room there
   is, to both sides alike. A point that stands so close to
   0 V that there is next to none (a triode of no bias at all) is
   swept below alone, by no more than 1 V, and S is read off at the point
   itself. The plan says either. Such an S is about 3.6 times less sure, and its ±
   tells.
4. **R phase** — measure at Ua ± δ for plate resistance R via central
   difference.
5. **Restore OP** — return Ua and Ug2 to nominal values.
6. **Emission phase** (if enabled) — measure Ia at 100% Uh, reduce to
   configurable ratio (default 80%), wait for stabilization, measure Ia
   at reduced Uh, restore Uh to nominal. A test that began on a lower heater
   ("Yes" to "Measure?") waits for the cathode at 100 % too, and its record says
   that the point, S and R are of a cold cathode: a ⚠ beside the index, in the
   result and in the history. One begun before the tube had stood its warm-up
   time on the right heater ("Yes" again) says that its figures may read low.
   Neither becomes the personal reference of its lamp by itself.
   Without this phase the operating point is read once more here (step *OP, end*):
   how far the current has gone within the test is told either way.
7. **Scoring** — compute all metrics, index, and verdict.
8. **Auto-save** — result saved to `health_measurements/`.

**Soft-start OP approach with Pa/Pg2 protection:**

To avoid frying a worn or defective tube on operator error, the OP
phase does **not** jump straight to the target bias. Instead:

1. Ug1 is set to the safe-lock value (`app.json:ug1_after_stop`,
   default −24 V) — the tube is biased fully closed. A grid that stands more
   than 2 V (or half of a small bias) more open than it was told is most likely
   shorted to the cathode: the anode and the screen are switched off, the test
   ends, and a message says so. It is looked at to the end of the test, for a
   short may come with the heat; a scan and the S/R/K measurement do the same.
2. Ua is set to target.
3. Ug2 is set to target for pentodes. A true
   triode has no screen: whatever the Manual tab or the tube before left on
   that output is switched off at the start of the test.

   −24 V does not shut every tube: with 300 V on its screen an ECL82 draws
   there more than its power. So the one of the two that tells on the current —
   the screen, or the anode of a triode — goes in one step only as far as the
   lock shuts the tube by the amplification factor of its card, and from there
   25 V at a time, read and checked against the same limits as below after each.
   For most tubes that is one step all the way. Over a limit both voltages go
   off and the test ends with the same dialog, "at step 0".
4. **Ug1 ramp**: Ug1 is stepped from safe lock toward target in 1 V
   increments (`health.json:op_ug1_ramp_step_v`). After every step:
   - A fast single-shot read of Ua, Ug1, Ug2, Ia, Ig2.
   - Compare `Pa = Ua × Ia` against `lamp.pa_max × pa_safety_pct/100`
     (default 135% of the datasheet maximum).
   - Compare `Pg2 = Ug2 × Ig2` against `lamp.pig2_max × pig2_safety_pct/100`
     (pentodes only).
   - If either limit is exceeded, Ug1 is immediately driven back to
     the safe lock and the test aborts with a detailed dialog showing
     the trip point (Ua, Ug1, Ug2, Ia, Ig2, measured power, limit,
     datasheet value, ramp step, tube ID, mode).

This catches: shorted / leaky tubes, tubes with very high emission,
incorrectly set operating points, and incorrect Pa_max / Pig2_max in
the lamp config. It does **not** protect during the S/R/Sg2 sweep
extrema — those are very brief and bounded by δ from a known-good
OP. Hardware Er bits remain the last-resort safety net for them.

The ramp is configurable via `config/health.json`: `op_ug1_ramp_step_v`
(step size, default 1 V), `pa_safety_pct` (default 135%) and
`pig2_safety_pct` (default 120%). Tubes without `Pa_max` / `Pig2_max` in
`config/lamps.json` have their respective check skipped — after a question
([Before a Run Goes Past the Card](#before-a-run-goes-past-the-card)).

**A plan at the anode rating.** A catalogue operating point can sit
right at the rating of the tube (EL84: 250 V × 48 mA = 12 W = Pa max).
At a fixed bias the tube under test draws what it draws, so one that
gives more than the reference runs above the rating for the whole test —
below the protection threshold, and scored "strong". The program says so
twice and changes nothing else (the limits and the scoring stay as they
are):

- before the run, a warning in the plan when the plan point, at the
  current of the reference, stands at `pa_plan_warn_pct` of Pa max or
  above (default 90 %): below the rating it says how much stronger than the
  reference a tube has to be to run over it. Off the point of the reference
  the current is estimated — brought along the S and R of the reference — and
  the tooltip says that it is an estimate. Nothing is claimed where nothing can
  be: the tube has no `Pa_max`, the reference is of another connection, names no
  point or has no slopes to bring its current by — or the bias servo is on,
  which brings the current to the reference and the power with it;
- after the run, a line under the verdict (`⚠ The test ran at 129 % of
  Pa max (15.45 W of 12.00 W)`) and a ⚠ after the current in the **Ia**
  column of the history, with the same line as its tooltip. The result
  keeps the figures (`health.pa_op_w`, `health.pa_max_w`,
  `health.over_pa_max`); a reading within 2 % above the rating is the
  rating read with the error of the instrument and is not flagged. A record
  saved without these figures has the power counted from its own operating point
  and the rating of the card, and carries the same mark — in the certificate of
  a pair too. The ⚠ of a test off the point of the data sheet is given to such a
  record as well.

**Stop controls:**

- `Stop (keep heater)` — aborts the test but keeps Uh at current level
  for quicker subsequent tests. A warm-up the test was waiting for stops
  where it stands; the next test warms the tube up from there.
- `Stop / Heater Off` — aborts and sets Uh = 0 for safety.

After test completion (or failure), output voltages (Ua, Ug1, Ug2) are
reset to zero.

**However a test ends, the tab leaves it.** A result, a failure, a
tripped protection, either Stop button, the emergency stop of the
window, a start the tester did not answer, a preheat that failed or
timed out: after each of them nothing is waited for, `Quick test` is
available again, the progress bar is back at rest and the state says
what happened (`stopped by the emergency stop`, `error`, `idle`). A
worker that was told to stop hands in no result and its late progress
reports are not shown — the outputs may have been zeroed under its last
readings. A reading that fails while the test is starting (dead port,
silent tester) is reported in a dialog with its reason, and a failed
preheat ends the wait at once instead of at its deadline. A new test
takes the result panel back to "no result" as it starts: a test that
is stopped leaves the panel empty, never showing the result of the
test before (another tube's), and leaves nothing to be saved as a type
reference.

**The line after a Stop says where the resets left the outputs.** It
reads "Resetting the outputs…" until a reset has answered for every
output the Stop asked for — `Stop` and then `Stop / Heater Off` before
the first reset is done wait for both, and the heater is turned off
right after the first reset. Then it says what came of them: the
outputs no reset reached ("Outputs NOT reset: …"), or all reset with the
heater off — only when both heater channels were zeroed — or kept on.
A later reset takes off the line what it reached: once `Reset all` gets
through after a stop on a port that had failed, the line says the
outputs are reset, as the top bar does; a later reset that fails is
named in the top bar, not here. A heater said to be on and read off — the
tester was restarted — is said to be off. After "Disconnect only" in the middle of
a test the line says the tester stays at its last point until a reset
reaches some of what was left.

**The name of a new record** follows the tube type and the lamp ID —
"<type>_<ID>", or the name of the lamp's baseline — until you type a
name of your own, which then stays. A type not chosen yet leaves no
stray "_" in front of the ID. Records already saved keep their names; a
name "_<ID>" an old baseline or record carries (the default once made
before a type was chosen) is not taken as a name — neither from the
baseline nor by **Repeat test (load plan)**, which then names the record
"<type>_<ID>" and lets the name follow the lamp.

**Repeat test (load plan)** loads the whole plan of the record: a value
the record holds as empty (the δUg2 of a triode or a triode connection)
leaves its field as it is, and the values after it are loaded too.

### SRK Measurement (Health)

The health test measures S, R, K directly using configurable delta
voltages around the operating point, inspired by the µTracer Quick Test
methodology.

**S (transconductance):**

- `Points = 5` (default): two-point central difference at Ug1 ± δVg.
  S = ΔIa / ΔUg1.
- `Points > 5`: multi-point Ug1 sweep across [Ug1 − δ .. Ug1 + δ],
  S computed by linear regression.

**R (plate resistance):**

- Always two-point central difference at Ua ± δVa.
  R = ΔUa / ΔIa (kΩ).

**K (amplification factor):** K = S × R.

**Sg2 (screen grid transconductance, pentode mode only):**

- Two-point central difference at Ug2 ± δVg2 (at OP Ua and Ug1;
  the anode is restored to the operating point after the R-phase
  sweep before Sg2 is measured). Sg2 = ΔIa / ΔUg2 (mA/V).
- Only measured when `ug2_mode == "pentode"` (independent Ug2).
  Skipped for triodes and triode-connected pentodes.
- Default δVg2 = 5% of Ug2 (`delta_ug2_pct` in `health.json`),
  a share of its own beside the one of Ua and Ug1 (`delta_pct`).

**Steps a plan does not name** are taken by one rule — for the plan
the window fills in, for the test itself and for the preview of its
steps: `delta_pct` of Ua and of |Ug1| (5 % as shipped) and
`delta_ug2_pct` of Ug2, each held within its `delta_*_min_v` …
`delta_*_max_v` and set on the step of its supply. A plan without steps
is measured with the steps its preview shows.

**µ(g1→g2) (screen amplification factor):** µ = S / Sg2.

In datasheets this is the commonly listed "µ" for pentodes
(typically 10–30), distinct from the full µ(g1→a) = S × R which
reaches hundreds and is noisy due to high Rp.

**N (repeats):** Each point is read N times (default 5) with robust
averaging (median + outlier trimming) to reduce noise.

**Uncertainty estimation:** Relative uncertainty of S, R, K, Sg2 is computed
via error propagation from instrument precision (Ua ±1 V, Ug1 ±0.04 V,
Ug2 ±1 V, Ia noise) and displayed as `value ± abs_error` in the result card.
Implementation: `analysis.estimate_srk_uncertainty()`, `analysis.estimate_sg2_uncertainty()`.

All SRK math (linear regression, `compute_srk_direct`, `compute_sg2_direct`,
`compute_mu_g1g2`, uncertainty estimation) is in `lm19/analysis.py`, shared
between the health test and the main scan's `measure_srk`.

### Emission Test

**Checkbox:** `Emission enabled` in the Setup group (default: on).

Evaluates cathode emission reserve by comparing anode current at nominal
vs reduced heater voltage:

1. Measure `Ia100` at `Uh = 100%` nominal.
2. Set `Uh` to `emission_uh_ratio × Uh_nom` (default 80%).
3. Wait for Ia to stabilize (dynamic criterion: `|dIa/dt|` below
   threshold over a sliding window).
4. Measure `Ia80` after stabilization.
5. Compute `EmissionRatio = Ia80 / Ia100`.
6. Restore Uh to nominal.

`emission_score` normalizes the ratio against `reference.emission_ratio`
when the active reference carries one (personal baseline / type ref /
type median), otherwise against `health.json: emission_ratio_nominal`
(0.90). The base actually used is stored as `metrics.emission_ratio_ref`.

**Stabilization parameters** (all configurable in `health.json`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `emission_stable_warmup_ratio` | 0.50 | Fraction of warmup_s for t_max |
| `emission_stable_min_s` | 35 | Least time: no current passes for settled before it |
| `emission_stable_max_s` | 120 | Maximum stabilization time |
| `emission_stable_slope_threshold_ma_per_s` | 0.01 | dIa/dt threshold of a large current |
| `emission_stable_window_points` | 5 | Sliding window size |
| `emission_sample_period_s` | 2.0 | Ia read interval during wait |

A current has settled when, past the least time, it goes on by less than 0.2 %
of itself in a second, and by no more than the threshold above: 0.01 mA/s is
0.03 % of the current of an EL84 and 0.9 % of that of an ECC83, whose cathode
was still cooling when its emission was read as "normal". The least time is
there for a worn cathode: on its way down its current stands for a while before
it falls. t_max is never less than the least time and one window of readings.

During stabilization, the Live Panel updates in real-time: Ia, Ig2,
Uh, Ih, and Pa are refreshed on every sample. The progress line says about how
long is left and how long it may take at most.  If t_max is reached without
stabilization, the record says so (`health.confidence` is `low`), and so do the
Emission line of the result and the Emission column of the history: a ⚠ with the
seconds waited. A sweep cut short by its time limit is told there too.

**Choosing the emission mode:** the plan's emission-mode list explains
each mode on hover — what it does, what it is for and how to read its
result. A single point is the quick check for sorting many tubes (read
the Emission ratio against the configured scale); the sweep is the
precise one for borderline tubes and for bench tubes whose wear is
followed run to run (read the Reserve column; it takes up to
`emission_sweep_max_total_s` per tube). The thresholds and the time
budget in those tooltips are read from the configuration in force.

**Deep emission (sweep mode):** instead of one reduced-heater point, the
heater walks a descending grid (`emission_uh_sweep_steps` points down to
`emission_uh_sweep_min_ratio`), stabilizing at each. Ia(Uh) rides the
space-charge plateau while emission is abundant and collapses once it
becomes temperature limited; the transition is the **knee**. As the
cathode's emitting material is consumed the knee migrates toward higher
heater voltage, which makes its position a more direct wear measure than
any single-point ratio.

The knee is located the classic Miram way — as the **intersection of two
fitted lines**: the plateau line and the emission-branch line. The
plateau is fitted, not assumed flat: a real tube's plateau sags several
percent by 80% heater (cathode temperature shifts the contact
potential), and measuring the drop from the extrapolated plateau LINE —
rather than from Ia at nominal — keeps that sag from reading as a knee.
When the configured grid does not bracket the falling branch, the sweep
**descends adaptively**: it keeps stepping down at the grid pace until
the branch holds two points, bounded by the absolute floor
`emission_uh_sweep_abs_min_ratio` (default 50% — brief starved operation
is standard Miram practice, but below that the thinned space-charge
cloud stops shielding the cathode from ion bombardment, and Ia is too
small to measure; the last step clamps to the floor). Outcomes:

- two or more falling points — true two-line knee, confidence `ok`;
- exactly one — the knee is bracketed but its slope is not: bracket
  midpoint, confidence `low` (⚠ on the Em line);
- none down to the floor — `below_range`: reserve reported as a lower
  bound (`>N%`), knee unknown — the honest answer for a fresh cathode;
- no plateau at all (the curve is one steep line) — the tube is
  emission-limited at nominal already: reserve 0, confidence `low`.

What counts as steep. The plateau of a healthy cathode leans a little: a
cooler cathode acts as a little more bias does. Sound tubes of five types
lost, by their current at 80 % of the heater, a fifth of it over the whole
heater voltage and what one volt of bias takes besides: 0.27 of the current
a 6P1P, 0.42 an EL84, 1.02 a 6AC7, which gives ten milliamps at 9 mA/V. The
line may lean by a third more than that for its tube, and by the current
itself over the heater voltage at the least (1 % of the current per 1 % of
the heater). Steeper than that it is the branch, and a point that tilts the
line past it is the first of the branch, not the next of the plateau. A
tube whose own plateau leans more than 1 % per 1 % — a 6AC7, an ECC83 — is
always told with confidence `low`: its tilt and a cathode that gives out
look alike.

The history finds the reserve in the sweep of a record anew, as a test made
now would (the files are not changed): one made when anything up to twice as
steep passed for a plateau told of a spent cathode "50 % or more". The heater
of each level is the one read beside its current, not the one read before it
had settled. A reserve that is an estimate — a single point beyond the knee, a
current that falls from the nominal heater down — has a ⚠, and says so.

The report carries the whole curve, `uh_knee`,
`emission_reserve_pct = (Uh_nom − Uh_knee)/Uh_nom`, `knee_confidence`
and the fitted `plateau_slope_ma_per_v` (a diagnostic in its own right).
The configured `emission_uh_ratio` always stays on the grid, so
`EmissionRatio` remains comparable with single-point measurements and
stored baselines. A wall-clock budget (`emission_sweep_max_total_s`)
truncates the curve, flags it and lowers confidence rather than running
unbounded.

**Emission sensitivity:** the ratio only discriminates when the tube is
deep in space-charge limitation at the test point. `Ik = Ia + Ig2` is
compared against `lamp.ia_max`; below `emission_min_ik_ratio` the result
is flagged `emission_low_sensitivity` and the panel qualifies the verdict
— a low-current operating point returns ~1.0 even from a depleted
cathode.

**Emission verdict (standalone):** absolute cathode-reserve scale, shown
in the result line next to the ratio. Unlike `emission_score` it is not
divided by any reference, so it stays honest when the reference itself
came from a worn tube. Thresholds: `emission_ratio_good_min` /
`emission_ratio_weak_min` in `health.json`.

| EmissionRatio | Code | Status |
|---------------|------|--------|
| ≥ 0.70 | `normal` | Reserve normal |
| 0.50 – 0.70 | `weakened` | Reserve weakened |
| < 0.50 | `exhausted` | Cathode exhausted (replace) |
| — | `na` | Emission test disabled / no data / another heater (below) |

Emission weighs 15 % in the index, and a tube with a spent cathode may stand
high by it. The cathode therefore holds the **verdict** by itself: weakened — no
better than "Good", exhausted — no better than "Weak", whatever the index; the
index stays as it is counted. It has a ⚠ in the Emission column of the history
as well. A record is judged by its ratio, so tests saved before there was a word
for the cathode are read so too; the files are not rewritten.

**The scale is made for 80 % of the heater.** At another share a sound tube
gives another ratio — a new EL84 at half its heater has half its current. A
ratio told further than 0.03 from 0.80 (`EMISSION_SCALE_HEATER`,
`EMISSION_SCALE_WITHIN`) is shown as a figure, with a ⚠ that says so: it has no
rating, the index does not count it, and a reference made of the test does not
keep it.

### What the Health test does NOT cover

A `Strong` verdict means "the metrics this instrument can measure look
good", not "the tube is sound in every respect". The hardware cannot
measure, and the test therefore never checks:

| Not measured | Why | Usual symptom it would catch |
|---|---|---|
| Grid current `Ig1` / grid leakage | The grid is driven from a low-impedance source; the classic method compares Ia at two different `Rg1` values, which needs a switchable grid resistor | Runaway bias in a fixed-bias amp, "the tube red-plates after 20 minutes" |
| Heater-cathode leakage | No isolated Uk/f source, and the check is only valid at full anode temperature anyway | Hum, noise |
| Inter-electrode shorts as such | Only visible indirectly, through their effect on Ia/Ig2 | Crackle, intermittent faults |
| Cathode interface resistance | Shows up as gm falling with frequency; a DC instrument cannot see it | "Sleepy" tube after long idle-biased service |
| Microphony, gas (as a direct measurement) | Needs mechanical excitation / a gas test circuit | Ringing, blue glow, drift |

The one indirect handle the instrument does have on the thermal failure
family is time at the operating point: several of these faults (thermal
runaway, gas, grid emission) only appear once the anode reaches
equilibrium, which takes minutes. The hold at the point gives them three,
or as many as the plan says: how far the current went meanwhile stands in the
hint of **Drift %**, with a ⚠ where that was much; one that has not come to rest
by then shows in the column itself, and one that climbs over the limit ends the
test. Treat a Quick-test
`Strong` on an unknown used tube as
"worth putting in a test amp", not as a clean bill of health.

### Reference Sources

Three reference modes for comparison:

1. **Datasheet** (default) — nominal values from `config/lamps.json`
   (Ia, S, R, K, Uh, Ih).
2. **Type Reference** — user-saved measurement of a known-good tube of
   this type. Multiple references per type are supported; one is marked
   `active`. Stored in `<health_refs_dir>/type/<tube_type>/<ref_id>.json`
   (`health_refs_dir` in `config/app.json`, default `config/health_refs`).
3. **Personal Baseline** — first health measurement of a specific
   `lamp_id`, used to track individual tube degradation. Stored in
   `<health_refs_dir>/personal/<tube_type>/<lamp_id>.json`; a double tube has
   one for each of its sections. IDs that differ in case alone are one lamp, any
   others are lamps of their own, whatever letters they are written in.

**Priority fallback:** Personal Baseline → Type Reference → Datasheet.
The **Ref** column of the history says which of them a test was
compared with, not the mode asked for: the first test of a lamp in the
Personal mode has no baseline yet and is compared with the data sheet,
and its Ref reads `datasheet` (the record keeps it in
`health.reference_kind`; a record written before that shows the mode it
was saved with).

**The operating point of a reference.** The current and the
transconductance of a tube belong to one operating point: the datasheet
values to the catalogue point of the tube (Ua, Ug1, Ug2 of
`config/lamps.json`), a type reference and a personal baseline to the
point of the measurement they were made of. Compared as they are read, the
figures of a test at another point would compare two operating points, not two
tubes: an EL84 wired as a triode came out at 120 at the −7.3 V of its pentode,
53 mA against the 34 mA its data sheet gives at −9.2 V. So **the figures are
worked out at the point of the reference by the slopes of the tube itself**: its
current goes on with the grid as its S says, and S with the current, by the
square root of it; a volt of the anode counts S × R times less than a volt of the
grid, one of the screen µg1g2 times less; S × R stays. (Of a reference made with
the bias servo S and R are of the current the servo had led its tube to: those of
the test go to that one.) On the scans of 23 EL84 and two ECC82 the current came
out within 2.3 % at another bias, and the index a point off as a rule; at another
anode voltage it is a triode's that is the least sure, within six points nine
times of ten. The index and the percentages so found carry **≈**, and their hints,
the line under the verdict and the plan say from where to where. The current, S
and R shown beside them are those that were read.
With the bias servo on S and R are of the current of the reference already, and
only the current at the plan bias is worked out: the ≈ stands at the index alone.
Where the current there would be more than twice another, or no slope was
measured, there is **no index and no percentages**: a dash, with the reason; the
plan says so beforehand where the slopes of the reference tell it. Against a
reference of another connection the figures are compared as they are, and the
index has a ⚠. A difference of one setpoint step (1 V of Ua or Ug2, 0.04 V of Ug1)
is the same point. The result keeps the point of the reference and the voltages
that differ (`health.reference_point`, `health.off_reference_point`), whether the
figures were worked out there (`health.carried`: true, false — too far, null — no
need: the same point, or another connection) and the current there
(`health.compared_current`). A record without `carried` compares two points: its
reference and its index have a ⚠, and the hint of an index taken against the card
tells what it would be now. A reference
that names no point (the median of several type references, a file
without its conditions) is compared without a claim either way.

**A pentode tested with its screen tied to the anode** (`Ug2 = Ua +
offset` in the plan) is another tube as far as its numbers go: an
internal resistance of a couple of kilohms instead of tens, a current
that flows into the anode and the screen together. Against the pentode
values of its card it reads weak whatever its state. So the **Datasheet**
reference is the one of the connection the plan tests the tube in:

- Where the card of the tube gives values for the triode connection (the
  `triode_connected` block of `config/lamps.json`, taken from a data
  sheet only), those are the reference, and their operating point is the
  one the data sheet gives for that connection. Choosing the connection in the
  plan puts its voltages, its bias and their steps there — −9.2 V for an EL84
  wired as a triode, −7.3 V for the pentode —; what has been set by hand stays,
  and a stored test loaded anew keeps the point it was made at. What the data
  sheet does not
  print for the connection (many give the current alone) is not
  compared: its percentage shows a dash.
- **The current compared is that of the anode and the screen together**
  — it is what a data sheet gives for the connection. `Ia %` and the
  current part of the index use it, a line under the verdict says so,
  and the bias servo, which watches the anode current, is given the
  anode's share of the reference current. The share of the screen
  current is not a part of the index in this connection.
- **So are S and R, against the data sheet**: it gives those of the two
  together as well. (A reference that was measured has those of its anode,
  and is compared with them.) The record keeps both: `srk.s`, `srk.r` of the
  anode, `srk.s_both`, `srk.r_both` of the two together.
- Where the card gives no values for the connection there is **nothing
  to compare the tube with**: no percentages, no index, verdict `N/A` —
  the heater and the emission alone say nothing of wear. The tube is
  measured all the same (Ia, S, R, K are shown and saved). The plan, the
  reference line and the result name the reason; a **Type Reference** or
  a **Personal Baseline** measured in this connection gives the tube
  something to be compared with.
- **A screen set away from the anode** (the plan's offset beyond the 5 V
  a screen "on the anode" stands within, either way) is not the triode
  connection of the card either — the card gives it with the screen on
  the anode, and twenty volts above it the tube draws another current.
  The **Datasheet** reference then carries no values, as above: no
  percentages, no index, verdict `N/A`; the plan, the reference line and
  the result name the offset (`health.reference_screen_away_v`). The
  scan verdict follows the same rule.
- **Apply from lamp** in the triode connection puts back the catalogue point
  of that connection (EL84: 250 V / −9.2 V) with the screen on the
  anode, and keeps the connection; a card without such a point leaves
  the point of the tube. Choosing another tube still starts its plan as
  a pentode.

**A measured reference belongs to the connection it was taken in.** A
Type Reference or a Personal Baseline keeps the conditions of its
measurement, the connection among them. A plan in another connection —
a pentode plan against a baseline taken with the screen on the anode —
is warned before the run (equal voltages do not make it the same point),
the result says "measured in the … connection; the reference was taken
in the … one", the history marks the reference cell, and the run
records `health.reference_connection`. The figures are still computed:
the plan is the user's to set. The anode-power forecast of the plan is
not given from such a reference.

**A reference is called by what it is.** The baseline of a lamp carries
neither a label nor an id: the reference line calls it "baseline of
<lamp>", not "datasheet"; the run records the name in
`health.reference_label`.

**The reference line names the reference the plan is checked against**
— it is written together with the plan's check, from the same reference:
a change of the lamp ID, the connection, the screen offset, the plan, the
servo or the reference updates both. Right after the first test of a lamp
it names the personal baseline that test made.

**A baseline is never written over unasked.** The first test of a lamp makes
its baseline, unless it has no current or no S to compare a tube by, or ran on a
heater that was not the tube's. One whose file cannot be read any more is left
as it is, and the tab says so: it may be all that tells what the tube was when
it was new. Another test is made the baseline from the menu of its row in the
history (*Make it the baseline of the lamp*; the question names both days).
When the record a baseline was made of is deleted, the program offers to delete
the baseline with it: left behind, it goes on being compared with.

**The active reference of a type** is the one tests go by until another is
picked in the list: the list opens on it. A reference can be deleted beside the
list; each stands there with the day it was made, and the **Ref** column names
the one a test was compared with.

**Values no tube can have are not compared with.** A measured reference
holding a current, a slope, a plate resistance, an amplification factor
or a ratio that is not a positive number (a failed measurement kept as a
reference: R −45 kΩ) has those values taken out when it is used: their
percentages show a dash, the reference line names them and asks for the
reference to be measured again, the log says so. The median of the
references of a type is taken without them. The file is not rewritten.

The result records `health.reference_no_values_for` (the connection the
card has no values for) and `health.cathode_current`. The same rule
draws the `S nom` line of the Gm map and the Curves plot: at the value
of the connection the shown data were taken in, and not at all where the
card gives none.

**UI controls:**

- `Reference Mode` radio/combo — select Datasheet / Type / Personal.
- `Type Reference` dropdown — appears when Type mode is selected,
  lists all saved type references for the current tube.
- `Set Active` button — marks the selected type reference as the
  active one for future tests.
- `Save as Type Reference` button — saves the current test result as
  a new type reference.

### Plan Settings

**Group:** `Plan Settings` on the left panel.

Editable parameters for the health test measurement plan:

| Control | Range | Default | Description |
|---------|-------|---------|-------------|
| **OP: Ua** | 0–1000 V | from lamp config | Operating point anode voltage |
| **OP: Ug1** | −100–0 V | from lamp config | Operating point grid voltage |
| **OP: Ug2** | 0–1000 V | from lamp config | Screen voltage (pentodes) |
| **Hold at the point** | on / off | `op_hold_enabled_default` | The tube stands at its operating point before the first reading of it |
| … its seconds | 1–1800 s, step 30 | `op_hold_s` | How long it stands there |
| **Pa ≤** | 100 % to `pa_safety_pct`, step 5 | `op_hold_pa_pct` | Up to what share of its anode rating it is kept there; above it the hold ends and the test goes on |
| **δ Ua** | 5–100 V, step 1 V | `delta_pct` of Ua within its limits, rounded to 1 V | Delta for R measurement |
| **δ Ug1** | 0.08–10 V, step 0.04 V | `delta_pct` of \|Ug1\| within its limits, rounded to 0.04 V | Delta for S measurement |
| **δ Ug2** | 5–100 V, step 1 V | `delta_ug2_pct` of Ug2 within its limits, rounded to 1 V | Delta for Sg2 measurement (pentodes) |
| **Points** | 5–21, step 2 | 5 | Total SRK measurement points |
| **N** | 1–50 | 5 | Repeats per measurement point |
| **Emission Uh ratio** | 0.10–1.00 | 0.80 | Uh ratio for emission test |
| **Emission mode** | single point / sweep (knee) | `emission_mode_default` | How the emission is tested: at one lowered heater voltage, or down a sweep of them |
| **Bias to reference Ia** | on / off | `bias_servo_enabled_default` | The servo leads the tube to the current of its reference before S, R and K are measured |

**Ug2 mode** (pentodes only):

- `Independent` — fixed Ug2.
- `Ug2 = Ua + offset` — Ug2 tracks Ua (triode-connected mode) with
  configurable offset.

Choosing either puts the point the card gives for that connection — its
voltages, its bias and the δ of each — except for what has been set by hand.

Both Ug2 mode controls and Emission Uh ratio are hidden for triodes
and when emission is disabled, respectively.

**`Apply from lamp`** button resets all plan parameters to defaults
calculated from the current lamp configuration.

**Validation:** the plan is checked as it is edited. What cannot be
measured — a δ below the resolution of the tester (1 V of Ua, 0.04 V of
Ug1), `Ua − δUa` below zero, a voltage of the plan the tester does not give (a
6L6G has its point at 350 V, the tester ends at 300) — is said in red and
switches the test off. The rest are warnings: the plan stands close to Pa
max at the reference current, or above it (said first, whatever else there is),
a phase is measured around another voltage than the plan's — R where the tester
ends, S where the grid would reach 0 V —, the reference is of
another operating point or connection, or the card has no values for the
connection. The column has room for a few lines; the tooltip holds the whole
text.

### Steps / Measurement Points Table

**Panel:** `Steps / Measurement Points` on the right panel (below
the history table).

A single unified table that serves three purposes across the test
lifecycle:

| Phase | Behaviour |
|-------|-----------|
| **Plan** | Shows planned steps (OP, S±, R±, Emission) with target voltages; current columns display "—" |
| **Live** | Updates rows in real-time as each measurement completes; auto-scrolls to the current step |
| **Result / History** | Filled from saved `measurement_points` when a history entry is selected |

**Columns:** Step, Ua, Ug1, Ug2, Uh, Ih, Ia, Ig2, Pa, Pg2, Details. A step has
one name in the plan, during the test and in a stored measurement
(`app/health_steps.py`): *OP*, *S−/S+* or *S1…Sn*, *R−/R+*, *Sg2−/Sg2+*,
*Emission 93 %* — the share of the heater it was made at —, *Servo: probe*,
*OP, end* — the point read once more by a test without the emission.
The plan of a sweep lists its levels and where it ends.

**Colour coding:** OP = green, SRK = blue, Emission 100% = light orange,
Emission on a lower heater = darker orange.

**`Copy points`** button copies selected rows (or all) to the clipboard
as tab-separated text for pasting into a spreadsheet.

### Health History

**Table:** Right panel, full-height.

Shows all health measurements for the selected tube type.

**Columns:** Timestamp, Lamp ID, Name, Mfg, An, Mode, Ua, Ug1, Ug2,
Index, Ia%, S%, R%, K%, Ia, Drift %, S, R, K, µg2, Emission, Reference, Sel, Grp.

**Drift %** is how far the anode current went from the first reading of the
operating point to the last one of the same test, at the same voltages: below
zero, it has fallen. Up to `drift_mark_pct` (3 %) the tube had settled; above it
the cell has a ⚠, the result a line, and the figures are better taken again once
the tube has worked for a while: it was not warmed through, was waking up after
years on a shelf, or has a poor contact. Of 177 tests of the bench the index of
those above 3 % stood 6.5 points off that of the last test of their tube, of the
others about one (medians). It says nothing of wear: a strong tube may drift and a
weak one not at all.
It is counted from the readings of the record, so tests saved before have it too;
it is empty where the point was read once, where the test began on a lower heater
than it ended on, or where the tester changed the range of its current in between —
the two ranges stand some tenths of a milliampere apart. A grid that came back some
hundredths off its bias — after the servo it always does — is allowed for by S. A
test with that ⚠ does not become the baseline of its lamp by itself, and the
certificate of a pair names it.

How far the current went before that, while the tube was held, is in the hint of
the cell, and where it was more than `op_hold_drift_mark_pct` (10 %) the cell has a
⚠ for it as well, the result and the certificate a line: warming up, the current of
the eight tubes held on the tester went by 5 % at the most, and more is a tube that
wakes up after a long storage or a poor contact. The figures of such a test are of a
current that had settled, and it may stand for its lamp. A hold that was cut short
has the ⚠ too.

**Headline columns Index and Ia** use bold font and a distinct light
background so the two most-scanned results stand out. The verdict row
tint colours every other cell but skips those two, so they remain
visually pinned even on Strong/Good/Weak/Replace-coloured rows.

Ua/Ug1/Ug2 show the operating point at which the measurement was taken
(from `conditions` in the JSON), so two rows for the same tube can be
compared apples-to-apples when bias differs. These three columns are
**hidden by default** — they rarely vary across a tube's measurement
history — and revealed by the `Show conditions` checkbox in the filter
row above the table.

Timestamp is displayed as `YYYY-MM-DD HH:MM`, the way every moment is written in
the program; the record keeps its seconds, and rows sort by them. Mfg holds the
manufacturing date, `YYYY-MM` as it is entered in the Lamp panel. Sortable
chronologically (lex order matches date order); empty cell shows `—`.

**An asterisk after a percentage or the index** marks a figure a test made
now would not give, though the tube be the same. A record keeps the
percentages it was saved with; when a card is corrected from a data sheet,
the same tube gives others, and the two beside each other read as wear.
The tooltip of the cell says what the value of the card was, what it is now
and — for a test at the point of the card — what the percentage would be.
The index is marked for what it is made of: the current, S and the share of
the screen current; R% and K% are shown and not counted. It is marked, too, when
the current in it was the one the bias servo had set, or was compared with the
data sheet off the bias of that sheet: the tooltip gives the index as a test
counts it now, with its verdict. A pentode tested
with its screen on the anode before the two connections were told apart was
compared with the values of the pentode: all its percentages are marked,
and the tooltip says so. So is the K% of a pentode tested before its card's
K — the gain of the first grid to the screen, S ÷ Sg2 — was compared with
that gain: S × R of the anode stood in it, most often at the ceiling, and it
tells nothing of the K the card had then. A percentage that stood at its ceiling (≥130)
tells only the most the earlier value can have been — the tooltip says
"or less" — and is marked where the card of today would give less than
the ceiling. A run compared with nothing (a connection the card has no
values for, a screen set away from the anode) has no marks. The files are
not rewritten.

Sel and Grp columns are hidden until a matching operation is run. When
shown they appear at visual columns 0 and 1 (leftmost) regardless of
logical column index.

**A ⚠** stands by a figure that has to be read with something: Ia of a test
that ran over the anode rating, the index of one made on a cold heater, a
current that had not settled or had gone far while the tube was held, an emission
read before it had settled or telling of a worn cathode, a reserve that is an
estimate, a reference of another point or connection. Hover the cell. The marks
are counted from the record, so tests saved before a mark existed have it too.

**Column widths:** Free-text columns (Lamp ID, Name, Reference) have
widths from `ui_theme.py` and are user-resizable; Lamp ID is as wide as the IDs
are, up to `HEALTH_HISTORY_LAMP_ID_MAX_WIDTH`, and its tooltip has a long one
whole. All other columns auto-size to content
(`QHeaderView.ResizeMode.ResizeToContents`) — the header width is the
minimum, so short headers never truncate longer values.

µg2 shows µ(g1→g2) = S / Sg2 for pentode mode measurements (structural
parameter, typically 10–30). Sg2 is saved in the JSON but not shown.

Index and percentage columns (Ia%, S%, R%, K%) are displayed as
integers.  Scan mode is abbreviated (Tri / Pent / TriC).  Rows are
colour-coded by verdict (Strong=blue, Good=green, Weak=orange,
Replace=red).

**Toolbar** (above the table):

- **Lamp ID filter** — show all or a specific lamp.
- **Copy** — copies selected rows (or all) to clipboard as TSV.
- **Export CSV** — saves selected rows (or all) to a `;`-delimited
  CSV file (UTF-8 BOM, opens correctly in Excel). It holds figures: the moment
  with its seconds and the whole year, a number without its mark, an empty cell
  for a dash; what the marks say is in the last column, **Note**.
- **Reload** — refresh from disk. A record whose file cannot be read is no row
  of the history: the button has a ⚠ then, its tooltip names the files, and a
  press of it says so.

A search that is not a finished expression (`L1 (`) is looked for as plain text,
and the field says so.

The filters of the toolbar (lamp, search, mode, verdict, group) hold
whatever fills the table anew: a new test, `Reload`, another lamp ID. A
match is of the history it was run on: with another tube type it goes, its
groups and its filter with it. The context menu acts on the selected rows
in sight — deleting does not reach a record a filter hides, though "select
all" takes it.

**Features:**

- Sortable by clicking column headers (default: timestamp descending); a dash
  stands last whichever way a column is sorted. The sorting and the rows chosen
  stay when the table is filled anew; after a test its own row is chosen.
- **Column header tooltips:** hovering a header of the history or steps
  table explains the column — what it means and how it is computed.
  Explanations that quote the configuration (index weights, verdict
  thresholds, emission thresholds, the 0…130 score limit) are assembled
  from the configuration in force, so they never contradict
  `config/health.json`. The Index tooltip also states what the index is
  not: it is the tube's condition relative to its reference, not its
  remaining life in percent.
- Clicking a row loads its result into the Result card — its title says whose
  it is and of when — and fills the steps table with its measurement points.
  **Delta** in the card is how far the index has moved since the test of the
  lamp before that one: of the same section, at the same point, with the bias
  servo or without it as this one, against the same reference. A dash — there is
  none. A test that was held for another time is named so in the hint.
- **Live vs stored view:** during a running test the steps table is a
  live view — planned points fill in under their planned names and
  Details, while bias-servo probes and adaptive-descent points (which
  the plan could not predict) appear under their own step tags, with
  the not-yet-reached tail of the plan previewed below. Servo rows
  carry live Details: each probe shows its deviation from the
  reference current ("→ ref 48.0 mA (Δ −3.8)"), so the convergence is
  visible row by row, and the moment a probe is accepted a dedicated
  event retags it as the OP row with its "Δbias" — no waiting for the
  test to finish. Clicking a history row mid-test switches the table
  to that stored measurement; live points keep accumulating in a buffer
  and the **⟵ Live** button (visible only in this situation) brings the
  process view back, nothing lost. Starting a new test always resets to
  the live view.
- History and Steps tables are separated by a vertical `QSplitter`
  (resizable by dragging).

### Tube Matching

Find similar tubes and group them into matched pairs/quads for push-pull
amplifiers.

**UI:** Left panel has two tabs — **Measure** (standard health controls) and
**Match** (matching settings and summary).  History table gains two columns:
**Sel** (●) marks every row that participates in the match (a double
tube matched by both sections, or as their mean, marks both its rows),
**Grp** shows group number (or Δ in "Similar to" mode; the anchor row
shows **★**).

**Two modes:**

For large sets the O(N²) pair-comparison loop is shown in a modal
**QProgressDialog with Cancel** (Compare tab) so the UI stays responsive
without spawning a worker thread. The dialog appears only if the run
takes longer than 500 ms; cancelling raises ``MatchCancelled`` which
the tab catches and discards — the previous match result is preserved.

- **Groups** — partition all tubes into pairs (2) or quads (4) of maximally
  similar tubes. Pair selection is configurable via the **Algorithm** dropdown
  in the Match panel:
  - **Tightest-first (greedy)** — default for Health tab. Picks the globally
    closest pair, locks both, repeats. Stops when `Max Δ` is exceeded. Best
    for **"select N best pairs from a box of tubes, return the rest"**:
    never sacrifices a tight pair to balance the overall sum.
  - **Optimal sum** — pairs as many tubes as `Max Δ` allows and, of such
    pairings, takes the one with the smallest total distance; a tube is in
    one pair at most (a matching in a general graph — Edmonds' blossom
    algorithm, `networkx.max_weight_matching`). Best when every tube must
    end up in some pair within `Max Δ`. **Default for Compare tab** (the
    user can switch to greedy via the Algorithm dropdown).
  For groups of three and more the list offers two rules instead:
  - **Least spread overall** — the default. All the tubes are shared out at
    once: as many groups as Max Δ allows and, of such divisions, the one whose
    Δ add up to the least. The answer is looked for from several starts, the
    tubes sorted by strength among them, so it is never worse than sorting
    them by current and counting them off. Take it when all the tubes are to
    be used.
  - **Best group first** — the closest group there is, then the closest of the
    tubes left, and so on, for as long as a group is no worse than the worst
    one of the other rule. Take it to pick a few of the closest groups; the
    weakest and the strongest tubes are left over.

  By neither rule do the weakest and the strongest tube share a group while
  another group can be made — where they are the two furthest apart of the box
  (of five tubes of one current the odd one is told by its slope). The Δ of a
  group is that of its two furthest
  tubes. The two tabs persist the choices independently
  (`config/health.json: matching_algorithm`, `matching_group_rule` for Health,
  `config/app.json: compare_matching_algorithm`, `compare_matching_group_rule`
  for Compare).
- **Similar to…** — rank all tubes by distance from an anchor tube: the one
  whose row is selected when a button of the panel is pressed. With no row
  selected the panel asks which. The summary, the copied text and the CSV name
  the anchor.
  Two context-menu items in the history table: **"Find similar"** anchors
  on the clicked lamp's latest/best protocol-eligible measurement (under
  the individual-bias protocol that is its latest *servo* run);
  **"Find similar (this measurement)"** anchors on the exact clicked
  entry. In both cases the candidate pool and the protocol gates are
  built from the **anchor's own operating conditions** (including the
  bias-servo flag), not from the newest history entry. An anchor that
  cannot rank is a visible error in the summary ("no usable measurement
  in this pool" / "not eligible under the current protocol") — never a
  silently substituted lamp. Candidates cut by a protocol gate or by
  `Max Δ` appear in the **Unmatched** list instead of vanishing. Those found are
  ranked: `#1`, `#2` … in the summary, the copied text and the CSV, which name
  the lamp they were compared with.

**Distance metric:** Normalised weighted Euclidean distance on absolute
values (Ia mA, S mS, R kΩ) — not percentages, so results are independent
of reference source.  Each difference is a share of the mean of the two tubes
compared: δ of a pair is the same whatever other tubes the list holds, and δ of
a group is that of its two furthest tubes.  Weights configurable.  Pentode default: Ia 0.5, S 0.5,
R 0.0 (Rp irrelevant for pentodes) — `matching_weight_*` of
`config/health.json`.  Triode default: Ia 0.4, S 0.3, R 0.3.
Weights auto-switch when tube mode changes.

**How well Δ is known.** Two tests of one and the same tube do not come out
the same, and a Δ within that says nothing of the tubes. Beside the Δ of every
group stands `±`: how far apart two tests of one tube may come out, 95 times of
a hundred, counted with the weights of the match. It is read off the repeated tests
of these very tubes under the same conditions — off the differences between
neighbouring ones, the middle one, so that neither a tube that slowly ages nor
one test of another tube saved under its name counts for unsteady; the tests need
not take part in the match. Where a tube has few of them the usual spread
stands in, about 1.2 % of Ia and of S for one test, which makes ±3 % for a pair:
wider than the tier "excellent", up to 2 %. The tier (the colour, the word of the
certificate) goes by Δ itself. A tube whose tests stand more than twice further
apart than usual is named with its figures — a tube that wakes up from
test to test, above all. The `±` is in the summary, the copied text, a column of
its own of the CSV and the certificate. (A test read at once and one after a hold
are no repeats of each other.)

**Tubes read after different holds** may be a few per cent apart for that alone.
They are matched all the same; a line of the summary, the copied text, the note of
the CSV and the certificate name the groups and the holds.

**One lamp is one lamp however its ID is typed:** `P1_L2` and `P1_l2` are never
a pair, and share a baseline.

**A tube takes part when it has what the match weighs.** A pentode whose anode
resistance could not be measured is matched by its Ia and S, and its line says
that R was not measured; one that lacks a weighed figure is named among the
tubes left over, with the figure. When only the latest measurement lacks it, an
earlier one stands for the tube, and that is said too. Every tube left without a
group is named with why — in the summary, the copied text and the **Note**
column of the CSV.

**Matching protocol** (dropdown in the Match panel; default from
`config/health.json:matching_protocol`): what "matched" means depends on
how the target amplifier biases its tubes (Aiken / Apex / TubeSound
sources in `external_sources/theory/`).

- **Strict** (default) — bias-servo and fixed-bias measurements never
  mix: exact conditions match, the previous behaviour.
- **Shared bias amp** — one bias adjustment feeds both tubes, so they
  must draw the same current at the *same* grid voltage. Servo and
  fixed runs mix via the **plan-point current** (a servo run's op Ia
  sits at the reference by construction and says nothing about wear).
  S and R of a servo run are those at the reference current: they are
  recalculated to the current at the plan bias — S as the square root of the
  current; R so that S × R stays (triode), or against the current (pentode
  with a screen supply of its own) — and the tube is marked.
  Pairs whose predicted quiescent-current imbalance
  **δIq = |ia_plan₁ − ia_plan₂|** exceeds
  `matching_max_iq_imbalance_pct` (default 10 %) of the pair's mean
  current become incomparable **before** selection — the algorithm
  pairs the next-best candidates instead of dropping tubes. Each
  group's δIq shows in its summary header, in Copy groups text, in the
  CSV export (a permanent "δIq (mA)" column, dash outside this
  protocol) and as a dedicated line in the pair certificate.
- **Individual bias amp** — each tube has its own bias pot: the
  operator dials DC balance regardless of bias spread, so Ia carries
  no weight (the Ia spin greys out) and matching ranks S (and R) at
  the reference current. Only servo runs qualify, and each tube's
  |Δbias| must fit `matching_bias_adjust_range_pct` (default 30 % of
  the plan bias — percent, not volts, so the limit scales from a −2 V
  high-mu triode to a −60 V transmitting tube).

Under the strict and the individual protocol two servo runs are compared only
when the servo brought them to **one current** — one reference: S at 48 mA and
S at 36 mA are those of two operating points. Tubes kept apart so are told with
the currents; the shared-bias protocol compares them at the plan bias.

Gate thresholds are config-only (no UI spins); 0 disables a gate.

**A match that forms no group says why.** The summary then lists the
lamps left without a pair and names what kept them apart, with the
figures the match ran with: the gate of the protocol (δIq above its
limit, a bias shift beyond the range, or the figure it judges by
unknown), sections never compared, `Max Δ`; or why there was nothing to
pair — no measurement at the operating point, no servo run for the
individual-bias protocol ("test the lamps with the bias servo on"), no
measurement of the section chosen, fewer lamps than a group takes — in a
match of one section, the lamps measured on it, said so, while the list
of pools counts every lamp of the pool. In "Find similar" the same
reasons are said of the anchor: no other lamp in the pool, or other
lamps measured on the other section only.

**Settings:**

| Setting | Options | Default |
|---------|---------|---------|
| Use | Latest / Best (Index — among the measurements compared with the same reference as the latest, one whose index has an asterisk only where the lamp has no other) | Latest |
| Sections | Both (1↔1, 2↔2) / First only / Second only / Mean of the two | Both |
| Group size | 2–8, chosen or typed; a number out of the range is brought into it and shown so | 2 |
| Algorithm | pairs: Tightest-first / Optimal sum; three and more: Least spread overall / Best group first | Tightest-first; Least spread overall |
| Max Δ | 0 (no limit) – 100% | 0 |

**Sections of a double tube.** A tube with two systems in one envelope
(a double triode, a double tetrode) is matched by the sections the
circuit uses — the **Sections** list:

- **Both (1↔1, 2↔2)** — each section works in its own place. Section 1
  of a tube is compared with section 1 of the other tube, section 2
  with section 2; the distance of two tubes is that of their **worse**
  section, and the summary of a group gives both figures. The protocol
  gates (δIq, bias range) have to hold for each section.
- **First only / Second only** — the circuit uses one section; only its
  measurements are in the pool.
- **Mean of the two** — the sections work in parallel: a tube is the
  mean of its two sections.

A section is never paired with the other section of another tube, and
two sections of one envelope are never "a pair": tubes measured on
different sections cannot be compared in any mode and are listed as
unmatched. A tube with one system is its first section — every mode but
"Second only" matches such tubes as before. A match of one section that
finds no measurement of it says so — and only then: "Find similar" in a
pool with no other lamp says that instead. "Find similar" asks about the
section the list names, whichever row of the tube was clicked; "Find
similar (this measurement)" on a row of the other section is refused
with the reason.

A tube matched by both sections (or as their mean) marks **both** its
rows in the history — the reference lamp of "Find similar" too, with ★ on
both rows; the CSV export gives the figures that were compared
— a row per section, or one row of the mean with "1+2" in its **An**
column; the certificate prints the sections in rows of their own, each
read against the mean of the same section, and says how the tubes were
compared.

**Δsec column** of the history: how far apart the two sections of ONE
tube are — the same measure as the Δ of a match, this measurement
against the latest measurement of the other section of the same tube
under the same conditions (differences of Ia, S and R as shares of the
mean of the two sections, default weights of the connection). Sort by
it to pick the tubes with the most even halves; a tube measured on one
section shows a dash.

**Selection:** When a tube has multiple measurements, one is auto-selected
(latest or best by Index).  Click the **Sel** column cell of a row to
**pin** that measurement for its lamp + anode — the match recalculates
with the pinned one; clicking the pinned row again unpins it (back to
latest/best). A pin acts within its own operating-point pool only, and
an explicit "Find similar (this measurement)" anchor always wins over a
pin on the same lamp. Pins survive recalculations and reset on Clear.

**Conditions (the pool):** Only measurements at the same operating point
(Ua, Ug1, Ug2, ug2_mode) are compared — a current measured at another
point is another number. The **Conditions** list of the panel offers
every set of conditions the lamps of the history were measured under in
the chosen tube mode, each with the number of lamps it holds (a lamp
measured five times is one lamp). What a set holds follows the
**protocol**, so the list is rebuilt when the protocol changes:
- *Strict* — runs with and without the bias servo are separate sets
  (a servo set reads "servo pool");
- *Shared bias* — a point measured both ways is **one** set,
  "servo + fixed bias", its number counting the lamps of both kinds;
- *Individual bias* — servo runs only; a point measured without the
  servo offers no set.

The set **most lamps share** is chosen to start with; of sets as
numerous, the one measured last. Pick another set to match the tubes
measured under it; the choice stays while the history is reloaded, and a
change of protocol keeps the operating point chosen. A match of selected
or visible rows that holds none of the chosen set runs in the set most
of *those* lamps share; where that is of another connection the panel goes over
to it, with the weights of that connection. (Similar mode: the pool is that of the anchor's
own entry.) The pool does not depend on how the history table happens to
be sorted. The conditions label shows the pool actually used, with what
it held — "servo pool" or "servo + fixed bias" — and, under the Strict
protocol, a hint that a servo pool degenerates the Ia term (every tube
sits at the reference current; consider the shared/individual
protocols). The "N of M" counter counts lamps and protocol-compatible
entries of that pool.

**Output:** Groups displayed in the table with colour-coded rows (8 alternating
group colours).  Δ values colour-coded by quality: green ≤2%, blue ≤5%,
orange ≤10%, red >10%.  Copy to clipboard or export to CSV.

**Calculate source:** Three buttons — All (all entries), Visible (filtered
rows), Selected (highlighted rows in sight).  Enables workflows like: filter
by regex `ER_`, then match only those tubes.

**A match holds no longer than its records.** With a record deleted, the
group it stood in is a group no more: what is left of it stands among the tubes
without one, with a word why; the other groups stay. With nothing left the match
is forgotten — its summary, its filter, its picks and its certificate.

**Table filters:** Regex search (Lamp ID / Name), Mode (Pent/TriC/Tri),
Verdict (Strong/Good/Weak/Replace), Group (appears after matching; a double
tube matched as a whole is both of its rows).

**Logic module:** `lm19/tube_matching.py` (its parts — `lm19/match_*.py`).  **UI widgets:** `app/match_panel.py`,
`app/match_controls.py` (the size and the rule of a group, shared with Compare);
the words of the reasons — `app/match_words.py`.
**Config:** `config/health.json` keys `matching_*`.

### Data Storage

**Health measurements:** `health_measurements/<tube_type>/<lamp_id>__<timestamp>__<name>.json`

Each file contains: metadata (timestamp, tube_type, lamp_id, name),
health scores and verdict, SRK values with uncertainty, raw measurements
(Ia at OP, Ia100, Ia80), stabilization details, conditions (voltages),
measurement plan, and full array of measurement points.

**Type references:** `<health_refs_dir>/type/<tube_type>/<ref_id>.json`

**Personal baselines:** `<health_refs_dir>/personal/<tube_type>/<lamp_id>.json`

`health_refs_dir` defaults to `config/health_refs` and is set in
`config/app.json`; relative paths resolve against the application folder, absolute
paths are used as-is (same rules as `measurements_dir`). Both subtrees
move together — see CONFIG_REFERENCE.md.

Both reference types store: identification, conditions, reference values
(Ia, S, R, K, Rh, screen_ratio, emission_ratio), timestamp, and
active/source flags.

**Configuration:** `config/health.json` — all health-specific parameters.
See `docs/CONFIG_REFERENCE.md` for the full parameter list.

---

## Calibration

Software calibration corrects systematic errors in the device's ADC (READ)
and DAC/PWM (SET) paths. Each channel has independent gain and offset
coefficients: `corrected = raw × gain + offset`.

### Calibration Tab

**Tab:** `Calibration` — dedicated tab with three areas:

1. **Live Readings** table — real-time raw and calibrated values for all channels.
2. **Coefficients** table — all channel calibration coefficients (gain, offset,
   calibrated_at) for READ and SET directions.
3. **Manual Edit** section — edit coefficients, test values, and preview.

**Actions:**
- **Wizard** — launches the step-by-step calibration wizard for the selected channel.
- **Reset** — resets the selected channel to defaults (gain=1, offset=0).
- **Reset All** — resets all channels, after a question.
- **Save** — writes current coefficients to `config/calibration.json`.
- **Discard** — reverts to last saved state.
- **Apply** (Manual Edit) — takes over what differs; coefficients that are the
  channel's already keep their date, and that is said. The preview of a READ row
  is the reading with these coefficients, of a SET row what the tester is sent.

### Calibration Wizard

Two-point calibration wizard for a single channel. The user selects a channel
in the coefficients table and clicks "Wizard".

**Voltage channels** (Ua, Ug1, Ug2, Uh, Ih) — unified READ + SET wizard:

1. **Prep page** — connect multimeter to the channel output.
2. **Low point** — device sets ~17% of range, user enters multimeter reading.
3. **High point** — device sets ~83% of range, user enters multimeter reading.
4. **Result page** — computes the READ correction from the multimeter;
   the SET correction is **auto-derived from READ** + the observed DAC
   transfer (`derive_set_two_point`), marked "auto" in the UI. Applying
   SET requires applying READ (no basis otherwise). Quality metrics shown
   for both.

The wizard commands its measurement points **raw** (no SET correction) —
it characterizes the uncalibrated transfer; applying feedforward during
calibration would compound corrections.

Calibration points are derived from `DEFAULT_LIMITS` (e.g. Ua: 50 V / 250 V).

**Current channels** (Ia low, Ia high, Ig2) — load resistor + voltmeter:

1. **Prep page** — connect a load resistor (no tube in the socket, heater
   off); a voltmeter across it is needed only while the tester's source
   channel (Ua, or Ug2 for Ig2) is still uncalibrated. The page
   **recommends** a resistor for the channel — a window of values and a
   power rating — and you **enter what you connected**: value and rating
   (the tab offers both as entered last in this session; they are a dash
   until they were entered, and Next asks for them). The two points
   are chosen **in current for your resistor** (rule in
   `lm19/calibration.py`, `calibration_points`): the low point is the
   channel's floor or more when the source's 30 V minimum gives more
   through the resistor, the high point is the channel's cap or less when
   the 290 V maximum or the rating gives less (the hot point is kept within
   half of the rating — a resistor near its rating drifts while it heats).
   Bounds per channel: Ia low 5…13 mA (13 stays under the firmware's
   switch-down, so the 20 mA range comes back by itself when a voltage step
   switched it up early), Ia high 20…150 mA (above the switch-up; the
   wider the two points, the better the gain of the 200 mA range), Ig2
   10…20 mA. Recommended: 6–22 kΩ ≥ 5 W for Ia low, 2–10 kΩ ≥ 25 W for Ia
   high, 3–14 kΩ ≥ 10 W for Ig2; one resistor for all three: 6.8–10 kΩ
   rated ≥ 25 W (the lower the value, the wider the 200 mA fit and the
   hotter its top point — 6.8 kΩ: 43 mA, 12 W). The page shows the resulting points
   ("136 V / 290 V → 20.0 / 42.6 mA, up to 12.4 W") as the values are
   edited, notes when the rating cut the high point back, and refuses to
   continue when the two points are closer than 5 mA — too close for a
   fit. Examples: 10 kΩ / 10 W — Ia low 5 / 13 mA fine, Ia high only
   20 / 22.4 mA (unusable: use ≥ 17 W or a lower value); 2 kΩ / 50 W — Ia
   high 20 / 112 mA, Ia low impossible (30 V already give 15 mA).
2. **Low point** — device sets the computed source voltage (editable, with
   "≈ I mA, P W" next to it; a typed voltage goes to the load with **Apply**
   or Enter) and **Ug1 = 0 V**. The voltage across the
   load comes from one of two references: **the tester's calibrated
   Ua** (Ug2 for Ig2) — default once that channel has been calibrated
   with a voltmeter; read next to every current sample and averaged, the
   field is filled in and locked — or **an external voltmeter**, typed
   in. An uncalibrated source channel disables the device option with a
   hint instead of silently using the raw reading. The reference current
   `U / R` is shown next to the field.
3. **High point** — the higher computed voltage, same choice of reference.
4. **Range stitch** (Ia high only) — the tester reads one current inside
   the hysteresis band (≈ 15.4 mA) on both ranges: approached from below
   in 10 V steps it stays on the 20 mA range, taken above the band and
   brought back to the same voltage it stays on the 200 mA range. The
   200 mA offset is then set so that both calibrated readings agree; the
   gain stays the slope of the two resistor points. The two readings
   describe the same current seconds apart through the same resistor, so
   the resistor's value and drift play no part — the step at the
   switch-over is removed by construction. Press Run; a reading that did
   not hold its range refuses the stitch; a checkbox skips it explicitly
   (two-point fit only). What the stitch does not remove: the 20 mA
   range's own compression between the stitch current and the switch-over
   (on the reference tester the seam went from +0.36 / −0.17 mA to
   −0.11 / +0.13 mA) and, with firmware up to 1.16.Y.11, the 0.1 mA steps
   it reported the 200 mA range in; with 1.16.Y.12, which reports real
   hundredths on both ranges, the same tester measured −0.001 / +0.039 mA
   at the switch-over — within the frame-to-frame noise.
5. **Result page** — computes the READ correction from the reference
   currents (offset from the stitch when it was taken, with the step it
   removed), shows quality (incl. the resistor value and rating, and the
   stitch readings).

Ug1 = 0 during the current measurements because at the −24 V lock the grid
charge pump runs in bursts whose pulses reach the current sensors through
the bench leads and bias the readings by a lead-dependent 0.1–0.4 mA; at
0 V the pump only ticks occasionally and the sample scatter drops 10–30×.
Ug1 returns to −24 V when the wizard closes.

Ia has two hardware ranges (20 mA / 200 mA) calibrated independently
(`ia_low_read`, `ia_high_read`). The firmware reports the range of every
Ia reading (`?Rg;`), and the application selects the slot by that flag —
never by the value, which is ambiguous inside the firmware's hysteresis
band (14.7–16.5 mA with firmware 1.16.Y.11). The wizard refuses a
measurement whose samples did not all come from the range being
calibrated, naming how many were off.

**Wizard features:**
- Live polling (~1 Hz) showing instantaneous device reading (with the
  range for Ia).
- N-point averaged measurement with configurable N (1–100), sigma/stats.
- Editable source voltage for current channels.
- Quality metadata (point spread, residuals, meter accuracy, load
  resistor, reference source of each point) saved per channel.
- The preparation page asks to take the tube out: the high points are 250 V
  on Ua / Ug2, 12 V on Uh, 2 A on Ih.
- **An output is live only on the page that measures it.** Opening the
  wizard resets the high voltage (Ug2, Ug1 to cut-off, Ua; the heater only
  for its own wizard), the preparation and the result page have the outputs
  reset, Back sets the voltage of the page it comes to, the stitch takes its
  voltages off when it is done.
- What stands on the output is what the page says, and the tester has
  confirmed it: every command is followed by the question what it holds and
  sent once more if it was lost, a reset as well; an answer that says
  otherwise is believed when it has come twice. The voltage of a point is
  asked for every second, also during a measurement. One that is not as the
  page put it — taken off by the protection, changed at the tester, never
  taken — goes to rest first, and then the page says what happened and how
  to go on. After a trip no voltage is put on, by a point or by the stitch,
  while the tester keeps its error: an overcurrent until its knob is
  turned. A source voltage typed and not set is named as such. Measure and
  Next wait for the voltage; another voltage or resistor drops the
  measurement taken before.
- Measure waits until the reading stands still (`resting` in
  `lm19/calibration.py`: in a run of ten readings or more each is held
  against the one half a run later, and the middle difference against the
  noise; what goes into the mean has to stand still as well), at most half a
  minute; a reading far off the middle
  one is left out, up to a fifth of them, but for the last: the output may
  have gone to another level, so it reads on; one that still moves is marked ⚠,
  on its page and with the fit. The tester's own reference and the range
  stitch are judged alike.
- A voltage that is too much for the resistor or for the tester is marked ⚠
  before it is set; two points nearer than 4 mA are refused as a fit; a
  correction, READ or SET, that moves either point by more than 6 % is
  marked ⚠ on the result page.
- Enter presses only the button it is on; nothing is under the keys of a new
  page, and after Measure they go to the field of the meter.
- Next asks for the meter reading when there is none; a tester that does
  not answer is shown as such instead of its last reading.
- Safe reset of all touched channels on wizard close (Finish, Cancel, Esc,
  the cross), at any moment: a measurement or a stitch still running is
  given up and commands nothing more.

### Manual Edit

Two-column layout for the selected channel:

| Coefficients (left) | Test (right) |
|---------------------|--------------|
| Gain spinbox | Test value spinbox + unit |
| Offset spinbox + unit | **Set** button (with calibration) |
| Meter ±% spinbox | **Set raw** button (without calibration) |
| | Preview: `raw avg → calibrated` |
| | N spinbox (rolling average samples) |

- **Apply** saves gain, offset, and meter accuracy. `*_set` rows are
  read-only — SET coefficients are auto-derived by the wizard.
- **Apply to both Ia ranges** checkbox — copies coefficients to both `ia_low` and `ia_high`.
- **Meter ±%** — editable for READ channels, disabled for SET (inherits from READ).
- **Preview** uses rolling average of live readings with the edited coefficients;
  for `ia_low` / `ia_high` only the samples the firmware took on that row's
  range enter the average (empty while the tester sits on the other range).
- **Set** applies SET calibration; **Set raw** bypasses it (raw encode only).

### Feedforward (plan B)

SET calibration is applied to **every working-point command** in the
application (scan, SRK, health, manual tab, preheat, heater restore):
the command is pre-corrected once (`apply_set`) before the settle loop,
and the verify compares the raw device reading against
`read_inverse(target)` — the reading expected when the physical value
equals the target. Shutdown/zeroing commands and the Ug1 safe-lock stay
**raw** by design (`apply_set(0) = offset` could command a non-zero
voltage). Domain convention: caller code is physical; the
`_set_param_with_settle` pipe is raw; `_set_param_calibrated`
(lm19/scan/io.py) converts at the boundary.

### Live Readings

Real-time table showing for each channel:
- Raw value (protocol units); the Ia row also names the range the reading
  came from (`?Rg;`), which is the range whose coefficients apply.
- Calibrated value (physical units).
- Delta (calibrated − raw decoded).

Precision: Ua, Ug2 displayed as `.1f`; Ug1, Uh `.2f`; Ih `.3f`; Ia, Ig2 `.2f`.

The Live Readings and Coefficients tables are separated by a horizontal splitter.

### Calibration Data

**File:** `config/calibration.json` (version 2).

**Channels** (13 total):
- READ: `ua_read`, `ug1_read`, `ug2_read`, `uh_read`, `ih_read`,
  `ia_low_read`, `ia_high_read`, `ig2_read`.
- SET: `ua_set`, `ug1_set`, `ug2_set`, `uh_set`, `ih_set`.

Each channel stores: `gain`, `offset`, `calibrated_at` (ISO timestamp or null),
`quality` (dict with point spread, residuals, meter accuracy, or null).

**Top-level fields:**
- `version` — schema version (currently 2).
- `meter_accuracy_pct` — external instrument accuracy (±% of reading) per channel.

**Migration:** v1 `ia_read` is automatically migrated to `ia_low_read` + `ia_high_read`.

**Load validation:** any stored fit outside sanity bounds
(`fit_within_bounds`) is reset to default with a `WARNING` — with
feedforward a bad coefficient would drive real commands.

**Fallback:** If the file is missing or corrupt, defaults are used (all gain=1,
offset=0). A `WARNING` is logged.

**Configuration** (in `config/app.json`):

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `cal_measure_samples` | int | 10 | Default N for wizard averaging |
| `cal_measure_interval_ms` | int | 200 | Interval between wizard samples, ms |

---

## Scan Settings

A tube chosen on the Measure tab fills the ranges of the scan from its card, and
the step of the grid with them: 1 V, or 0.5 V for a tube that rests at 5 mA or
less. The current of such a tube (an ECC83, an EF86, the triode of an ECL86)
bends within a volt of its grid, and S read off curves a volt apart comes out
6–16 % low. The others keep the volt: the tester reads its grid 0.03–0.08 V
beside the setting, which is much of half a volt. Twice the curves take about
twice the time — the size of the scan and its minutes stand on its progress bar
before it is started.

Scan settings can be saved/loaded from JSON files via the Settings menu.

**Saved parameters** — everything a scan is set by:
- Lamp type.
- Scan ranges: Ua, Ug1, Ug2 (min/max/step); the mode of the screen (sweep, or
  following the anode with an offset).
- Heater: Uh, Ih. Preheat: enabled, warmup seconds.
- Pa and Pg2 over-exceedance percentages.
- Ia/Ig2 samples (averaging count), Refine.
- S/R/K: the zone (Ua, Ug1, Ug2), the repeats, whether it is measured after the
  scan, Sweep.
- Plot: Ia max, Ug2 mode, and the Ug2 level of the calculations when the user
  has chosen one. How the plots are drawn (line width, markers, the limits
  shown, the choices of the View window) is no setting of a scan and is not
  stored here — see the View window.

Which lamp it is — its ID, name, date and the section measured — is not in the
file either: they are of one lamp, the settings are of its type.

**Loading.** A file with a value of the wrong kind is refused as a whole, with
the names of those values. What of a good file does not stand as it is written
is named, each with what the file asks for, what stands and why: a value beyond
its field or finer than its step, a word that is no choice, a Ug2 level the data
shown do not have. The heater and the warm-up are of the tube of the file: over
another tube, or beyond what this one takes, they are not applied at all. Keys
the program does not know are named too, and so is what an older file does not
have: that is left as it was.

---

**How large the scan is** stands on the progress bar before it is begun: the
points of its grid and about how long they take (*≤ 1331 pts, 31 min*). It is
the most: a curve that meets a limit ends sooner. With the refinement it is the
least (*1331+ pts, 31+ min*).

**A run keeps the calibration it began with.** Coefficients edited meanwhile are
those of the next one.

## Scan Stabilization

### Firmware Timing (from `TTesterLCD.c`)

The scan engine's settle parameters are derived from the actual firmware
timing. All numbers below come from the ATmega16 source code.

#### ADC Cycle

The ADC runs in free-running mode (ADATE=1) with prescaler 128:

| Parameter | Value | Source |
|-----------|-------|--------|
| Crystal | 16 MHz | `KWARC` |
| ADC prescaler | 128 | `ADPS2:1:0 = 111` |
| ADC clock | 125 kHz | 16 MHz / 128 |
| Single conversion | 104 µs | 13 ADC clocks / 125 kHz |
| Channels per round | 14 | `adc()` ISR cases 0–13: 7 measurement + 7 Ug1 comparator |
| One round | **1.46 ms** | 14 × 104 µs |
| Samples per average | 64 | `LPROB = 63` (0-based) |
| **Full averaging cycle** | **~93 ms** | 64 × 1.46 ms |

The `adc()` ISR accumulates 64 rounds of samples into `s*adc` accumulators.
On the 64th round (`probki == LPROB`), accumulators are copied to output
registers (`m*adc`) and reset to zero. The output registers are what the
UART READ command returns. This means:

- After a voltage change, the **worst-case** stale data lasts one full
  cycle (~93 ms). In practice, a stale reading is a weighted mix: if the
  voltage changed at round K, the output contains (64−K) old + K new samples.
- After waiting **≥ 93 ms** with stable voltage, the output is guaranteed
  to contain only post-change samples.

#### Ua/Ug2 PWM Ramp

Ua and Ug2 are controlled by Timer1 PWM. The firmware ramps `PWMUA` and
`PWMUG2` by **±1 per ADC round** (in `adc()` case 8 and case 12):

```c
if( PWMUA < uaset ) PWMUA++;
if( PWMUA > uaset ) PWMUA--;
```

| Parameter | Value |
|-----------|-------|
| Ramp rate | ±1 PWM step / 1.46 ms |
| Ua resolution | ~1 V/step (protocol: `Ua` raw ≈ volts) |
| **Ramp speed** | **~1.46 ms/V** |
| Configured `settle_per_volt_s` | **2.5 ms/V** (71% margin over ramp) |
| 10 V step ramp time | ~15 ms |
| 100 V step ramp time | ~146 ms |
| 300 V step ramp time | ~438 ms |

Important: the ramp is **linear**, not instant. During the ramp, the tube
passes through all intermediate voltage levels. For Ua, this means the tube
temporarily operates in potentially unsafe zones (e.g. redistribution zone
at Ua ≈ Ug2) during large jumps.

#### Ug1 Charge Pump

Ug1 uses a comparator-based charge pump with capacitor storage. The firmware
alternates between charging (`CLKUG1SET`) and discharging (`CLKUG1RST`)
every other ADC conversion (cases 1, 3, 5, 7, 9, 11, 13). The settling
speed depends on the RC time constant of the external circuit, not the
PWM ramp rate.

#### Combined Timing Budget

For a typical measurement step (10 V Ua change):

| Phase | Duration | Breakdown |
|-------|----------|-----------|
| DAC ramp | ~15 ms | 10 PWM steps × 1.46 ms |
| ADC refresh | ~93 ms | One full 64-sample cycle |
| Capacitor-current tail in Ia | ~280 ms | +0.2 / +0.1 / +0.05 mA over the three frames after the ramp |
| **Minimum clean delay** | **~390 ms** | Ramp + one ADC cycle + the tail |
| Configured settle | 425 ms | 0.0025 × 10 + 0.4 |
| **Margin** | **35 ms** | plus the verify read-back and the first snapshot after it |

For a large jump (100 V, e.g. soft landing):

| Phase | Duration | Breakdown |
|-------|----------|-----------|
| DAC ramp | ~146 ms | 100 PWM steps × 1.46 ms |
| ADC refresh | ~93 ms | One full 64-sample cycle |
| Capacitor-current tail in Ia | ~280 ms | three frames after the ramp |
| **Minimum clean delay** | **~520 ms** | Ramp + one ADC cycle + the tail (Ia settled 0.44–0.47 s measured) |
| Configured settle | 650 ms | 0.0025 × 100 + 0.4 |
| **Margin** | **130 ms** | 650 − 520 = 25% headroom |

For a very large jump (300 V, start of scan):

| Phase | Duration | Breakdown |
|-------|----------|-----------|
| DAC ramp | ~438 ms | 300 PWM steps × 1.46 ms |
| ADC refresh | ~93 ms | One full 64-sample cycle |
| Capacitor-current tail in Ia | ~280 ms | three frames after the ramp |
| **Minimum clean delay** | **~810 ms** | Ramp + one ADC cycle + the tail |
| Configured settle | 1150 ms | 0.0025 × 300 + 0.4 |
| **Margin** | **340 ms** | 1150 − 810 = 42% headroom |

The `settle_per_volt_s = 0.0025` (2.5 ms/V) exceeds the ramp rate (1.46 ms/V)
by ~71%, and `settle_base_s = 0.4` covers one full ADC cycle (93 ms) and the
output-capacitor charging tail the Ia reading keeps for three frames after
the ramp (`ua_discharge_el84_20261004.json`). Together they give readings
within 1 % / 0.05 mA of the settled value, including the tube's own
redistribution-zone transients.

### Dynamic Settle

Instead of a fixed delay, settle time is calculated per-parameter from the
actual voltage change:

```
settle = |target - previous| × settle_per_volt_s + settle_base_s
```

The constants come from measured step responses of the tester (see
`SCAN_LOGIC.md`, "Measured settling times"): the firmware reports 93 ms
frame means; Ua and Ug2 are PWM ramps of ~685 V/s in both directions whose
output-capacitor charging current shows in the Ia reading for three frames
after the ramp; the Ug1 node is driven negative by a charge pump (any step
in ≤ 0.35 s) but discharges passively toward 0 V, ever more slowly near
0 V (0.11 s/V at −20 V, 0.72 s/V below −1 V — the jump from the −24 V lock
to −0.5 V takes 5 s). A 10 V Ua step therefore waits 0.43 s and a 300 V
step 1.15 s; a 1 V Ug1 step 0.93 s, the first curve's jump from the lock
up to 6.1 s. Every constant covers the slowest measured response of its
parameter and step size with at least 20 % — and at least one frame — on
top; `tests/test_scan_settle_constants.py` holds the measurements and
fails on any constant that drops below them.

### Verification with Retry

After the settle delay, the real value is read back from the device and
compared against the target within a tolerance. If outside tolerance, the
command is re-sent and the base settle delay is applied again, up to a
configurable number of retries. A setpoint that still misses after the
retries is counted (`settle_out_of_tolerance` in the scan summary); the
point is measured anyway and stored with the values actually read.

### Per-Parameter Configuration

Each parameter has independent settings in `config/scan.json`:

| Parameter | settle_per_volt_s | settle_base_s | tolerance | retries | Notes |
|-----------|-------------------|---------------|-----------|---------|-------|
| **Ua** | 0.0025 | 0.4 s | 1.0 V | 2 | PWM ramp ~1.46 ms/V; the base covers the capacitor-current tail (three frames) |
| **Ug1** | 0.23 | 0.7 s | 0.1 V | 2 | charge pump toward negative, passive discharge toward 0 V — the slowest direction sets the wait |
| **Ug2** | 0.005 | 0.45 s | 1.0 V | 2 | PWM ramp as Ua, but Ia (with its range relay) settles later after a screen step |

**SRK measurement** uses its own settle parameters from `config/srk.json`
(the same Ug1 envelope; Ua / Ug2 get a fixed settle per attempt, long
enough for the δ-steps of the measurement):

| Parameter | srk.json key | Default | Notes |
|-----------|--------------|---------|-------|
| Settle per V (Ug1) | `settle_per_volt_s` | 0.23 | as the scan |
| Settle base (Ug1) | `settle_base_s` | 0.7 | as the scan |
| Settle (Ua, Ug2) | `settle_s` | 0.7 | fixed per attempt |
| Ua / Ug2 tolerance | `ua_tolerance`, `ug2_tolerance` | 1.0 V | |
| Verify retries | `verify_retries` | 3 | |
| Samples (Ia avg) | `samples` | 5 | scan: 3 |
| Ug1 step (sweep) | `ug1_step` | 0.04 V | 0 = classic 2-point |

The Tube Health test has the same figures in `config/health.json`
(`ug1_settle_*`, `ua_settle_base_s` 0.5, `ug2_settle_base_s` 0.4). The
authoritative list of every key with its default is `CONFIG_REFERENCE.md`;
lower settle values trade accuracy for speed, more samples trade speed for
noise.

### Ia/Ig2 Averaging (Samples)

The **Samples** spinbox in the Actions bar controls how many times the
measurement is read per point.  Every sample is one `?:Ms;` snapshot — all
values of one firmware frame, checked by a CRC (≈ 75 ms each); the Ia and
Ig2 samples are then processed with **robust averaging**.

| Samples | Averaging method | Extra time per point |
|---------|-----------------|---------------------|
| 1 | Single read (fastest) | 0 ms |
| 2 | Simple mean | ~75 ms |
| 3–4 | Median | ~150–225 ms |
| 5+ | Trimmed mean (drop min & max) | ~300+ ms |

The default value is **3** (loaded from `scan_ia_samples` in
`config/scan.json`).

Every Ia sample comes with the firmware's range flag of the same frame
and is calibrated with the fit of that range before averaging, so a range
switch inside the burst does not mix two calibrations. The point carries
`ia_range` (0 = 20 mA, 1 = 200 mA) when all samples that made the value
came from one range; a mixed burst leaves the key out.

#### Outlier Detection & Re-reading

When `ia_outlier_ratio > 0` (default **1.1**) and the number of samples
is ≥ 3, the scan checks whether `max(Ia) / min(Ia)` exceeds the ratio
threshold.  The check is armed by the *largest* sample of the point:
points whose whole sample set stays below `_IA_OUTLIER_FLOOR` (0.5 mA)
are near-zero noise where the ratio carries no information, but a point
that collapses from tens of mA to ~0 on one sample (intermittent
contact) is reported — including a sample of exactly 0, where the ratio
is undefined and treated as an outlier outright.  If an outlier is
detected (e.g. a transient on an anode step), an additional
batch of N samples is read automatically.  The combined set of 2N samples
is then processed with robust averaging (trimmed mean for ≥ 5 total
samples), effectively filtering out the spike.

Each detection logs two WARNING lines: the operating point it happened
at (`Ia outlier at Ua=… Ug1=… Ug2=…: spread …`) and what robust
averaging made of it (`Ia outlier resolved: samples […] mA, trimmed
mean of 6 → Ia=… mA`).  The sample list keeps the read order, so a
spike in the first sample (setpoint still settling) is distinguishable
from a sporadic one.

Configuration in `config/scan.json`: `ia_outlier_ratio` (0 = disabled)
and `ia_outlier_reread_samples` (extra samples per detection; 0 = warn
and count only, no re-read).  Mind that the resulting pool size selects
the averaging rule — 3–4 samples give a median, 5+ a trimmed mean, and
a trimmed mean drops only one extreme per side, so two correlated
spikes leave one of them in the result.

**Precision impact:** Each hardware ADC reading is already averaged over
64 samples (~93 ms cycle).  Software N-sample averaging adds a second
layer.  Effective Ia noise after both stages:

| Samples (N) | Effective Ia noise (20 mA range) | Notes |
|-------------|----------------------------------|-------|
| 1 | 0.02–0.04 mA | one frame mean; measured with a tube at 10–17 mA |
| 3 | ~0.02 mA | default scan (median of 3) |
| 5 | ~0.015 mA | default SRK (`samples`) |

The hardware 64-sample averaging dominates noise reduction; software
samples mainly remove occasional spikes (charge-pump pickup, the frame
that straddles a range switch). On the 200 mA range one ADC sample is
0.2 mA; firmware up to 1.16.Y.11 reported the range in 0.1 mA steps,
1.16.Y.12 keeps the hundredths of the 64-sample mean. For SRK measurements
5 samples are recommended to keep S/R/K stable.

### Measurement Timing

Figures below are measured on the reference tester (firmware 1.16.Y.10 /
Y.11, see `SCAN_LOGIC.md`, "Measured settling times", and the bench
records); the firmware refreshes every value once per 93 ms ADC frame and
answers a UART query in ~14 ms (up to ~28 ms during an LCD refresh).

#### Time per point breakdown

| Phase | Duration | Depends on |
|-------|----------|------------|
| **Settle** | 0.4–1.2 s (Ua), 0.7–6.1 s (Ug1) | voltage change × `settle_per_volt_s` + `settle_base_s` |
| **Verify** | ~14 ms per attempt | one UART query; a retry adds a re-send and the base settle |
| **Read** | ~0.23 s | 3 `?:Ms;` snapshots (every measured value of one frame, CRC-checked), back to back — 228–242 ms measured |

**Settle detail** with the shipped constants (`config/scan.json`):

| Scenario | Settle | Measured need |
|----------|--------|---------------|
| Ua step 10 V | 0.0025×10 + 0.4 = 0.43 s | read-back in tolerance 0.27 s, Ia clean 0.3 s later |
| Ua step 25 V | 0.46 s | 0.27 s + 0.3 s |
| Ua jump 300 V | 1.15 s | ramp 0.5 s + 0.3 s |
| Ug2 step 100 V | 0.005×100 + 0.45 = 0.95 s | Ia settled 0.75 s (the range relay switches inside the step) |
| Ug1 step 1 V toward 0 V, near −9 V | 0.23×1 + 0.7 = 0.93 s | 0.34 s |
| Ug1 step 1 V toward 0 V, near −1 V | 0.93 s | 0.6–0.7 s |
| Ug1 step toward negative, any size ≤ 8 V | 0.7–2.5 s | ≤ 0.35 s |
| First curve, −24 V lock → −9 V | 4.15 s | 2.2 s |
| First curve, −24 V lock → −0.5 V | 6.1 s | 5.0 s |

The constants are a linear envelope of a non-linear node: toward 0 V the
grid discharges ever more slowly near 0 V, so a single `settle_per_volt_s`
is tight near 0 V and generous at −20 V. The rule behind every number is
"at least 20 %, and at least one frame, over the slowest response measured
for that step size"; `tests/test_scan_settle_constants.py` pins it, with
an upper bound (twice the requirement) on Ua and Ug2 so the waits cannot
grow back without new measurements. Replayed on every logged step the
verify passes at the first attempt and the Ia residual stays within
0.12 mA / 0.5 %.

#### Typical scan durations

Measured with a 42-point pentode grid (Ua 100…250 V / 25 V, 6 Ug1 curves,
one Ug2 level, EL84): 0.75 s per point with the constants shipped before
the measurements and the 25-query read (43 s), ≈ 1.0 s with the enveloped
settle (58 s measured). With the `?:Ms;` read (0.23 s instead of 0.4) and
the present constants a Ua point costs ≈ 0.75 s and a curve start ≈ 4 s
— ≈ 48 s for that grid. Estimates for other grids, Ua steps of 10–25 V:

| Tube type | Grid | Points | Approx. time |
|-----------|------|--------|-------------|
| Pentode (EL84), one Ug2 | 7 Ua × 6 Ug1 | 42 | ~50 s (58 s measured before the snapshot read) |
| Triode (ECC83) | 31 Ua × 7 Ug1 | 217 | ~3 min |
| Triode (fine) | 61 Ua × 13 Ug1 | 793 | ~11 min |
| Pentode (6P18P) | 31 Ua × 7 Ug1 × 2 Ug2 | 434 | ~6.5 min (+ Ug2 settle per level) |
| + Adaptive refine | +10–30 % points | | same per-point time |

#### SRK measurement durations

With `config/srk.json` as shipped (`settle_per_volt_s` 0.23, `settle_base_s`
0.7, `settle_s` 0.7, `samples` 5, `ug1_step` 0.04): a point costs ≈ 0.7 s
Ua settle + 0.4 s read (5 `?:Ms;` snapshots), each new Ug1 value ≈ 0.7 s
more. The table is of the points themselves, over a zone of 20 V of anode
voltage. From the press of the button it takes about 27 s more: the tube is
led to the zone in steps, its currents watched, and the outputs are taken back
to rest at the end (≈ 37 s for four points, ≈ 65 s for the 22 of a sweep over
the zone as it is offered, 0.4 V of the grid).

| Mode | Points | Total |
|------|--------|-------|
| Classic (4-point) | 4 | ~11 s |
| Sweep 0.08 V (ΔUg1 = 0.48 V) | 14 | ~25 s |
| Sweep 0.04 V (ΔUg1 = 0.48 V) | 26 | ~45 s |
| Sweep 0.04 V (ΔUg1 = 2.0 V) | 102 | ~3 min |

SRK is slower per point than the scan only through its 5 samples (instead
of 3) and the fixed 0.7 s per Ua / Ug2 step; its Ug1 settle is the same
envelope as the scan's.

#### Speed optimization tips

The settle constants are measured floors: below them a point is read
while the output is still moving (the scan counts such points as
`settle_out_of_tolerance`, but the value is already in the file). The
knobs that do not cost accuracy:

| What to change | Key | Default → fast | Effect | Trade-off |
|----------------|-----|----------------|--------|-----------|
| Ua zone range (SRK) | UI spinboxes | ±10 V | fewer points | less coverage |
| Use scan for S | "Measure" checkbox off | — | +0 s | lower precision (~5–10 %) |
| Ug1 step (SRK sweep) | `srk.json: ug1_step` | 0.04 → 0.08 | ÷2 points | σ(S) 1.5 % vs < 1 % |
| Ia samples (SRK) | `srk.json: samples` | 5 → 3 | −0.15 s/pt | slightly higher noise |
| Ia samples (scan) | `scan.json: ia_samples` | 3 → 1 | −0.15 s/pt | no median: spikes and the range-switch frame reach the file |
| Grid density | UI spinboxes | | linear | coverage |

Larger savings came from the structure of the read, not from the settle:
with firmware 1.16.Y.12 a point is three `?:Ms;` snapshots instead of
25 single queries — 0.23 s instead of 0.47 s on the reference tester,
without touching accuracy. What remains is polling the read-back instead
of sleeping a computed settle.

### Pg2 (Screen Grid Power) Protection

Pentodes and tetrodes can suffer screen grid overheating when anode voltage
is low relative to screen voltage — most of the cathode current is captured
by the screen grid instead of the anode.

**Where Pg2 is highest:**
- Independent Ug2 sweep with high Ug2 (200–300 V) and low Ua (0–50 V).
- Pg2 = Ug2 × Ig2 can easily exceed the rated limit (e.g. 2.5 W for 6P18P).

**The limits.** Two limits watch the screen during a scan:

- **Pg2 limit** = `Pig2_max × (1 + Pg2 over % / 100)`. `Pg2 over %` of 0
  is the catalogue figure itself — it does **not** switch the limit off;
  the limit is absent only for a tube whose `Pig2_max` is 0.
- **Ig2 limit** — a share (`ig2_hw_margin_pct` in `config/app.json`) of
  the screen current the instrument measures up to (`ig2_max` in
  `config/device.json`); nothing over it is allowed.

**How the scan keeps the screen under them.** The screen is the electrode
with the least power to spare and the steepest current, so the scan does
not find its limit by crossing it. Two moves lead towards it, and both
are *walked* — taken in sub-steps with a reading after each, each
sub-step no longer than the readings on the way allow (the algorithm is
in [SCAN_LOGIC.md](SCAN_LOGIC.md), *Walking a supply to its target*):

- **Opening the grid of a new curve.** The anode and the screen of the
  curve are placed first, the grid is then walked to its bias, watching
  Pa, Pg2 and Ig2. If the screen stands in the way, the curve is **not
  started** (`pg2_first` / `ig2_first`, no points) and the remaining,
  more open grid curves of that screen level are not tried.
- **Taking the anode down a curve** (a screen with a supply of its own).
  Below the screen voltage the screen takes over the cathode current.
  Each step down is walked; when the readings say the next sub-step
  would cross the limit, the way down ends there (`pg2_break`, or
  `ig2_predict` for the current limit) — the lowest points of that curve
  are not measured.

A walk rests 10 % under a screen limit when its target is out of reach;
a target that itself lies under the limit is still taken.

Behind the walks the measured checks stay in place, since an allowance
can miss:

| Mode | A reading over the Pg2 / Ig2 limit |
|---|---|
| Screen on its own supply, anode going **up** | the point is not saved and the sweep goes on — above the knee Ig2 falls again |
| Screen on its own supply, anode going **down** | the anode is taken back to the point before; the way down ends (`pg2_break` / `ig2_break`) |
| Screen tied to the anode (triode connection) | the curve ends (`pg2_break` / `ig2_break`); the point is not saved. Screen power only grows along such a curve, so the forecast of every step up also asks about Pg2 and Ig2 |
| True triode | no screen: nothing to watch |

The points of the adaptive refine pass are checked against both screen
limits as well, in either mode.

The instrument's own over-current trip of the screen channel fires at the
end of its measuring range. It protects the tester, not the tube's screen
rating — the limits above are the only screen-dissipation protection.

**Configuration / UI:**
- `Pig2_max` — per-lamp in `config/lamps.json`, the limit of the tube's data
  sheet (which sheet and page — `config/lamp_limits.json`).
- `Pg2 over %` — UI spinbox in the Ug2 mode row (visible for pentodes only).
  Default value from `pig2_over_pct` in `config/scan.json`.
  0 means the exact catalogue limit, not "off".
- Pg2 limit = Pig2_max × (1 + pig2_over_pct / 100).

### The Anode Current Range of the Instrument

The instrument measures anode current up to 200 mA (`ia_max` in
`config/device.json`). At the top of that range its over-current
protection trips: the anode and the screen supply are dropped, the heater
after them, and a scan that runs into it stops and asks
([When a Scan Stops and Asks](#when-a-scan-stops-and-asks)). A power tube reaches it easily: with its
grid opened far enough it draws more than the instrument measures at any
anode voltage above its knee — long before its anode power is reached at
a low anode voltage.

So a scan and an S/R/K measurement keep the tube under a **share of the
range** — `ia_hw_margin_pct` in `config/app.json`, 90 % (180 mA) as
shipped — exactly as they keep it under the power limits: the grid of a
new curve is walked open watching the anode current, a step up a curve is
forecast before it is taken, and every reading is checked.

What you see when the range cuts a scan:

| Status of the curve | Meaning |
|---|---|
| *Ia at the top of the instrument's range (curve ends there)* — `ia_break` | The curve was measured up to the current the instrument is kept under and ends there; the points below are valid |
| *Ia limit of the instrument before the first point — curve not started (no data)* — `ia_first` | With the grid at this bias the tube draws more than the instrument is kept under at the entry of the curve; the curve and the more open ones after it are not measured |

A curve cut by the range is **not** a curve the tube's anode power
stopped, and is not counted with those: it says the tube needs a lower
screen voltage or a more negative grid range to be measured on this
instrument, not that it reached its rating. With a screen supply of its
own the curve is not entered at a lower anode voltage either — above its
knee a pentode draws nearly the same current at any anode voltage.

The limit applies to every tube and every mode (a triode has no screen
limits, but the range of the instrument is the same). With the share at
90 % a tube can be measured up to 180 mA; raising it towards 95 % gains
the last few milliamps at the price of less room between a reading and
the trip.

### Safe Down-Sweep (Pentode Mode)

In independent-Ug2 pentode mode, the scan engine uses a bidirectional sweep
for each (Ug2, Ug1) pair: UP from `Ua ≈ Ug2` to `Ua_max`, then DOWN from
`Ua ≈ Ug2` toward `Ua = 0`. The DOWN sweep enters the **redistribution zone**
(`Ua < Ug2`) where screen grid current Ig2 rises steeply and is very sensitive
to voltage changes. Three mechanisms prevent Ig2 spikes and premature sweep
termination:

**1. Soft Landing.** Before the DOWN sweep begins, the scan engine explicitly
settles Ua at `ua_values[start_idx]` (the grid point closest to Ug2). This
breaks a potentially large voltage jump from the UP sweep end (high Ua) into
two smaller steps and ensures the tube stabilizes at the Ua ≈ Ug2 boundary
before descending.

**2. Step Bisection.** If the native Ua grid step exceeds `down_max_step_v`
(default 25 V), intermediate measurement points are automatically inserted
so that no single Ua change in the DOWN sweep exceeds the configured limit.
For example, with `ua_step = 50 V` and `down_max_step_v = 25`, each 50 V
interval is split into two 25 V sub-steps, each measured. This makes the
descent through the steep Ig2 gradient smoother and gives the firmware
averaging cycle time to produce representative readings.

Intermediate points are **settle-only**: the engine moves to them, reads
Ig2/Pg2 for safety checks, but does **not** save them as measurement data.
Only original grid points appear in the scan results. This avoids artifacts
from firmware averaging lag: although the ADC cycle is only ~93 ms, the
settle time between small intermediate steps (e.g. 12.5 V → 0.002×12.5 +
0.15 = 175 ms) may not fully account for the tube's transient behavior
in the redistribution zone, producing slightly stale current readings.

**3. Walking down.** With a Pg2 or an Ig2 limit set, every step of the DOWN
sweep — to a grid point or to an intermediate one — is taken in sub-steps
with a reading after each. The first sub-step is 5 V; each next one is at
most twice the one before and no longer than the readings allow, taking the
rise of Ig2 ahead as twice the rise just measured. Far from the limit the
sub-steps grow to the length of a step and a step costs one reading, as
before; towards the knee they shrink, and when none worth taking is left
the sweep ends there — **before** the tube is moved over the limit. A
continuation of the points measured above the knee, which the sweep used
to rely on, reads the rise at the knee low. The readings between grid
points are not saved.

| Config key | Default | Description |
|---|---:|---|
| `scan_down_max_step_v` (`config/scan.json`: `down_max_step_v`) | `25` | Maximum Ua step (V) in the pentode DOWN sweep. Set `0` to disable bisection. |

### Adaptive Refine (Two-Pass Scan)

When enabled (via the **Refine** checkbox in the Actions bar, or
`refine_enabled` in `config/scan.json`), the scan engine performs a
second pass to add measurement points in regions where the coarse grid
missed important curve features.

**How it works:**
1. **Coarse pass** — normal scan with the configured Ua step.
2. **Analysis** — five physics-based criteria are evaluated on every
   consecutive pair/triple of measured points.  Triggered intervals are
   collected across **all Ug1 curves** into a unified set.
3. **Bisection** — each flagged interval is recursively bisected up to
   `refine_max_depth` times, respecting `refine_min_step_ua`.
4. **Refine pass** — new midpoint Ua values are measured for **every**
   Ug1 curve, producing a consistent (non-uniform) grid.

**Criteria:**

| # | Name | Triggers when | Tube types |
|---|------|---------------|------------|
| C1 | Onset | Ia crosses `refine_onset_ma` threshold (tube starts conducting) | All |
| C2 | Curvature | Normalised second derivative exceeds `refine_curvature_thr` | All (pentode knee, triode onset) |
| C3 | Gradient ratio | Slope changes by more than `refine_gradient_ratio`× between neighbours | All |
| C4 | Ig2 kink | Ig2 gradient reverses sign (secondary emission) | Pentode only |
| C5 | Ia jump | Single-step Ia change exceeds `refine_delta_ia_thr` fraction of range | All |

For **independent Ug2 sweep**, analysis and refine are performed
per Ug2 level.  For **triode** and **triode-connected** modes,
all points are analysed as a single group.

**Configuration (in `config/scan.json`; the `AppConfig` fields carry a `scan_` prefix):**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `refine_enabled` | Enable two-pass adaptive refine | `false` |
| `refine_max_depth` | Max bisection depth (1 = halve, 2 = quarter) | `2` |
| `refine_min_step_ua` | Minimum Ua step after bisection (V) | `3` |
| `refine_onset_ma` | C1: "zero current" threshold (mA) | `0.5` |
| `refine_curvature_thr` | C2: curvature threshold (0–1, normalised) | `0.15` |
| `refine_gradient_ratio` | C3: slope change ratio | `3.0` |
| `refine_ig2_delta_min` | C4: min Ig2 delta for kink (mA) | `0.5` |
| `refine_delta_ia_thr` | C5: Ia jump threshold (fraction of range) | `0.25` |

### Buttons That Stop

**They are never grey.** *Stop* on the Measure tab ends whatever drives the
tester — a scan, an S/R/K measurement, a Health test, a preheat a test waits
for — and with nothing to stop, or over a preheat alone, says which button does
what is wanted. `Reset HV` and `Reset All` of the Manual tab are at hand like
any Stop: over a run, or over a Health test that waits for its preheat, they are
the Stop of that run, with the heater left on or switched off. So are the two Stop buttons of the Tube Health tab over a scan or
an S/R/K of the Measure tab.

**The emergency stop stays in reach.** `F12` does what the button *Reset all*
does, from any window of the program. A window opened over the main one — the
options of a report, a question, the window of a file — would shut it off:
while a run goes on or a voltage stands on the tube, the button *Reset all*
stands above that window, too — and stays there if the stop has taken nothing
off.

**It holds, whatever was open.** From then on the anode, the screen and the
heater take nothing but zero until the port is opened again. A run that was
asking its questions does not begin with the answer; a calibration page goes no
further, and says why.

**The window does not wait for the tester.** It hears no button while it
waits for an answer, so what it asks itself is asked once, and for no longer
than half a second; the threads that measure have the time to ask again. Its
question goes before the readings of the poll and pushes no run aside: a point
taken by hand over a scan waits for the exchange of the scan to end. And
nothing of the window is drawn over and over: a change in the table of
*Compare* redraws its plot once. Of the plots the one in sight is drawn at
once and the others after it, one at a time: with several large scans put on
them the window hears its buttons in between.

### Before a Run Goes Past the Card

A card may be wrong, and a tube may be somebody's to spend; so these are
questions, asked before anything is put on the tube, and *No* is what Enter
does:

- **A voltage above the `Ua max` of the card** — of a scan, of the zone of
  S/R/K, of the plan of a Health test. What the program proposes by itself, the
  zone it sets for a tube and the steps of a Health test, stays within it.
- **A pentode on the anode of its other system.** Its screen would take the
  whole cathode current, and every curve come out complete, of 0 mA.
- **A card that gives no limit** — no `Pa_max`, or no `Pig2_max` of a pentode:
  the program does not know at what power to stop.
- **A scan without an ID of the lamp** (the field is empty when the program
  starts): it would be filed as `L1`, among the
  measurements of that one, and paired in its place. A Health test asks the
  same.
- **A Health test of one tube while another is chosen on the Measure tab**: one
  socket holds one of them, and the test goes by the plan and the limits of
  its own.

What has been answered for a Health test is not asked again until the tube,
the anode or the voltage changes: a box of one type is tested tube by tube.

### Disconnecting While the Tester Is Busy

**Disconnect** while a subsystem drives the tester (scan, preheat, S/R/K,
Health test, output reset) opens a three-way dialog instead of refusing:

| Button | What happens |
|--------|--------------|
| **Continue …** (default) | Nothing — the operation goes on, the port stays open. |
| **Stop and disconnect** | The subsystem's own Stop runs (scan: deferred reset after the worker finished its point; preheat: outputs incl. heater off; Health: stop keeping the heater), the window waits until the tester is free (status line says so), zeroes the HV outputs once more (heater kept, except after preheat) and disconnects. If the tester is still busy after 90 s or an output cannot be zeroed, the port stays open and a dialog says so. |
| **Disconnect only** | The GUI drops its worker threads without commanding the tester and closes the port at once. The tester keeps its state: after preheat the heater stays at its setting; after anything else **high voltage stays on the tube** until it is taken off at the tester or by **Reset all** after connecting again — connecting alone does not take it off; the dialog spells this out. The outputs left live are named in the top row like any a reset did not reach, and stay named after the port is opened again until a reset reaches them. A Health test under way ends for the tab, which says the tester stays at its last point. Partial scan data is kept; the after-scan S/R/K measurement is skipped. |

**Disconnecting with nobody driving the tester.** The tester holds its
setpoints whether anybody is connected or not. So before the port is closed
the tester is asked what stands on the tube, and a voltage left on the anode
or the screen is named in a dialog: **Take the voltage off and disconnect**
(what Enter does — the port stays open if the tester does not confirm it),
**Disconnect, leave it on** (the outputs stay named in the top row) or
**Stay connected**. A tester that does not answer is said to be unknown, not
off. A **heater** that is on is named as well — nobody would be there to
switch it off: it goes off, or stays on, by the button chosen.

A run may end while such a question stands, and the next one begin — a test
after its preheat. *Stop and disconnect* goes for whatever runs by then; before
*Disconnect only* the question is asked again, for it names what stays on the
tube.

**Closing the window over a run** asks once, about the run and its heater
together: stop and close, with the heater off or left on, or go on. The points
of a scan taken so far are kept, and the anode and the screen go off. Without a
run it asks about a heater that is on; with the heater off there is no question.
Outputs that no reset has reached are named in a last dialog: the top row that
names them goes with the window. The heater is among them where the tester could
not be asked about it: with the adapter pulled out it may go on heating the tube.

**The program ended from outside** takes everything off by itself, the heater
too, and asks nothing: when Windows is shut down, restarted or signed off, when
the console the program was started from is closed, when the computer is put to
sleep over a voltage. The points of a scan taken so far are kept. The tester
holds what it was told last for as long as it has its mains, and nobody would be
there to see it. While a voltage stands on
the tube or a run goes on, the computer does not fall asleep by itself. (A
program that is killed, or falls, can take nothing off: look at the tester.)

**Check COM** reads the anode once: what it says stands in the top row for a few
seconds, a failure until the tester answers again.

**Closing the window over a calibration that is not saved** asks whether to save
it, before anything else.

**A tester that does not answer.** The live panels of the Measure, Manual
and Tube Health tabs show what was read last, and the tester holds its last
setpoints whether the wire works or not. So when a poll fails, when a scan
stops at a communication error, and after a disconnect the figures go grey,
the title of the panel says why (`⚠ NO ANSWER`, `(not connected)`), and the
green "OK" of the hardware errors becomes a dash; the next reading takes it
back. An error that was read stays: nobody has said it is over. The row of
the preheat ("warm-up complete") and the live table of the Calibration page
do the same. With `live_poll_during_test` off a run reads the tester alone:
the panels it does not feed say `(paused)` to its end.

**What a stop says is what the reset did.** The Stop buttons of the
Health tab say "Resetting the outputs…" and then what the reset came to:
"outputs reset" only when it reached them, "outputs NOT reset: …" when it
did not (a port that failed) — the same outputs the top row names. The
reset a calibration wizard does on closing feeds the top row too.

**The preheat is warmed up only when it ran to its end.** Stopped, or
failed on its port, or over a heater that draws no current — a broken thread, a
pin without contact — it does not say "warm-up complete" and a Health test
waiting for it is not started: the tab says the preheat was stopped or
failed. A Health test that needs a preheat does not wait for one that
will not run — the preheat turned off on the Measure tab, or refused by
the window (no port, the tester busy) — and says why.

**The heater is that of the tube chosen.** The tester has one heater
supply and two setpoints for it, a voltage and a current; with both set
its two loops undo each other and the heater stays where it stood. So
whatever heats a tube — a scan, the preheat, the heater fields, the
Manual tab, the calibration — sets the one and zeroes the other. A run
leaves the heater on, and only the selector tells the program of another
tube in the socket: a Health test then heats the tube anew, while an
S/R/K measurement started by its button and a scan without preheat name
what stands and what the tube needs, and ask — of a heater too high for the
tube, of one that is on but below `preheat_required_ratio` of what the
heater fields hold (the 6.3 V of an EL84 under an ECC83), and of a tube
that has not had its warm-up on this heater: one broken off — by a stop
that keeps the heater, a port that failed, a disconnect — or a heater
brought up without one, by its field. The time counts from
when the heater is read at its level, and it is that of the tube chosen now:
one warmed up for the minute of an EL90 and then named an EL34 has four more
before it. A heater read off, whoever
switched it off, takes it back. So does a heater that is on and draws nothing
for a second or two: another tube is being put in, and it is a cold one.
(Changed quicker than the readings come, it is not seen: start the preheat for
it.) A scan without
preheat is called a scan without heater only when the heater is off. A
preheat started on the Measure tab ends, heater off, when another tube is
chosen there; the preheat the Health tab runs for another tube goes on and
carries its name in the preheat line (`Preheating... — EL84`). The bar
beside it counts the warm-up, not the time the heater is brought up in;
once the heater is switched off — by any reset, or its field set to zero —
the line says "Stopped" and the bar is empty.

**The status line says what matters most.** Several things are true at once:
the port is open, a setpoint was not confirmed, the screen stands without an
anode, the emergency stop holds the buttons. The line shows the first of them
by weight, not the last by time — a check of the port does not cover the
emergency stop — and each goes when it is no longer so; behind them all stands
which port is open.

**The controls of the window that write to the tester** (the heater
voltage and current fields, the anode selector) tell a port in trouble
in the status line and by the connection lamp instead of losing the
error. While a scan, a preheat, an output reset, an S/R/K measurement or
a Health test drives the tester, they send nothing: a value written into
another run changes the tube under its readings (another anode, another
heater voltage). The status line says the value was not sent and who
drives the tester, until the tester is free; the control keeps the value
for the next start of the tab. The anode selector takes the anode and the
screen off before it switches, as the Manual tab does.

**The wheel turns a value only in a field that has been clicked.** A page
scrolled with the cursor over a field used to change the setpoint under it.

### When a Scan Stops and Asks

UART communication can occasionally produce garbled responses (e.g. partial
parameter reads due to electrical noise or timing issues). A reading that
fails is taken again by itself up to `comm_retries` times (default 2,
configurable in `config/scan.json`) after the input buffer is flushed.

What a scan cannot get over by itself is one of two things: the protection
of the tester has tripped, or the tester does not answer any more. For both
there is one way on:

1. **The tube is off before anybody is asked.** The anode and the screen
   are told to rest, and the tester is asked whether they do. The question
   waits for as long as somebody needs to find a cable or a short, and the
   tube does not stand at its point meanwhile.
2. **The question** names what happened, says whether the tester has
   confirmed that the anode and the screen are off, and offers two answers:

   | Button | Action |
   |--------|--------|
   | **Go on** | The scan goes on with the next curve; the one it broke off in stays incomplete |
   | **End the scan** | The scan ends with the points it has: they are saved like those of a scan that was stopped, and the summary names what it ended over |

   While the tester has not confirmed it, the run tells the tube to rest
   again every two seconds, through a port opened anew: a line that is back
   before anybody has come to look finds the voltage taken off at once.
3. **Before it goes on** the tester has to answer, and its error has to be
   cleared (turn the knob of the tester); otherwise the question comes
   again. Then the run brings back what the tester took off by itself: the
   anode it measures on (the tester goes back to its first one) and the
   heater, with the time the tube needs to warm up again. A heater that does
   not come back ends the run.

While anything stands on the tube the emergency stop is in reach over the
question, as over any other window (see *Buttons that stop*); it ends the run,
and so does *End the scan*. In the summary such a curve stands as *broken off: the
protection of the tester tripped*, or *… the tester did not answer*.

**Configuration (in `config/scan.json`):**

| Parameter | Description | Default |
|-----------|-------------|---------|
| `comm_retries` | Number of silent auto-retries before asking user | `2` |

---

### The Heater of a Run

A tube whose heater sags or goes on the way cools down, and reads as one
whose cathode is worn: its curves are complete, and too low. The tester calls
nothing of that an error — it holds the voltage it was told, and a burnt
contact in the socket lets 4.4 V of 6.3 through. So a scan, S/R/K and a
Health test look at the heater at every reading, by one rule:

- **Before the first voltage** the heater has to stand where it was told. One
  on its way there is waited for (the supply moves by 0.65 V a second, a run
  allows it 30 s); one that comes no nearer ends the run before it begins.
- **Before the first curve of a scan with the preheat ticked the tube has its
  warm-up**: the time of the *Warmup* field, or what is left of it on a heater
  that is on already; a warm tube is not waited for. A cathode that is not hot
  yet gives less current, and the curves taken first came out too low. The
  progress bar counts the seconds, the anode and the screen are off meanwhile,
  and *Stop* ends the wait: started again, the scan waits for the rest alone.
  A heater that was on already when the tester was connected has nobody seen
  come up, nor the tube it stands on: the scan asks whether that one is warm,
  and begins at once or waits for the rest of the time, counted from the
  connection. The answer holds until the tester is connected anew.
  A tester that is silent for ten seconds meanwhile - half a minute while the
  heater still comes up - is asked about like one that
  falls silent in a curve; *Go on* opens the port anew and waits for the rest.
  The time and the estimate of the scan count from its first curve.
- **At every reading** it has to be within 5 % of that, and never closer than
  0.2 V or 0.02 A, the steps it is read by.
- **It has to draw current.** A voltage with nothing flowing is a broken
  thread, or a pin without contact.

A scan that loses its heater keeps the points it had, and the curves it did
not finish say *the heater was lost*; S/R/K and a Health test save nothing.
The message names what the heater was told and what it reads. After a trip the
run brings the heater back by itself
([When a Scan Stops and Asks](#when-a-scan-stops-and-asks)).

A run without a heater of its own — S/R/K by its button, a scan with the
preheat off — takes the one it finds on the tube, waits for no warm-up and
watches it alike; the
record of a scan names that one, and none of a tube measured cold. A heater
that was lowered and given back has to warm the tube for as long as it was low
(no longer than the whole warm-up); one found low, or raised for a tube that
needs more, for the whole of it. Before
it starts the user is asked about a heater that is off, that is of another
tube, that has not warmed the tube up yet, or that draws nothing: a tube
heated **from another source**, with the setpoint of the tube before left on
the terminals, looks like one whose thread is broken. Who says yes to that
measures without a watch on the heater.

---

## Snap-to-Curve Marker

Available on: **2D**, **Transfer**, **Curves**, and **Compare** plots.

A visual marker that snaps to the nearest curve and slides along it as
you move the mouse. Shows precise interpolated values between measurement
points.

**Visual elements:**
- **Crosshair** — dashed horizontal + vertical lines through the marker position.
- **Marker dot** — bright red dot on the curve.
- **Tooltip** — shows interpolated values (Ia, Ua, Ug1, Ug2, Pa) near the marker.

**Interaction:**
- **Mouse move** — marker automatically snaps to the nearest curve (free mode), interpolating Y between data points.
- **Left click near curve** — lock to that curve (marker slides along it, won't jump to others). Tooltip shows *locked*. Proximity threshold is configurable via `marker_lock_px` in `config/app.json` (default 15 pixels).
- **Left click near curve while locked** — cycle to the next curve at this X position (sorted by Y distance). Allows switching between overlapping curves from different lamps.
- **Left click away from curve while locked** — unlock (back to free auto-snap mode).
- **Left click away from any curve while unlocked** — nothing happens (no accidental lock).

**Mixed overlay support:**
- When overlaying measurements with different modes (e.g. triode-connected + pentode sweep), the marker detects Ug2-tracking per series independently, so curves from both modes are visible.
- Measurements from different entries are distinguished by `_entry_idx`, so even lamps with the same type/id produce separate marker curves.

**Supported plots and tooltip fields:**

| Plot | X axis | Y axis | Extra fields |
|------|--------|--------|--------------|
| 2D | Ua (V) | Ia (mA) | Ug1, Ug2, Pa |
| Transfer | Ug1 (V) | Ia (mA) | Ua |
| Curves | configurable | configurable | Ua, Ug1, Ug2, Ia, Ig2, Pa |
| Compare | Ua (V) | Ia (mA) | Ug1, Ug2, Source |

---

## Operating-Point Swing Block (Amplifier tab)

For every computed operating point the results panel shows, besides the
Q-point and THD spectrum:

- **Ua swing** — peak-to-peak anode voltage with min…max (for SE
  transformer stages the anode swings above the supply);
- **Ia range** — min…max anode current: the cutoff margin beside the amp
  class, which goes by the share of the cycle the tube is cut off for (none —
  A, a part — AB, half of it — B; of a pair — the tube cut off longer). For a push-pull
  pair the line reads **Composite current** — the difference of the
  two tubes, symmetric about zero — and the **Tube current** line next
  to it gives the rest current of a tube and the lowest it reaches over
  the cycle;
- **Grid drive** — required driver amplitude, ± volts and Vpp;
- **P1 (fundamental)** — DFT only: the output power an external meter
  would read (the peak-based Pout understates it under compression,
  when the peaks are flattened);
- **Pa per tube** — Push-Pull only: the anode dissipation of one tube
  against Pa max, at rest and — where the method went over the cycle —
  under signal; coloured by the worse of the two;
- **Pg2 per tube** — the screen of a pentode against its limit, at rest and
  under signal: the screens of a pair in class AB rest cool and work hot. With a
  limit on the card and nobody to tell the screen current (no Ig2 in the scan,
  no model) a ⚠ line says that the limit is held by nobody;
- **Drive limit** — Push-Pull only: how far the pair can be driven
  (grid current, the end of the measured levels) and, where a
  tube cuts off, the drive up to which the stage stays in class A. The
  headroom of ONE tube is not shown for a pair: the tube driven to
  cut-off is the partner of the one that carries the signal there.

The optimizer status line additionally reports Pa and Pg2 — at rest and, where
it is more, under the signal — the amp class and the UL tap of the best point,
and the same tap is shown when a Pareto/Top-N point is applied.

## Warnings Indicator (top status bar)

Every degraded result is surfaced in the UI —
the log records everything, but the interface is the primary channel:

- **⚠ N indicator** at the right end of the main-window top status bar
  aggregates warnings from the last analysis run, the last optimizer run,
  the last model fit (its verdict and its alerts) and application startup
  (broken config/calibration/data files). Click it for the full grouped
  list; it hides itself when there is nothing to report. The window has
  no bottom status bar — it stayed blank in normal operation, so the
  indicator lives in the top bar and one-off notices (settings load) use
  a dialog.
- **Amplifier tab results panel** prepends orange ⚠ lines when the
  analysis is degraded: a requested model was not found (fell back to
  raw measurements), the Ug2 filter matched no points (levels mixed),
  DFT was requested without a model (5-point used), or samples of the
  cycle stayed unsolved (THD/Pa avg may be inaccurate near clipping) —
  those Newton left where the circuit equation may have more than one
  root; a sample with a single root is finished by bisection.
- **Optimizer status** lists refine-phase degradations: refinement failed,
  or Nelder-Mead not fully converged.
- **Model dialog** fits in the background: the window goes on meanwhile, and
  Cancel gives the fit up (Dempwolf to a scan of a score of points takes up to half
  a minute). It shows fitter warnings under the fit summary (the search
  ended before a minimum, a poor fit, points of one grid level or of one anode
  voltage only — such a fit is not called good, however small its error —, a
  search stopped by its limits, with the number: `Kg2 = 20000` off a scan of 19
  points, whose curves beside those points may be anything; no
  screen current in the data, too few Ug2 levels for Reefman splitting,
  underdetermined grid fit, below-knee masking without Ig2 data). They go with
  the model wherever it goes: a ⚠ by its
  name in the legends and the lists of series, and in words in the table of the
  models compared, in the message of the SPICE export and in the table of the
  LTspice check.
- **Outputs not reset** — beside the `Reset all` button the top bar
  names the outputs a reset could not reach (`⚠ Outputs NOT reset: Ua,
  Ug2 — the tube may be under voltage`). The tester keeps its last
  setpoints, so such an output is live on the tube. The text stays —
  through reconnects and whatever else the status line shows — until a
  later reset reaches those outputs; nothing is re-sent by itself, the
  operator presses the reset again. It is fed by every reset there is:
  the one after a scan or a Health test, the emergency stop, `Reset HV`
  / `Reset All` of the Manual tab, and a reset asked for on a closed
  port. Every reset goes through all its outputs whatever happens to
  the ones before, so one failed write does not leave the rest live. A
  reset asked for while another is running is not dropped: the outputs
  the running one does not go through get a reset of their own right
  after it, and the tester counts as busy until then; one that cannot
  be started (the port closed meanwhile) names its outputs here. A
  preheat whose port fails after it has set the heater names `Uh, Ih`
  here too — the heater stays where the preheat last set it.
- **Manual tab on a port in trouble** — a `Set` button or `Apply All`
  whose write does not get through says which output and why in the
  status line of the top bar (and turns the link lamp orange) instead of
  failing silently; `Apply All` stops at that write, since what follows
  was planned on top of it. A command that went out and was not confirmed is
  told apart from one that was not sent: "Sent, not confirmed — Ua: … the
  voltage may be on the tube". The line goes with the next write of that output
  that gets through, or with a reset that reaches it. A setpoint sent by hand
  does not wait for a poor line: the tester is asked once, and the window goes
  on hearing the emergency stop.
- **Emergency stop** reports channels that FAILED to zero in a critical
  dialog — the tube may still be under voltage on those. It zeroes the
  outputs at once, without waiting for the run it stops or for the reading
  that run is in the middle of: its commands go first on the line. Once the
  run is over it does so again, and this time asks the tester: zeros that did
  not get there are told in a dialog and named in the top row — and sent again
  every second, through a port opened anew, until the tester confirms them: with
  the cable back in, nothing stays on under a stop. The status line
  keeps saying "EMERGENCY STOP" whatever the poll has to say meanwhile. Nothing
  starts by itself after it, the S/R/K of the stopped scan included.
- **Tube Health protection dialog** warns first of all when the post-trip
  Ug1 restore failed (the tube may still be conducting).
- **Scan summary dialog** appends ⚠ lines when setpoints failed to settle
  within tolerance (points measured off the requested operating point) or
  Ia was unstable and re-read with robust averaging (check tube contact) —
  even when every curve completed. It also says what the run **read above
  a limit**, each limit on a line of its own (the screen limits first):
  how many readings, how many of them are among the saved points, and the
  highest as a percentage of the limit. "Curves stopped at the Pa limit"
  alone says nothing of a reading that went over it; a scan that kept the
  tube under its limits has no such line.
- **SRK results** carry the measured uncertainty: ±% per repeat in the
  results table, the mean ±% of the repeats in its AVG row — the same
  mean as the summary line under the S/R/K label — an
  ``uncertainty`` block in the saved measurement JSON (the keys of the
  estimate: ``s_rel``, ``r_rel``, ``k_rel``) and ±% beside S, Ri and µ in
  the table of the measurement report. Those read off a scan carry theirs
  in the same way.
- **Combined export** (Compare tab) validates homogeneity: measurements
  with different Ug2 modes cannot be combined (physically incompatible);
  different tube types ask for confirmation (deliberate analog merges
  like 6P14P ≈ EL84 stay possible). The SPICE "Saved" dialog also warns
  when Kg2 was exported unfitted (no Ig2 data), and the .utd export
  reports grid cells written as Ia=0.0 (curves cut by protection).

---

## Simulated Tester

Selecting the port named **SIM** connects the application to a tester that
is not there. Everything works without hardware: scans in all three sweep
modes, the Health test, the calibration wizard, the plots and the reports.

- **Socket** — a tube of any catalogued type, as a specimen with its own
  identity, transconductance and cathode wear, or the **resistor** the
  current pages of the calibration wizard are built around. The identity
  is stored with each measurement, so a handful of specimens makes a
  population that the matching panel can select a pair or a quad from.
- **Faults** — a silent port, a truncated reply, a wrong checksum, a port
  that raises, a heater that has gone, outlier readings, any protection
  flag. Each lasts a chosen number of exchanges, which is what separates a
  failure the application recovers from and one it must report.
- **Trip levels** — `Ia max` / `Ig2 max` / `Ih max` can be lowered so
  protection fires at a working point instead of at the real limit.
- **Measuring-path error** — a deliberate gain and offset per calibration
  slot, for the calibration wizard to find. Anode current has one slot per
  range, which is the seam the wizard's stitch page removes.
- **State** — commanded, actually present and reported side by side, plus
  the last exchanges on the wire.

The panel opens from the **Simulator** button next to **Connect**. Full
description, including what the simulator does *not* prove, is in
[SIMULATOR.md](SIMULATOR.md).

---

## Tube Reference

Every list of tube types opens the **tube reference** instead of a
drop-down: the Measure and Tube health tabs, the simulator window and the
model dialog's reference parameters. It is also the **Reference** tab.

- **Search** by the type or by any of its names in any spelling and script
  (6П14П, 6p14p, 6BQ5 all find EL84); filters by kind, socket, base,
  heater, "I have measurements", "the tester can test it".
- **The table** shows the tester's typical mode and its S, Ri, μ; tubes
  for calculation only (no tester card) in violet.
- **Favourites** — the ☆ of the card marks a tube; the ★ box of the filter
  bar shows only the marked ones. They are kept between starts.
- **The card** of the tube selected: its modes and SRK from the tester card
  and the datasheets, the pinout drawn the way datasheets draw it with how
  the tester's socket (or the external connector) reaches each pin, its
  analogs, the reference models with their curves, the user's scans and the
  local datasheets.
- **Comparing types** — tick two to four tubes: their parameters, pinouts,
  datasheet modes and model curves side by side, each against the first
  one ticked.
- **My scans over the model** — on the card's Models page, up to four of
  the user's scans of the type laid over its reference model, with S, Ri,
  μ against the card and Ia at the tester's point against the model; on the
  Reference tab **Open in Compare →** takes the ticked scans to the Compare
  tab, ticked there.

Full description and the data files: [TUBE_REFERENCE.md](TUBE_REFERENCE.md).

---

## Keyboard / UI Tips

- **Double-click** a color cell in Compare table to change the curve color.
- The lists of **Ug2** follow the data as they arrive.
- **Tab** goes from a table on to the next field; inside it the arrows go
  from cell to cell.
- **Auto Ia / Auto U** buttons rescale axes to fit the curves in sight (the
  lamps and the Ug2 levels the lists leave ticked).
- All limit values (Pa max, Ua max, Ia max, load line) are auto-filled from
  the lamp configuration when you select a tube type.
- A number past the end of its field is not taken: what stood there stays, for
  a grid the deepest bias there is, and the field says how far it goes. (`350`
  typed for an anode that goes up to 300 V is not 35, nor `-30` for a grid that
  goes down to −24 V −3.) Enter behind a number not taken sends nothing to the
  tester and closes no dialog. A field whose figures are rubbed out one by one
  holds what stood there before, not the last figure left.
- In a field of numbers the point and the comma are both the decimal point,
  typed or pasted, whatever the language of the system. Typed on the one
  that stands there, it steps over it and marks the fraction: the next
  digit begins a new one; typed further left, the new sign counts. A field
  of whole numbers rounds what it is given, a half up; three digits behind
  the sign are thousands there, where the field has room for them
  ("20,000"). (By itself Qt takes one of the two signs and drops the
  other: "25.5" became 255.)
- Hover over any control to see its tooltip with detailed description;
  in the Tube Health tables, hover a column header to see what the column
  means and how it is computed.
- **The UI is light only for now**, independent of the OS colour scheme;
  a dark-theme option is not available yet.

---

## Sources

Sources behind the statements on tube end of life in the Tube Health
section. The full registry (all entries, statuses, local copies) is
`external_sources/SOURCES_INDEX.md`.

### The Life and Reliability of Valves (Philips Technical Review 18, 1956)
- url: <https://dalmura.com.au/static/The%20Life%20and%20Reliability%20of%20Valves-1956.pdf>
- type: theory
- local_copy: `external_sources/theory/philips_tech_review_1956_life_reliability_of_valves.pdf`
- role: end of life as a parameter threshold
- note: "A valve is regarded as unserviceable when its mutual conductance
  has dropped to 70% of the nominal value", or when its grid current has
  risen past a limit; sudden failures (open circuits, shorts, heater-
  cathode breakdown) give no warning in the parameters.

### Radiotron Designer's Handbook, 4th ed. (Langford-Smith, 1953)
- url: <https://worldradiohistory.com/ENCYCLOPEDIAS/Radiotron-Designers-Handbook-4th-Edition-1953.pdf>
- type: theory
- local_copy: `external_sources/theory/radiotron_designers_handbook_4ed_1953.pdf`
- role: end-of-life limits by tube function; instantaneous tests do not predict life
- note: Ch. 3, Sect. 2(iv)(b), printed pp. 88-89: the R.M.A. ET-107 life
  test end points, "typical of the practice followed by American valve
  manufacturers": 65% of rated transconductance for RF/IF amplifiers, 50%
  for general-purpose triodes, 50% of rated power output for power output
  types — percentages of the published rated values, not of a tube's own
  initial reading. Sect. 2(iii)(D): no schedule of instantaneous tests,
  however comprehensive, can reliably predict a valve's performance in
  operation; that needs recorded observations over operation (life tests).

### MIL-E-1J: Electron tubes, general specification (US DoD, 1985)
- url: <https://www.effectrode.com/wp-content/uploads/2020/05/MIL-E-1.pdf>
- type: documentation
- local_copy: `external_sources/theory/mil_e_1j_electron_tubes_general_spec_1985.pdf`
- role: formal life-test end points
- note: A tube fails the life test when it leaves ANY of the end-point
  limits set in its type sheet (e.g. MIL-PRF-1/484, type 6299: at most a
  25% transconductance decrease over 1000 h).

---

*Generated for LM19 Tube Tester v1.0*
