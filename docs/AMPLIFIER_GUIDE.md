# Amplifier Analysis — User Guide

Quick guide to using the **Amplifier** tab for designing tube amplifier stages
based on measured (or loaded) VA characteristics.

---

## Quick Start

1. **Scan a tube** (or load a saved measurement / import CSV).
2. In **Plot Options** (below the plot area), check **Load Line** checkbox.
3. Set **Ub** (supply voltage) and **Ra** (load resistance).
4. Switch to the **Amplifier** tab in the left panel — controls and results appear.
5. Click the **Amplifier** tab in the plot area — sweep plots appear.

> Parameters (Ub, Ra, Ug1, Swing) are bidirectionally synced between
> Plot Options and the Amplifier control panel — change in one place,
> both update automatically.

---

## Interface Overview

The amplifier controls live in the **left panel** (tab "Amplifier"), while the
plots occupy the main area (tab "Amplifier" in the plot tabs).

```
 Left Panel                          Main Plot Area
+---------------------------+  +-----------------------------------+
| [Measure] [Amplifier]     |  |  [2D] [Transfer] ... [Amplifier]  |
|                           |  |                                   |
| Circuit  [Single-Ended v] |  |  THD & Pout        Distortion     |
|          [Auto Q][Opt.Ra] |  |  vs Amplitude       vs Ra         |
|  (SE Xfmr: +Ra_dc)        |  |  (left plot)       (right plot)   |
|  (CF: +Rk +Rl)            |  |  Left plot switches to Pareto     |
|  (PP: +Ra_aa +Ra_dc)      |  |  when Optimizer runs.             |
|  (SE Xfmr and PP:         |  +-----------------------------------+
|    Screen tap [43] %      |
|    Cathode winding [10]   |
|      [% of anode turns v])|
|  (PP: UL sweep [Presets]  |
|       Cathode sweep [Off] |
|       [Matched pair])     |
|                           |  Parameters Ub/Ra/Ug1/Swing are
| Source                    |  bidirectionally synced with
|  Source  [Scan 1 (247) v] |  Plot Options controls.
|  Data    [x]Meas [x]Koren |
|  HD method  [Auto      v] |  The working line of the selected
|  [ ]Show HD4/HD5          |  circuit is drawn live on the 2D
|  [ ]Show Gain/Zout/Pa     |  plot as these controls change.
|                           |
| Parameters                |
|   Ub [250] Ra [5.0]       |
|   Ug1 [-7] Swing [0]      |
|   Pa max [12.5] NFB[ ]6dB |
|                           |
| Optimizer (collapsed)     |
|   Target [Min THD v]      |
|   Pout min [0] THD max [0]|
|   Min class A power [Off] |
|   Ub range / Ug2 range    |
|   [Run][Cancel] [Pareto]  |
|   [Top candidates...]     |
|   [====progress bar====]  |
|                           |
| Results                   |
|  Q: Ua=189V Ia=3.2mA      |
|  THD=1.8% Pout=42mW       |
|  Gain=38.2 Zout=43.5k     |
|  [Verify in LTspice][Auto]|
|  [ ]Sweep  [ ]IMD         |
+---------------------------+
```

**HD method**, **Screen tap / Cathode winding / UL sweep**, **THD max**,
**Min class A power** and **Verify in LTspice** are covered in their own
sections below.

---

## Step-by-step Workflows

### Workflow 1: Find Optimal Bias (Auto Q)

**Goal:** Minimize distortion at a given supply voltage and load.

1. Set **Ub** and **Ra** in Plot Options.
2. Open the **Amplifier** tab.
3. Click **Auto Q**.
4. The system sweeps the measured Ug1 levels and picks the bias at which the
   stage of the panel — its circuit, its source, its method — distorts least,
   among those at which the tube stays within its Pa max and its screen within
   the Pg2 max of the card, at rest and under the signal. (The hotter a tube the
   less it distorts: without the limits the search ended at the hottest bias.)
   The distortion is compared at ONE swing: the one set on the panel, or half of
   the one shown when none is set.
5. The Ug1 control updates automatically — all plots refresh.

A push-pull pair is computed as a pair: two tubes cancel the harmonic one of
them would be chosen by. The bias on the panel is one of those compared: a press
never leaves a better one.

The results panel shows the optimal Q-point: Ua, Ia, Ug1, THD, Pout,
and the auto-bias cathode resistor value Rk.

### Workflow 2: Find Optimal Load Resistance (Optimize Ra)

**Goal:** Find the Ra that gives minimum distortion for the current bias.

1. Set **Ub** and **Ug1** (bias point).
2. Click **Optimize Ra**.
3. The system sweeps Ra from 10% to 1000% of the current value — over
   loads the Ra field can hold, hundredths of a kilohm — and picks the one
   with minimum THD.
4. The Ra control updates automatically.

Look at the **Distortion vs Ra** plot (right) — the grey dotted
vertical line shows your current Ra. The THD curve shows how distortion
varies.

> **Not for a cathode follower or a push-pull pair.** The tool sweeps
> the anode load of ONE tube. A follower has none: it works on its
> cathode resistor and the load behind it (Rk and Rl). The load of a
> pair is its Ra_aa, and one tube on a resistive load is another stage:
> for a pair run the Optimizer, which sweeps Ra_aa together with the
> bias. The button is greyed out for both circuits and its tooltip says
> why.

### Workflow 3: Evaluate Headroom

**Goal:** How large a signal can the tube handle before clipping?

The results panel always shows:
```
Headroom: ±X.X V (neg: cutoff, pos: grid current)
```

- **neg: cut-off** — the tube reaches Ia ≈ 0 (signal clipped at bottom)
- **pos: grid current** — Ug1 reaches 0V (grid starts drawing current)
- **end of the measured levels** — ran out of measured data (scan a
  wider Ug1 range)
- **the next curve ends before the load line** — the level was measured, but
  its curve was not taken as far as the line: the scan ended at its Ua, or a
  limit cut the curve short

The headroom determines the maximum undistorted signal swing. The
dissipation of the anode does not end it: its limit is one of the mean over a
cycle, and the panel shows that mean beside the limit. With a model a swing
beyond the headroom is computed all the same; when it takes the grid above the
cathode the panel says so, for the grid current that flows there is not in the
model.

A push-pull pair shows **Drive limit** instead: the positive side
alone. The tube driven to cut-off on the negative side is the partner
of the one that carries the signal there, so the headroom of one tube
would stand below the drive the pair works at. Where a tube does cut
off, the panel adds the drive up to which the stage stays in class A.

### Workflow 4: Design Power Stage

**Goal:** Maximize output power at acceptable distortion.

1. Set Ub to your supply voltage, Ra to your output transformer impedance.
2. Click **Auto Q** to find optimal bias.
3. Look at the **THD & Pout vs Amplitude** plot (left):
   - Yellow line (THD%) — grows with signal level.
   - Purple dashed line (Pout) — output power.
   - Horizontal gray dashed line — 1% THD reference.
4. Find where THD crosses your acceptable limit (e.g., 3%) and read Pout.
5. Adjust **Swing** in Plot Options to set the desired operating point.
6. If requested swing is outside measured data range, Amplifier now clamps it
   and shows a notice in the results panel.

### Workflow 5: SE Transformer Analysis

**Goal:** Analyse a single-ended stage with a transformer-coupled load (typical for
output stages like EL84, 6L6, 300B).

1. Select **SE Transformer** from the circuit type dropdown.
2. Set **Ra** to the reflected primary impedance (kΩ) — this is the AC load.
3. Set **Ra_dc** to the DC resistance of the primary winding (kΩ, typically 0.02–0.5).
4. Set **Ub** and **Ug1** as usual.

**How it differs from resistive SE:**

- **DC Q-point** sits near Ua ≈ Ub (the winding has low DC resistance), so the
  tube runs at much higher plate voltage than a resistive load would give.
- **AC load line** passes through the Q-point with slope −1/Ra and can extend
  Ua **beyond Ub** — the transformer primary stores energy and swings the plate
  voltage higher than the supply.
- **Result:** significantly higher output power and different distortion profile
  compared to a resistive load of the same value.

> **Pentode output stages almost always use transformer coupling.**
> Selecting "SE Transformer" instead of "Single-Ended" gives a physically correct
> analysis. The "Single-Ended" (resistive) mode underestimates Pout for pentodes.

**Ra sweep:** The Distortion vs Ra plot sweeps Ra as reflected transformer impedance,
using the AC load line at each step.

### Workflow 6: Cathode Follower Analysis

**Goal:** Evaluate a cathode follower stage (gain ≈ 1, low output impedance).

> Numbering shifted: former Workflows 5–7 are now 6–8.

1. Select **Cathode Follower** from the circuit type dropdown.
2. Set **Rk** (cathode resistor) and **Rl** (external load) — these
   appear automatically. Rk carries the rest current; Rl hangs on a
   capacitor and loads the signal only (0 = no external load).
3. Set **Ub** and **Ug1** in Plot Options. **Ug1 is the grid-to-cathode
   bias**, the same voltage the curves were measured at — not the
   voltage of the grid against ground, which is tens of volts positive
   and depends on Rk and the current. The results name both.
4. Set **Swing** — here it is the drive **against ground**: what the
   preceding stage has to deliver. The output follows almost all of it;
   the grid-to-cathode swing is the small remainder.
5. The analysis shows:
   - **Gain** — slightly less than 1.0 (e.g., 0.85–0.95).
   - **Zout** — very low, approximately 1/gm (typically 0.3–1 kΩ): what
     the external load sees.
   - **THD** — tenths of a percent: all of the output is fed back.
   - **Load / At rest / Drive** lines — the two loads (Rk at rest,
     Rk ∥ Rl for the signal), where the cathode and the grid stand
     against ground at rest, and what the drive turns into at the
     output and between grid and cathode.
   - gm, ra and μ are those of the tube at the rest point.
   - **In the load Rl** — with an external load the stage spends its
     output power in Rk and Rl side by side: Pout and P1 above are the
     power in Rk ∥ Rl, and this line gives the part Rl itself receives
     (Rk / (Rk + Rl) of it). The optimizer and the **Ra sweep** dialog, which
     choose the load, go by this part: the whole grows with an Rl that takes
     next to nothing of it.

> **Fit a model for a follower.** The measured grid levels are
> grid-to-cathode voltages; the follower spreads them over ten times the
> drive (a gain of 0.9 leaves a tenth of the drive between grid and
> cathode). Without a model a swing of a few volts holds a single
> measured curve and the methods that read the curves say so
> ("sparse data"); tens of volts work. A fitted model has no such limit.

> **Note:** The load plot of the tab and the **Optimize Ra** button are
> disabled for CF since the cathode load is set by Rk/Rl. The **Ra sweep** of
> the plots goes over its external load, Rl, at the Rk it has. Use the THD vs
> Amplitude plot to evaluate linearity. Auto Q finds the rest point anew
> for every bias it tries — it moves along the Rk line.

### Workflow 7: Push-Pull Analysis

**Goal:** Evaluate a push-pull output stage with even harmonic cancellation.

1. Select **Push-Pull** from the circuit type dropdown.
2. Set **Ra_aa** (anode-to-anode impedance) — appears automatically.
3. **"Matched pair"** button (default: ON) — uses the same tube data mirrored.
4. To use real second tube data:
   - Load a second measurement via the Compare tab → "Show on main plot".
   - Uncheck **"Matched pair"**.
   - Choose the second tube in the **Tube B** list. The choice is yours: the
     program neither makes it nor changes it, and until you choose the pair
     has no figures. The measurement picked in **Source** is not in the list.
   - Both tubes must have been measured at the same screen voltage: a pair
     feeds both screens from one supply.
   - The results name the measurements that stand as tube A and tube B, and
     warn when the two are of different types.

**What to look for:**
- **HD2** should be very low (< 1%) for a matched pair.
- **Balance error** shows how well the pair is matched (0% = perfect).
- **HD3** dominates in PP — this is the main distortion component.
- **Pout** is calculated as `(Ia_pp × Ua_pp) / 8` (standard sinusoidal power formula).

### Workflow 8: Use with Saved Measurements

The Amplifier tab works with any data source:

1. **Current scan** — active measurement from the tester.
2. **Overlays** — measurements loaded via Compare tab → "Show on main plot".
3. **Imports** — CSV or uTracer data imported via File → Import.

Use the **Source** dropdown to pick which dataset to analyze.
The control is always visible and shows point count for each source.
The maps and the limits drawn on the plots go over to the dataset picked.
A new scan takes the points of the last one off, and a measurement shown
beside it stands in the list alone for that time; with the first curve the
stage is of the current scan again.

**The stage belongs to the tube it is computed on.** Choosing a lamp for
the next run leaves the stage on the panel as it is while there are data
to compute it on. Its card — Ub, load, bias, limits — goes to the stage
when there are none: before the first scan, after **Clear**, at the start
of the scan of that lamp. Few cards name a load; the one a card has put into
the field leaves with that card, and a load you have set yourself stays.

**A fitted model belongs to the series it was fitted to.** The **Data
source** list offers the models of the series chosen in **Source** and
no others: with two tubes on the plot, each is analysed with its own
model, and a tube that has none says so instead of borrowing its
neighbour's. A model is fitted in the mode of its series — triode,
pentode, or pentode in triode connection — whatever the scan setup is
armed for at that moment; the same holds for the SPICE export and for
the LTspice verification. Models go with their data: a new scan removes
the models of the scan it replaces, and removing a series removes the
models fitted to it.

A **push-pull** stage has one set of numbers, not one per source: it is
computed on the first ticked model that belongs to the series, on the
measured curves otherwise. The results say which ("Pair computed on"). DFT
and Auto compute it on the model; 5-point, and Chebyshev for a pair without
windings, read the measured curves whatever is ticked, and the results say so.

### Workflow 9: Multi-Parameter Optimizer (Pareto)

**Goal:** Find optimal combination of Ub, Ug2, Ug1, Ra, and Swing simultaneously.

1. Open the **Optimizer** section in the Amplifier panel (click to expand).
2. Set **Target**: Min THD, Max Pout, or Balanced.
3. Optionally add constraints: **Pout min** (W), **THD max** (%) and — for
   push-pull — **Min class A power**. See *Optimizer constraints* below.
4. For model mode, set **Ub range** and **Ug2 range** if needed (two equal ends
   hold the run to that voltage). Both are
   filled in from the card of the tube analysed — the supply up to its
   Ua max, the screen over the range its card is scanned at — each time
   another tube is analysed; they are yours to change.
   The Ug2 range acts for a run on the model of a tube measured at screen
   levels. A run on the measured curves goes over all of them; data that
   read no voltage of the screen keep it at the one the stage stands at. The
   fields are grey then and say why.
   For push-pull, **UL sweep** decides whether the screen tap is searched too.
   A push-pull pair is optimized at ONE screen voltage — the level the
   analysis stands on: its Ug2 range fields are greyed out and say so. To
   try another screen level, choose it and run again.
5. Click **Run**. Progress bar shows three phases:
   - Grid sweep (Ug1 × Ra, optionally Ub × Ug2)
   - Swing sweep (top-N points re-evaluated at multiple amplitudes)
   - Pareto refinement (scipy Nelder-Mead in parallel on front points)
6. The left plot switches to **Pareto front** (THD vs Pout trade-off):
   - Gray dots = all valid grid points
   - Green dashed line = grid Pareto front
   - Cyan solid line = refined Pareto front
   - Yellow star = best grid point
   - Cyan star = best refined point

   Points whose figures cannot be trusted are not shown at all: a stage
   whose circuit did not solve at part of the cycle, harmonics larger
   than the fundamental, a pair read for the larger part beyond the
   anode voltages its tubes were measured at. The status line says when
   some were left out.

   A pair has little distortion, and the best of thousands of points read off
   measured curves is the one whose errors of the readings cancel: 0.00 % is
   offered of a pair that has a few tenths. So the curves of the best point are
   read again with the noise of the tester in them, and the run says up to what
   its THD goes then, where that is well above the figure read. The point is a
   good one all the same; its THD is not that small. Where it has fewer than
   five measured Ug1 curves inside its swing, the run says how many.

   A result belongs to what its run was asked: the stage, the data and the limits.
   Change the circuit, the analysed series (or the second tube of a
   pair), the data source, the HD method, a limit (Pa max, THD max, Pout min,
   class A), the screen level a pair stands at or the data on the plots, start a
   new run or cancel one — and
   the Pareto plot, **Apply best** and **Top candidates** are cleared, and
   with them the warnings of the run,
   with a line in the status saying so: a point of one stage must not
   be applied to another. A run still going for a stage that has left the
   panel is stopped. Changing Ub, the load, the bias or the swing
   keeps the result — applying a point does exactly that; so do the target and the
   ranges of the search, which are for the next run.
7. **Hover** over Pareto points to see THD, Pout, Ub, Ra, Ug1, Swing, Class,
   Pa — and Pg2, the dissipation of the screen, of a tube that has one: at rest
   and, where it is more, under the signal.
8. **Click** on any Pareto point — all parameters apply automatically
   (Ub, the load, Ug1, Swing, Ug2, and the windings), as precisely as
   the fields hold them. The load of a cathode follower goes into its
   **Rl** field. The screen voltage of a point is one of the measured
   screen levels: a run on a model sweeps the screen over the levels
   inside the Ug2 range — the same ones a run on the curves goes over.
   Only when the range holds none of them the screen is swept over a
   grid of its own; the run warns about it, and applying such a point
   says in the status line that the panel shows another screen
   voltage.

   After a point is applied the panel computes it on its own, and the
   status line says when that is not what the list said: "the panel
   cannot compute this point", or both pairs of figures — the panel's,
   of the source the point was computed on (the curves or the model), and
   the list's. The fields hold a point to hundredths, and an
   optimum that stands on the very edge of the swing the data allow
   may come out differently after that rounding; the THD and the power
   of a transformer stage without a model are computed by the panel on
   another line than by the optimizer (the run warns about it). Its rest
   point, and so the anode dissipation, is the same in both.

   The bias is searched over the grid levels the analysed series was
   measured at, and the Ug1 field of the panel holds every level of
   the data on the plots — also those of a scan brought from elsewhere
   that goes far below the range of the tester.
9. Toggle **Pareto** button to switch between Pareto and THD vs Amplitude plots.
10. **Top candidates...** opens the ranked list if you would rather apply a
    runner-up than the single best point. The point the run chose for
    its target is marked with a star and selected; the list also shows
    the anode dissipation at rest, that of the screen and the class of every
    point, and calls the load what the circuit calls it (Ra, Raa, Rl). What
    a column is, its header says when pointed at.

    The line under **Data source** (section **Source & Data**) says what a
    run started now would be computed on: measured curves, the fitted model
    (a single tube, with the Optimizer section open and a range of Ub in
    it), a pair on its model or a pair on measured curves — and where its
    screen stands. On the Pareto plot the points that fail the constraints
    are drawn where the view reaches them but do not set its scale, and the
    THD limit of the run is a dashed line, named in the legend.
11. Click **Cancel** to abort a running optimization.

> The optimizer runs in a background thread — the UI stays responsive.
> Model mode sweeps Ub continuously; the screen voltage goes over the
> measured screen levels in both modes.

### Workflow 10: Export to LTspice

**Goal:** Generate a ready-to-simulate LTspice schematic with the fitted tube model.

1. Design your amplifier using the Amplifier tab (set Ub, Ra, Ug1, circuit type).
2. Go to **File → Export SPICE Model**.
3. Select model type (Koren / Dempwolf / Reefman).
4. Check **"Generate amplifier circuit"** and select circuit type (named as on
   the Amplifier tab):
   - **Single-Ended** — simple RC-coupled stage; its cathode resistor is the one
     that gives the bias of the panel
   - **SE Transformer** — transformer-coupled output (set Rload and f_low)
   - **Cathode Follower** — unity-gain buffer
   - **Push-Pull** — select Tube A and Tube B sources (matched or mismatched)
5. Choose filename (e.g. `12AU7_V1.sub`) — the name becomes the subcircuit name.
6. Click OK → files are generated:
   - `.sub` — SPICE subcircuit
   - `.asy` — LTspice symbol
   - `*_amp.asc` — amplifier schematic (or `*_se_xfmr.asc`, `*_cf.asc`, `*_pp.asc`)
7. Open the `.asc` file in LTspice — circuit is ready with your tube and components.
8. Run it. The Single-Ended stage starts with a DC sweep over the grid levels
   of your scan, around its rest at 0 V of the source (for a transient or a
   frequency run comment out `.dc` and uncomment `.tran` or `.ac`: the source
   has the **Swing** of the panel); the transformer stages —
   SE Transformer and Push-Pull — and the Cathode Follower start with a
   transient run at 1 kHz.

> **The transformer stages are exported as you analysed them.** SE
> Transformer and Push-Pull take the operating point of the Amplifier tab:
> the bias Ug1 sits on the grid source as a fixed bias, the drive is the
> **Swing** of the panel (left on auto — the swing the analysis itself
> took), and the cathode goes straight to ground or to its winding —
> there is no cathode resistor. A push-pull stage is drawn on a
> real output transformer: a centre-tapped primary sized by Ra_aa, the
> load on the secondary, the two grids driven in antiphase. Run in
> LTspice, such a schematic delivers the output power the analysis shows
> — within about 2 % for a pair and 5 % single-ended in our checks (real
> windings carry their resistance in the signal path; without it the two
> are half a percent apart).

> **So is a cathode follower.** Its schematic carries the Rk and Rl of
> the panel, the load behind a capacitor, and the bias the way the
> analysis takes it — grid to CATHODE: the grid source stands on a net
> that holds the rest voltage of the cathode (`Rhold`, `Chold`), so you
> do not have to work out the grid voltage against ground. The screen
> supply of a pentode follower is tied to the cathode. In our checks the
> output of such a schematic is within half a percent of the analysis.

> **The screen is fed the way you analysed it.** The screen supply of a
> pentode schematic is the Ug2 level the stage was analysed at (the one
> next to the series), not some other level of the scan. With a **screen
> resistor** set, the schematic carries it — one per tube, between the
> supply (or the screen winding) and the screen — fed from the voltage
> the analysis feeds it from, and the **capacitor** across it when it is
> ticked. That capacitor is sized to hold the screen for the whole run,
> so the schematic shows the numbers of the panel (the screen at its
> rest voltage). Replace it with the real part to watch the screen
> settle under a signal that lasts.

> **Transformer parameters:** Rload = speaker impedance (4/8/16Ω).
> f_low = low-frequency -3dB point (20Hz for hi-fi, 50Hz for guitar).
> Primary inductance is computed automatically: L = Ra / (2π × f_low);
> the windings are coupled with K = 0.9995 (the leakage of a good output
> transformer) — edit the `K1` line to model a worse one.

> **Screen tap and cathode winding:** the values set on the Amplifier tab
> go into the schematic of a transformer stage as real windings on the
> same core (`Lk` in the cathode lead, `Ls` feeding the screen; `…a` /
> `…b` for the two tubes of a pair), with the turns, the phase and a
> share of the winding resistance.

> **PP mismatched pair:** Export Tube A and Tube B from different measurement
> series. The schematic will reference two different `.sub` models.

> To check the analysis itself rather than export it, use **Verify in LTspice**
> in the Results section — it simulates the circuit as the engine idealizes it
> and puts engine vs LTspice side by side. See *Tips*.

---

## What Each Parameter Means

| Parameter | Where | Description |
|-----------|-------|-------------|
| **Ub** | Plot Options / Amplifier panel | Supply voltage (V). X-intercept of the load line. Synced bidirectionally. |
| **Ra** | Plot Options / Amplifier panel | Anode load resistance (kΩ). For SE resistive: slope of load line. For SE Transformer: reflected impedance (Ra_ac). Synced bidirectionally. |
| **Ug1** | Plot Options / Amplifier panel | Quiescent grid bias (V, negative). The operating point. Synced bidirectionally. |
| **Swing** | Plot Options / Amplifier panel | Half-swing amplitude (V). 0 = auto (maximum symmetric). Manual values are clamped to available measured range. Synced bidirectionally. |
| **Pa max** | Amplifier panel | Maximum anode dissipation (W). For thermal limit check. |
| **NFB** | Amplifier panel (Parameters row) | Global negative feedback around this one single-ended stage (dB at small signal). Gain falls by the depth asked for, Zout by that of the loop without the load (for a pentode behind a transformer much more), and DF grows with it; THD is the closed loop solved at the same output — its line names the drive it takes and the depth at this swing. Greyed out for a push-pull pair and a cathode follower, where it is not computed. The optimizer and the swing plot do not account for it and say so. |
| **Rk** | Amplifier panel (CF) | Cathode resistor (kΩ). Carries the rest current: the rest point lies on its line. With a follower, Ug1 is the grid-to-cathode bias and Swing is the drive against ground. |
| **Rl** | Amplifier panel (CF) | External load (kΩ), fed through a capacitor: the signal sees Rk ∥ Rl. 0 = no external load. |
| **Ra_dc** | Amplifier panel (SE Xfmr) | DC resistance of transformer primary winding (kΩ). Typical: 0.02–0.5 kΩ. |
| **Ra_aa** | Amplifier panel (PP) | Anode-to-anode impedance (kΩ). In class A each tube sees Ra_aa/2 (the partner's antiphase current doubles the swing); once the partner cuts off, the surviving tube sees Ra_aa/4. That impedance halving is the class-A→AB kink visible on the PP working line. The line is the path the two tubes take when solved together — on the fitted model when there is one, on the measured curves (from level to level) when there is not; the info line under the plot says which. |
| **Matched pair** | Amplifier panel (PP) | Assume identical tubes (mirror curves). |
| **HD method** | Amplifier panel (Source) | How harmonics are computed — see *Choosing the HD method*. |
| **Screen tap** | Amplifier panel (SE Xfmr, PP) | Screen winding of the output transformer, % of the anode turns (ultralinear tap) — see *Transformer windings*. |
| **Cathode winding** | Amplifier panel (SE Xfmr, PP) | Cathode feedback winding, entered as the datasheet prints it — see *Transformer windings*. |
| **THD max** | Amplifier panel (Optimizer) | Distortion ceiling for the optimizer, % (0 = off). |
| **Min class A power** | Amplifier panel (Optimizer, PP) | Lower bound on the class-A region, W or % of Pout. |

---

## Choosing the HD method

The **HD method** combo (Source section) selects how harmonic distortion is
computed. It applies to the results panel, both sweeps and the optimizer.

| Method | Harmonics | Best for | Notes |
|---|---|---|---|
| **Auto** | — | Default | Chebyshev for measurements, DFT when a fitted model is the source. A push-pull pair is computed from the fitted model whenever a matched pair has one — see the push-pull rule below. |
| **Chebyshev** | HD2..HD{2n/3} | Measured curves | Polynomial decomposition of the transfer curve. ~5× slower than 5-point, and it needs more measured curves inside the swing window; where it cannot, the 5-point result is used instead and says so. |
| **DFT** | HD2..HD9 | Fitted models | FFT of a synthesised waveform; needs a model. Without one it falls back to 5-point and says so. |
| **5-point** | HD2, HD3 only | Quick looks | Classic Radiotron method. Fast, but blind to HD4+. |

Practical rules:

- **Push-pull: the curves give the pair — as far as they were scanned.**
  A pair computed from measured curves (5-point, Chebyshev) is solved
  the way a model is: both tubes together, each read at its own anode
  voltage — the falling anode of the working tube, the rising one of the
  idle tube. Curves and model agree within a few percent. What the
  curves cannot give is what was not scanned:
  - **the anodes leave the scan.** The rising anode reaches the supply
    voltage plus the swing of half the primary — up to twice the supply
    for a pair driven hard — and the falling one may drop under the
    first reading of a hot curve. There the curve of a triode (a pentode
    with its screen on the anode too) goes on as the curve above it does,
    any other along the slope it ends with — no farther than the curve
    itself was scanned; past that its current is held, and none of it
    counts as measured.
    When a visible share of the signal is read that
    way the panel shows ⚠ "the anodes swing N V past the measured anode
    voltages". Scan a wider range of Ua — or fit a model;
  - **hot curves with a single point.** A scan that left a curve after
    its first point (dissipation or screen limit) has one reading for
    that level; the pair is computed with it held, and the ⚠ above says
    so as soon as the swing reaches it;
  - with a fitted model of a matched pair **Auto** computes the pair
    from the model (the label beside the numbers reads DFT), and the
    amplitude sweep beside them follows: a model has no limit on how
    many measured levels fit into the swing and gives the harmonics up
    to the ninth;
  - a swing left at 0 (auto) means the same in every method: as far as
    BOTH tubes were measured upwards of the bias — tube A up to its highest
    grid level, tube B up to its own. How far DOWN a tube was measured does
    not limit the pair: on its way to cut-off it hands the signal over to its
    partner, and its last current is read on along the law of its curves. When
    the tube still carries a visible share of the signal at its lowest level,
    a ⚠ line asks for a scan to a deeper Ug1 - on a model as well, which
    guesses how the tube closes below the curves it was fitted to.
- **A swing left at 0 means "as far as the tube was measured" for a
  single tube too.** Every method — 5-point, Chebyshev, DFT on a model —
  takes the widest symmetric swing the measured grid levels leave around
  the bias. In a stage with feedback (a cathode follower, a cathode
  winding) that is a swing of the DRIVE: a follower with a gain of 0.9
  is driven ten times further than its grid moves against the cathode.
  Only when the bias leaves no room inside the measured levels a model
  is driven ±3 V, so that there is something to show.
- **A method that cannot evaluate the window is replaced, not hidden.**
  Chebyshev wants more crossings inside the swing than 5-point does, so a
  scan on a coarse grid bias step can leave it nothing to fit. The 5-point
  result is then used, the panel shows a ⚠ line naming the method that was
  replaced, and the figures themselves are labelled *5-point* — the label
  beside a number always names the method that produced it. Widen the
  swing, scan a finer grid of Ug1, or pick the method by hand to get the
  one you asked for.
- **With few measured Ug1 curves inside the swing Chebyshev reads between
  them.** A polynomial through three or four levels is not the curve of the
  stage: one THD in four came out more than a tenth of itself wrong, mostly
  too low. With fewer than five the harmonics (HD2 and HD3) are read off the
  smooth curve drawn through the crossings, the one the two tones of the IMD
  pass through; with two or three the panel says that THD is approximate.
- **5-point needs at least 3 measured Ug1 curves inside the swing window.**
  On a narrow swing it would otherwise report an impossibly clean number
  (a real 1.85 % case reads as 0.07 %); the engine rejects such windows
  instead, and the panel shows a sparse-data notice. With a fitted model
  as the source the five ordinates are read off the model itself, at
  their own drive voltages: the limit does not apply, and 5-point agrees
  with DFT up to the harmonics it cannot see. The window — the bias and
  the widest swing — stays that of the measured levels.
- **Grid levels are taken as they were read.** A scan reads the grid
  voltage back with every point. The readings of one level (−7.057,
  −7.053, −7.050 V) are gathered into one level at their mean, to a
  hundredth of a volt — not rounded to a tenth, which would misplace
  the levels by up to a tenth of a scan step. A bias between two levels
  is read between them, the rest point and the five ordinates alike; it
  is not moved to the nearer level.
- **Transformer windings need a tube model — unless the screen stands
  still.** A screen tap and a cathode winding act through a fitted model
  of a matched pair. The measured curves alone can carry them in two
  cases: a triode (it has no screen), and a pentode whose screen winding
  is equal and opposite to its cathode winding, so that the screen rides
  on the cathode. Otherwise a push-pull stage computed with the 5-point
  method on the measured composite cannot see them: the panel then shows
  the stage WITHOUT the windings and a ⚠ line saying so. Without a model
  the windings are dropped as a whole, again with a ⚠ line — never
  half-applied. A single-ended stage with the measured curves AND a
  fitted model ticked as data sources — the state a fit leaves the panel
  in — keeps its windings for the model, the way the optimizer computes
  it; the measured curves cannot carry them, so their column has no
  figures and says why, and the detailed block of the panel, the line on
  the plot and the sweeps are those of the model. A screen resistor
  follows the same rule.
- **With a cathode winding the measured curves lie further apart on the
  drive axis.** Each measured Ug1 level is a grid-to-cathode voltage;
  the drive that puts the grid there is higher by the cathode voltage.
  A swing that held five measured levels of a plain stage may hold two
  of this one — Chebyshev then gives way to 5-point, and a small swing
  ends in the sparse-data notice. Use a larger swing or fit a model.
- Cross-checking is cheap: different methods should agree within ~×3 on THD.
  A larger spread means the swing window or the data is marginal.

---

## Transformer windings: screen tap and cathode winding

Both rows appear for the circuits that have an output transformer —
**SE Transformer** and **Push-Pull**. They describe how the screen and
the cathode are tied to the transformer; everything else on the panel
keeps its meaning.

**Screen tap, %** — turns of the screen winding relative to the anode
winding. The screen then follows the anode:

    Ug2 (to cathode) = Ug2 supply + tap × (Ua − Ub)

0 % is a pentode with the screen on its own supply, 100 % is the triode
connection, the classic ultralinear values sit in between. A negative
value is a winding connected the other way round (positive screen
feedback — used together with a cathode winding in unity-coupled and
"super pentode" stages); the screen then rises above its supply while
the tube conducts, so watch the screen dissipation.

**Cathode winding** — part of the transformer sits in the cathode lead
and its voltage is subtracted from the drive: local negative feedback
(QUAD II, McIntosh). Enter the number the way the datasheet prints it
and pick the form next to the field:

| Form | Datasheet wording | What the load field means |
|---|---|---|
| **% of anode turns** | "cfb 10 %", "ratio tertiary/primary 6 %" | the anode winding |
| **Ω** (Zkk for a pair, Zk for one tube) | "cathode winding 16 Ω"; two separate windings of Z Ω make Zkk = 4·Z | the anode winding |
| **% of whole winding** | "25 % cathode feedback" | the whole anode-plus-cathode winding |

The line under the field repeats the winding in all three forms and adds
the two numbers that matter for the design: the load the tube really
works into (the whole winding, larger than the anode winding by
(1 + turns ratio)²) and β — the share of the anode-to-cathode swing fed
back to the grid. Switching the form keeps the winding and rewrites the
numbers. In ohms the winding is read against the load field: type
another load and the same ohms mean other turns — while a load written
by the program (an applied optimizer point, a click on the Ra plot,
Optimize Ra) keeps the turns and moves the ohms.

What the windings cost and buy, on an EL84 pair (Ub = Ug2 supply = 300 V,
Ra_aa 8 kΩ, bias −11 V; P1 is the fundamental power, ri the internal
resistance of one tube seen from the anode winding):

| Arrangement | Drive | P1 | THD | ri |
|---|---:|---:|---:|---:|
| Pentode | ±9 V | 17.6 W | 9.7 % | 183 kΩ |
| Screen tap 43 % (Hafler & Keroes) | ±9 V | 8.0 W | 2.1 % | 4.2 kΩ |
| Triode connection (100 %) | ±9 V | 3.3 W | 0.50 % | 1.8 kΩ |
| Cathode winding 10 % | ±9 V | 1.2 W | 0.07 % | 0.87 kΩ |
| Cathode winding 10 % | ±32 V | 13.7 W | 2.7 % | 0.87 kΩ |

A cathode winding keeps most of the pentode's power at a triode's
linearity and output resistance — and asks the driver for it: at the
same ±9 V most of the drive is cancelled by the cathode, and the full
power needs ±32 V while the cathodes swing ±23 V against ground.

With windings set, the **Results** panel adds:

- the load the tube sees next to the load of the anode winding, and ri;
- the drive the stage needs (grid to ground) against what reaches the
  grid (grid to cathode);
- the swing of the cathode against ground — check it against the
  heater–cathode rating of the tube;
- the swing of the screen against the cathode. A ⚠ line appears when it
  leaves the range of screen voltages the tube was measured at: the
  model extrapolates there, and a scan with more Ug2 levels is the cure.

On the **2D plot** the working line shows what the anode does (with part
of the screen current in the load it leaves the straight load line).
Each marker carries, under the drive voltage, the voltages the tube
itself has there: `gk` — grid to cathode, `g2` — screen to cathode. The
dashed curves are the tube with its windings at constant drive. The
line is drawn in the tube's own coordinates, so with a cathode winding
the info line names both loads.

Gain, Zout and ri are given as seen from the anode winding — the way the
load is specified.

**Without a fitted model** the windings are still computed where the
measured curves stay valid — a triode, or a screen winding equal and
opposite to the cathode winding (enter the same percentage with a minus
sign as the screen tap). The curves are then used as they are: the tube
gets the larger load, and every measured level is placed at the drive
that reaches it. On a 12AU7 stage with a 15 % cathode winding the two
ways agree: gain 4.32 from the curves against 4.31 from the model, power
within a few percent. What the curves cannot give is a swing beyond the
scan: a transformer stage swings its anode above the supply, and the
usable drive ends where the measured anode voltages do — the panel shows
the swing it could use.

**UL sweep** (push-pull, below the windings) lets the optimizer search
screen taps instead of fixing one:

- **Off** — use the single **Screen tap** value.
- **Presets** — historical taps (0 % pentode, 20 % Acrosound, 35 % 6L6,
  43 % Hafler & Keroes / Mullard, 50 % mid-winding, 100 % triode);
  enable/disable each with its
  checkbox.
- **Custom range** — a min..max range plus **Steps**.
- **Presets + range** — both, de-duplicated.

**Cathode sweep** (push-pull, next row) does the same for the cathode
winding: **Off** uses the single **Cathode winding** value, **Custom
range** tries equally spaced windings from min to max, in % of the anode
turns. More cathode winding lowers distortion and output resistance and
takes power for the same drive — the Pareto plot shows the trade. Every
step is one more pass over the whole grid, and the two sweeps multiply.

**The optimizer and the windings.** The windings entered above are part
of the stage the optimizer works on — for push-pull and for the SE
Transformer circuit (there without sweeps). They need the same things
as in the analysis: a fitted tube model of a matched pair and the
DFT / Chebyshev / auto method — or a stage whose measured curves stay
valid with them (a triode; a screen that rides on the cathode), which is
optimized on the curves with any method. A triode has no screen tap to
sweep; the cathode sweep works for it. A run that cannot compute with
the windings (a pentode on 5-point or without a model, a mismatched
pair) optimizes the stage WITHOUT them and says so with a ⚠ line; its
points then carry no windings.
Without a swing of its own a point is driven as far as the tube was
measured — with a cathode winding that is a larger drive, because the
cathode cancels part of it.

The windings of the winning point are applied along with everything
else when you apply it — by a click on the Pareto plot, **Apply best**
or **Top candidates** — including "none": the panel then shows exactly
the stage the optimizer computed. The status line and the candidates
table name them (`UL` — screen tap, negative for a reversed winding;
`CFB` — cathode winding, % of the anode turns).

---

## Screen resistor

The **Screen resistor** row of the Circuit section (SE, SE Transformer,
Push-Pull) describes how the screen of a pentode is fed when it is not
on a stiff supply:

- **Screen resistor** — the resistor in series with the screen, kΩ, one
  per tube. `none` = the screen straight on its supply, as before.
- **fed from** — the voltage the resistor hangs on. Left at `anode
  supply`, it is the supply of the stage (Ub): the usual dropping
  resistor. Enter a voltage if the screen has a supply of its own.
- **capacitor** — a capacitor across the resistor.

Two things to keep in mind:

1. **Without a resistor** the stage is analysed at the screen voltage
   the tube was measured at (the Ug2 shown next to the series). **With
   one**, the screen stands where the supply less the drop puts it — so
   even a small stopper moves the screen from the measured level to
   `Us − Rg2·Ig2`. If your screen supply is not the anode supply, enter
   it.
2. **The capacitor decides what the resistor does to the signal.**
   Without it the screen follows its own current at every moment —
   local feedback: less gain, usually less distortion, a softer
   overload. With it the screen stands still for the signal and the
   resistor only sets the rest voltage.

**Choosing a dropping resistor.** Enter a trial value and read the
first line of the screen block in the results: it gives the screen
voltage at rest and the screen current. The textbook rule is `Rg2 =
(Us − Ug2 wanted) / Ig2`; the current itself depends on the screen
voltage, so a second try usually lands it.

**Reading the results.** The block starts with what feeds the screen
and where it rests (voltage against the cathode, current, drop,
dissipation of the resistor). Under it:

- without a capacitor — the lowest and the highest screen voltage of
  the cycle, the mean screen current and what the resistor dissipates
  under signal;
- with a capacitor — two states, because the capacitor holds a voltage
  and there are two it can hold:
  - **a burst of signal.** The capacitor still holds the drop of the
    rest current, the screen stands where it rests. These are the
    numbers of the panel, and a line under the screen block says so;
  - **a signal that lasts.** The capacitor settles on the drop of the
    screen current averaged over the cycle. In class AB that current
    rises with the drive, so the screen stands lower and the stage
    gives less. The next line gives this state: the screen voltage and
    by how much it moved, the mean screen current, what the resistor
    dissipates, and the distortion and the power there, labelled with
    the method that computed them.

  A line with ⚠ and two screen currents, that of the model and the measured
  one, says that the stage is computed with a current more than 20 % off the
  one your tube took there. Its power and distortion hang on that current:
  take the model nearest to the scan by the Ig2 columns of *Compare All
  Models*. (The formula of Koren knows no anode voltage for the screen, and
  is the farthest off at a low one.)

  A music signal lives between the two: its peaks see the first state,
  a held chord or a test tone the second. On the **THD vs Amplitude**
  plot the settled state is a second pair of curves, named
  "sustained signal" in the legend (dotted; dash-dot-dot when two data
  sources are drawn, where dotted is HD2): where they leave the curves
  of the stage at rest, the screen starts to sag. A class A stage barely
  moves (a volt or two); a class AB pair on a 22 kΩ dropping resistor
  showed 13 % less output in our example.

**What it needs and where it stops.** A fitted tube model (of a matched
pair in push-pull): the screen ends up at a voltage the tube was not
measured at. Without a model the resistor is dropped and a ⚠ line says
so. If the screen works outside the Ug2 levels of the scan, another ⚠
line says the model is extrapolating — scan more Ug2 levels around the
voltage the screen really has. A cathode follower takes no screen
resistor. The optimizer does not compute it and says so; Auto Q and
Optimize Ra do.

**One resistor common to both screens of a pair.** With a capacitor
across it, enter TWICE its value as the resistor of each tube: both
screen currents flow through the common resistor, so each tube sees the
drop of twice its own current, and the capacitor holds the node for
both. A common 11 kΩ and two of 22 kΩ gave the same distortion and
output to four digits in our LTspice check, in class A and in class AB.
Without a capacitor the two arrangements differ (the common node
follows the SUM of two currents in antiphase) and the common resistor
is not modelled.

An unbypassed resistor makes the analysis several times slower: the
screen voltage is solved at every point. A bypassed one adds a fraction
of a second: the settled state is searched for the swing of the panel
and for a dozen swings of the amplitude plot.

---

## Optimizer constraints

Beyond **Target** and **Pout min**:

- **THD max** (%, 0 = off) — the datasheet-style question "how much power at
  X % distortion?". Points exactly at the cap pass. Candidates that fail only
  the cap are not thrown away: each is judged by the power it gives UNDER the
  cap and taken to the widest swing that holds it. If nothing in the whole
  grid fits, you get a specific "no points within THD cap" message advising you
  to raise the limit, not the generic no-solution error.
- **The card of the tube** is kept without a field of its own. Beside Pa max
  (the field of the panel) a stage is not offered whose **screen** dissipates
  more than the Pg2 max of the card, or whose **anode** rests above
  its Ua max. Pa and Pg2 are held both at rest and averaged over the signal: a
  pair in class AB rests cool and works hot. When nobody has read the screen
  current — no Ig2 in the scan and no model — the run says that its limit was
  held by nobody. The limits are those of the tube analysed; a card that gives
  none of them limits nothing. A pentode scanned with its screen on the anode
  has its screen where its anode rests. When nothing else stands in the way,
  the message names the limit of the card: no field of the panel loosens it —
  lower Ub or Ug2.
- **Min class A power** (PP only) — `P_A = Iq² × Ra_aa / 2` (`Iq` — the rest
  current of one tube), the power at which the off-going tube reaches cutoff.
  A real tube lets go a little later, so the table of candidates shows the
  figure as "≥". Modes: **Off**, **Absolute** (watts), **% of Pout**. Use it
  to keep a design honestly class A up to some level.
- **Top candidates...** — opens the ranked table of the best points, so you can
  apply a runner-up instead of the single best.

---

## Understanding the Plots

### Left Plot: THD & Pout vs Amplitude

X-axis: signal half-swing (V) — how far Ug1 swings from the bias point.

- **HD2%** (red) — second harmonic distortion. Dominant in single-ended stages.
- **HD3%** (teal) — third harmonic distortion.
- **THD%** (yellow, thick) — total harmonic distortion: the root of
  the sum of squares of the harmonics the method gives (HD2 and HD3 for
  5-point, up to HD9 for Chebyshev and DFT).
- **Pout** (purple, dashed, right Y-axis) — output power in mW.

Grey dotted vertical line = your current Swing setting (if non-zero).
Gray horizontal dashed line = 1% THD reference level.
Of a push-pull pair a second dotted line, named in the legend, stands at the
swing from which one of its tubes takes more than the Pa max of its card, and a
third one at that from which its screen takes more than Pg2 max: in
class AB a tube is hotter at work than at rest. A limit that is passed at rest
already is named in the legend all the same.

With **Show HD4/HD5** a harmonic is drawn where the method read it: a polynomial
gives no more of them than the levels inside the swing allow, and its curve has a
gap there; the 5-point method gives none, and the legend says so.

**How to read:** Follow the yellow THD curve — as amplitude increases,
distortion grows. Find the power level at your acceptable THD limit.

### Right Plot: Distortion vs Ra

X-axis: load resistance Ra (kΩ).

Same color coding as the left plot. Shows how distortion and power change
when you vary the load resistance at fixed bias and amplitude.

Grey dotted vertical line = your current Ra setting.

**How to read:** The THD minimum shows the optimal Ra. Higher Ra → more gain
but possibly more distortion. Lower Ra → more power but earlier clipping.

The plot is drawn for the single-ended stages. A push-pull pair and a
cathode follower are not swept over the anode load of one tube: their
plot stays empty and says so (the load of a pair, Raa, is swept by the
Optimizer; a follower works on Rk and Rl). With several sources ticked,
the legend, the readout under the cursor and the marks of the extrema
name the source by its label («Measurements», «Koren»).

---

## Understanding the Results Panel

```
Q-point: Ua=189V  Ia=3.2mA  Ug1=-2.0V
HD2=1.8%  HD3=0.3%  THD=1.8%  Pout=42mW
IMD (SMPTE: 60 Hz + 7000 Hz, 4:1; peak drive ±1.0 V; the two tones solved on the tube model): IMD2=5.76%  IMD3=1.15%
Headroom: ±1.8V (neg: cutoff, pos: grid current)
Gain=38.2 (31.6 dB)  Zout=43.5 kΩ  [numerical] [S/R/K ✓]
Tube at rest: S=1.62 mA/V, Ri=61.8 kΩ; measured S/R/K at Ua=190 V, Ug1=−2 V: S=1.58 mA/V, Ri=63.1 kΩ
Rk=625Ω (auto-bias)  Pa=0.6W / 12.5W max
```

| Line | Meaning |
|------|---------|
| **Q-point** | The rest point of the stage: anode voltage, current and grid bias with no signal. Every method reports the same one |
| **Under signal** | Mean anode current and voltage while the signal lasts. A curved characteristic rectifies, so the mean current leaves the rest current; it is what the supply and a cathode resistor see — and, behind a transformer, where the load line goes: the winding holds no direct voltage, and the stage swings around the point of its mean current. Shown when it differs from the rest current by 0.5 % or more |
| **In the load Rl** | Cathode follower with an external load: the part of Pout (and of P1) that Rl receives; the figures above it are the power in Rk ∥ Rl |
| **HD2/HD3/THD** | Harmonic distortion at the current swing |
| **Pout** | Output power in milliwatts |
| **IMD** | SMPTE two-tone intermodulation (60 Hz + 7 kHz, 4:1) at the swing of the harmonics above: how deep the low tone modulates the high one. For a stage with a second harmonic alone it is 3.2 times HD2. With a model the two tones are solved on the stage; on measured curves they pass through the curve of the measured levels inside the swing. Without figures the line says why (fewer than four levels inside the swing, no harmonic figures, a pair) |
| **NFB** (two lines, with feedback on) | First: gain, Zout and DF with the loop closed — small-signal figures of this one stage. Second: THD of the closed loop solved at the same output, the THD without feedback beside it, the drive the loop takes and its depth at this swing (shallower than the depth asked for when the tube is driven hard). Without a figure the line says why |
| **Not computed for this source** | A single-ended stage with a screen tap, a cathode winding or a screen resistor, the measured curves and a fitted model both ticked: the windings act through the model, so the model has the figures and the measured curves say why they have none |
| **Swing limited** | Requested Swing exceeded measured range, analysis used the clamped value |
| **Insufficient signal** | The 5-point result delivers less than a ten-thousandth of what the tube dissipates at rest (a milliwatt for a ten-watt tube): the THD line is suppressed. A voltage amplifier at its working drive is not marked — its fraction of a milliwatt is a normal signal for its stage |
| **Headroom** | Max symmetric signal swing before clipping |
| **Gain** | Voltage amplification factor (absolute and dB) |
| **Zout** | Output impedance of the stage (kΩ), as the external load sees it: behind a transformer — the resistance of the tube, with a resistor in the anode — of the tube beside that resistor |
| **DF** | Damping factor: the external load over Zout. It says how firmly the stage holds a loudspeaker: a triode gives 2–5, a pentode without feedback a few hundredths. N/A where no external load is entered (a resistor in the anode, a follower without Rl) |
| **[numerical]**, **[model]** or **[srk]** | What Gain/Zout was computed from: the slopes of the measured curves, the fitted model, or — where neither gives them — S/R/K measured at this point |
| **[S/R/K ✓]** or **[S/R/K ⚠ 45%]** | S and R measured on this tube at this point agree with the computed ones, or differ by more than 20 % |
| **Tube at rest** | S and the internal resistance the stage is computed with, beside the ones measured there. Shown when S/R/K were measured on this tube, in this connection and at this point |
| **The screen is on the anode** | Of a pentode scanned as a triode: the current of the screen runs through the load too, so many per cent on top of the anode's. The figures of the stage count both; Ia and Pa are of the anode alone, for its own limit |
| **Rk** | Cathode resistor for auto-bias (Ω). Formula: Rk = \|Ug1\| / Ik × 1000. For pentodes Ik = Ia + Ig2 (screen current included). |
| **Pa** | Anode dissipation at Q-point and averaged over the signal vs maximum rated; **Pg2** — the same of the screen (of a pair — of the hotter of its tubes) |
| **Class** | By the share of the cycle the tube is cut off for: none — A, a part — AB, half of it — B |
| **Pdc, η** | DC input of the stage (anode plus screen) and efficiency, Pout / Pdc. An efficiency above 100 % is not shown: no stage delivers more than it draws, so the line keeps Pdc and says that the output power came out above it — the operating point lies outside what the data cover. Check the Ug2 level of the calculation (a level far below the tube's working one leaves the tube cut off), the bias and the swing |

### Color Coding

- **Green** — within safe / good range
- **Yellow** — approaching limits
- **Red** — exceeding limits or high distortion

---

## Tips

- **Pentodes:** If the tube has multiple Ug2 values in the scan,
  select the desired Ug2 in the **calc:** list of the Ug2 row of the
  main Plot Options.
  The Amplifier tab respects this filter.

- **Checking the gain:** Gain and Zout come from the slopes of the curves (or
  from the fitted model). To check them, measure S, R and K where the stage
  rests: set the S/R/K zone around the **Q-point** of the results panel, at the
  screen voltage of the stage, and press the S, R, K button on the Measure tab,
  or tick **Measure** before the scan. The measured values then stand beside
  the computed ones. Measured farther than 15 V on the anode or 1 V on the grid
  from the Q-point they are of another point and are not shown.

- **Wide scan:** For meaningful headroom analysis, scan a wide Ug1 range
  (from cutoff to near 0V). Narrow scans limit the available headroom data.

- **Copy results:** The results text can be selected with the mouse and
  copied (Ctrl+C) for pasting into reports or notes.

- **Export PDF:** The `Export PDF` button in the Results section writes
  the analysis as an A4 report: the results text as shown, the actual
  analysis parameters (circuit, Ub, the load of the circuit, bias, HD
  method, data series), a harmonic-spectrum bar chart and the
  THD/Ra/Pareto plots at print resolution. The title and the Lamp ID
  are those of the series that was analysed — a measurement shown from
  Compare is reported as itself, not as the tube picked for the next
  scan. A section dialog picks what goes in; the document language
  follows `config/app.json:report_language`.

- **Verify in LTspice:** The `Verify in LTspice` button simulates the
  analyzed circuit in LTspice batch mode (1 kHz sine at the analysis
  drive) and shows an "Engine vs LTspice" table with the basis of each
  column labelled. A screen tap and a cathode winding are real windings
  on the simulated transformer, winding resistance included, so the
  comparison is an independent computation of the same stage; if the
  engine could not apply the windings (no tube model, or the 5-point
  method on a pair), its column is labelled "without the windings".
  The fitter combo next to the button
  picks the simulated model: `Auto (as analyzed)` uses the analysis
  source (its loaded model, or a Koren fit for measurements); an
  explicit Koren/Dempwolf/Reefman choice always runs a fresh fit of that
  type — for pentodes Dempwolf or Reefman usually fit better than Koren,
  for triodes Dempwolf is the closest to the points.
  Optional check-boxes add a 25/50/75/100% drive sweep and a two-tone
  SMPTE IMD run. Requires
  LTspice (path override: `config/app.json:ltspice_exe`); working files
  stay in `ltspice_verify_dir` (default: system temp) for manual
  re-runs — the netlists are relocatable. The result becomes the
  `LTspice verification` section of the PDF report once it has run.
  A pair of two different tubes is simulated with a model of each. The
  table belongs to the stage it was run for: change anything of the stage
  or its data, and it is taken off — run the verification again.

- **Triode-connected pentodes:** Set Ug2 mode to "Track Ua" on the Measure tab.
  The load of such a stage carries the current of the screen beside that of
  the anode — a tenth to a quarter more. Power, distortion, gain and output
  impedance count both; Pa and the marks on the curves are those of the anode,
  and the results name the current of the load.

- **Pentode output stages:** Always use **SE Transformer** (not plain Single-Ended)
  for pentode output stages. With a resistive load line, the Q-point is forced into
  the knee region and Pout is severely underestimated. The transformer mode places
  the Q-point near Ua = Ub (correct for real amplifiers) and allows signal swing
  beyond the supply voltage.

- **Rk for pentodes:** The auto-bias resistor Rk accounts for screen current (Ig2)
  in pentode mode: Rk = |Ug1| / (Ia + Ig2). This is lower than Rk computed from
  plate current alone.

---

## Troubleshooting

| Message | Cause | Fix |
|---------|-------|-----|
| "No data" | No measurement points | Run a scan or load a measurement |
| "Enable Load Line" | Load Line checkbox is off | Check the Load Line checkbox in Plot Options |
| "The load line crosses only N of the measured curves (3 are needed)…" | The load line misses the curves inside the scanned anode voltages. Typical for a transformer stage on measured curves: its signal line runs through the rest point near Ub and above it, where a scan that ends at Ub has nothing | Fit a model (it follows the line beyond the scan) or scan to a higher Ua; otherwise check Ub and the load |
| "The rest point … lies … V outside the anode voltages its curve was scanned at…", "One of the two tubes rests … V outside…" | Without a fitted model the tube is read off its curves, and they ended before its rest point: the anode of a transformer stage, and of a pair, rests near Ub. The rest current and Pa are read along the slope the curve ends with — for a pentode nearly right, for a triode too low: the true Pa may be over its limit | Scan to a higher Ua, if Pa allows, or fit a model; of a pair of two different tubes scan both |
| "Some operating points were left out…" (optimizer) | Their figures cannot be trusted: the circuit did not solve at part of the cycle, the harmonics exceed the fundamental, or a pair is read mostly beyond the scanned anode voltages | Nothing to fix for the points that remain. To get the region that was left out, scan a wider range of Ua or fit a model |
| "These figures are not to be trusted: …" (results panel, in red, above the figures) | The figures below it are not those of a working stage: the circuit did not solve at part of the cycle, the harmonics add up to more than the fundamental, or more than half of the signal of a pair is read where the tubes were not measured. It is the rule the optimizer leaves points out by | Move the operating point back where the tube was measured (bias, swing, Ub), scan a wider range of Ua, or fit a model |
| "N point(s) of the swing and load sweeps are not drawn…" | Those points of the THD-vs-amplitude and HD-vs-Ra plots failed the same rule; a curve drawn through them would show garbage as a trend | Same as above. The points that are drawn are sound |
| "⚠ the panel cannot compute this point" / "⚠ the panel (…) computes this point as …" (optimizer status, after applying a point) | The panel's own analysis of the applied point disagrees with the figures of the list by more than 5 %: the point stands on the edge of what the data allow and the fields rounded it, the stage is a transformer one without a model, or the panel stands on another screen level | Look at the results panel: its figures are the ones that hold. Pick a neighbouring point, or fit a model |
| "A cathode follower read off measured curves…" | On the drive axis of a follower the measured grid levels stand several times farther apart than in the scan: the swing holds fewer than three | Fit a tube model — the follower is then computed at any swing — or widen the swing |
| "Ug1 bias … is too close to the edge of the grid levels the load line crosses…" | The numbers in the message are the levels the load line crosses at the current screen level, not the whole scan: a steep line or a low Ub misses the hot curves | Move the bias toward the middle of those levels, or change the load or Ub so that the line crosses more curves |
| "Target "Min THD" with no minimum power…" (optimizer) | The least distortion is always at the smallest signal: with no power asked for, the optimum is a stage of milliwatts | Set **Pout min** to the power you need, or take the **Balanced** target |
| A field is greyed out | It does not act on the stage analysed: **Ra** for a push-pull pair and a cathode follower (they have Raa, Rk and Rl of their own), the screen settings for a triode. The tooltip of the field says which | Nothing to fix |
| "The optimizer result was dropped…", "The optimizer run was stopped…" | The circuit, the analysed series, its source, the HD method, a limit or the data changed after the run, or while it went on: its points were found for another request | Run the optimizer again |
| "The Ug2 range holds none of the screen levels…" (optimizer) | A run on a model was given a screen range with no measured level in it | Widen the Ug2 range to take in a measured screen level |
| "Swing limited by available data" | Requested manual Swing is outside measured Ug1 range | Use wider scan range or accept clamped swing |
| "Measured Ug1 curves inside the swing: N…" | The swing holds two or three of the measured curves: the harmonics are read off the smooth curve drawn between them, and THD is an estimate | Widen the swing, scan with a finer Ug1 step, or fit a model |
| "Insufficient signal for reliable THD" | The signal is negligible against the stage itself (5-point method): near cutoff, or a swing far too small for this tube | Move bias from cutoff, increase data range/swing headroom |
| "The measured curves on one side of the rest point do not reach its anode voltage…" | The transconductance is read off the grid levels around the rest point, at its anode voltage. A scan stops at the dissipation limit, so the hot curves may end below the rest point of a stage — typically a transformer stage, which rests near Ub: the slope is then continued from the colder levels | The gain shown is an estimate. Fit a tube model, or scan with a higher dissipation limit |
| "Gain: N/A" | The curves do not give the slopes at the rest point, there is no model, and no S/R/K were measured there | Scan more grid levels around the bias, fit a model, or measure S/R/K at the rest point |
| "The second tube of the pair is not chosen" | **Matched pair** is off, and no second measurement is chosen in **Tube B** — or the one chosen was taken off the plots or made the **Source** | Choose the second tube, or enable **Matched pair** |
| "The tubes of the pair are of two types…" | The measurement chosen in **Tube B** is of another type of tube. The figures are of the pair as chosen | Check **Tube B**: it may not be the measurement you meant |
| "The two tubes were measured with their screens fed differently…" | Tube B was measured at another screen voltage than the one the pair is computed at: there are no curves of it at the supply both screens share | Choose a screen level both were measured at (**calc:** of the Ug2 row), or measure one of the tubes again |
| "The LTspice check was taken off…" | The stage or its data are not those the check was run for | Run the verification again |
| A plot of the stage is empty | The text on the plot says why: no figures at this point, every swing or load left out, too few measured levels for the method | What the text says |
