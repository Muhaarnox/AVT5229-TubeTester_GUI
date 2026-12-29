# Calibration — User Guide

Practical guide to calibrating the LM19 with the **Calibration** tab.
For the full UI reference see `FEATURES.md` → *Calibration*; for the file
format see `CONFIG_REFERENCE.md` → `config/calibration.json`.

Software calibration corrects systematic errors of the device's
measurement (READ) and command (SET) paths. Each channel has independent
gain/offset coefficients (`corrected = raw × gain + offset`) stored in
`config/calibration.json`. You only ever calibrate READ — the SET
correction is derived from it automatically by the wizard.

---

## What you need

- **Voltage channels** (Ua, Ug1, Ug2, Uh, Ih): a multimeter connected to
  the channel output, as instructed by the wizard's prep page. Enter your
  meter's accuracy as **Meter ±%** — it is saved with the quality data.
  **No tube in the socket**: the high points are 250 V for Ua and Ug2,
  12 V for Uh and 2 A for Ih — about twice the heater of most tubes.
- **Current channels** (Ia low, Ia high, Ig2): a load resistor; the
  reference current is the voltage across it divided by the resistor
  value. The prep page recommends a resistor for the channel (value window
  and power rating) and you enter what you connected — value and rating
  (the tab offers both as entered last in this session; before that both
  are a dash, so that no figure of ours is left standing for yours; if you
  do not know the rating, enter the least it may be).
  The two points
  are chosen in current for *your* resistor: Ia low 5…13 mA, Ia high
  20 mA up to what the resistor allows (at most 150 mA), Ig2 10…20 mA;
  the source voltages are U = I × R. Recommended: 6–22 kΩ ≥ 5 W for Ia
  low, 2–10 kΩ ≥ 25 W for Ia high, 3–14 kΩ ≥ 10 W for Ig2; **one resistor
  for everything: 6.8–10 kΩ rated ≥ 25 W** (6.8 kΩ / 50 W is a good
  choice: Ia low 5 / 13 mA, Ia high 20 / 43 mA, Ig2 10 / 20 mA). A 10 kΩ
  resistor serves Ia low and Ig2, the 200 mA range wants a lower value or
  a stronger housing (10 kΩ / 10 W gives only 20 / 22 mA there, which the
  page refuses as too close for a fit; 10 kΩ / 25 W gives 20 / 29 mA,
  2 kΩ / 50 W 20 / 112 mA). The page shows the points, voltages and power
  as you type and refuses a load whose two points are closer than 5 mA.
  Enter the real rating: the hot point is kept within half of it, because
  a resistor near its rating drifts between the two points and the drift
  reads as a gain error — measure the actual value with an ohmmeter and
  enter that. Half the rating is not a guarantee: a 6.61 kΩ / 50 W part
  at its 44 mA point (12.7 W, a quarter of the rating) moved 1.3 % in ten
  minutes and 0.4 % in the first 30 s, while a reading taken 2–4 s after
  the voltage settled repeated to 0.1 % between runs — so **take the hot
  point as soon as the voltage has settled**, do not let it sit; a value
  that creeps while you watch is the resistor warming, not the tester.
  An aluminium-housed resistor carries its rating only on a heat sink;
  in free air its datasheet allows a fraction of it (a common 50 W type:
  20 W).
  **No tube in the socket, heater off** — the wizard sets Ug1 = 0 V for
  the current measurements. The voltage across the resistor is taken
  either from the tester's own calibrated Ua (Ug2 for Ig2) — the default
  once that channel has been calibrated — or from an external voltmeter
  you read yourself; so with Ua and Ug2 calibrated, the current channels
  need no voltmeter at all.
- A connected, powered device (the wizard refuses to start without an
  open COM port, and while another subsystem — scan, health, preheat —
  is using the hardware).

## Running the wizard

1. In the **Coefficients** table select the channel row and click
   **Wizard**. The high-voltage outputs are reset first, whatever the
   Manual tab left on them (the heater only when it is the one to be
   calibrated); if the tester does not confirm it, the wizard does not
   open. The **preparation** page says what the outputs have been reset
   to: let the voltage fall, then connect the leads.
2. **Low point** — the device sets a value near the low end of the
   channel range; enter the meter reading. For current channels the
   voltage across the load resistor is either filled in by the tester
   (reference "tester's calibrated Ua/Ug2", averaged over the same
   samples as the current) or typed from your voltmeter (reference
   "external voltmeter"); the reference current is shown next to it. The
   measurement is an N-point average (N configurable, 1–100) with a live
   device reading shown at ~1 Hz.
3. **High point** — same near the high end of the range.
4. **Result page** — the READ correction is computed from your meter
   readings; the SET correction is **auto-derived** from READ plus the
   observed device transfer, marked "auto" in the UI. Quality metrics
   (point spread, residuals, meter accuracy) are shown and saved for
   both.
5. Back in the tab, click **Save** — the wizard only updates the
   in-memory coefficients; nothing is written to
   `config/calibration.json` until you save (the app warns about unsaved
   changes, and **Discard** reverts them).

Notes:

- **The voltage belongs to the page that measures it.** It comes on with
  **Next**; **Back** (on Windows the arrow in the title bar) sets the
  voltage of the page you come back to; the preparation and the result
  page have the outputs reset. To change the wiring or the resistor go back
  to the preparation and let the voltage fall before you touch the leads.
- **What a page says of the outputs is what the tester has confirmed.** It
  drops a command with a spoiled byte without a word, so after every
  command the wizard asks what it holds and sends it once more if need be.
  An answer that says otherwise is asked for twice: a digit may be lost on
  the way back as well. A reset that did not get through is told in a
  dialog and stays named on the page: **do not touch the leads then**.
- **What is not as the page put it goes to rest.** The voltage of a point is
  asked for every second while its page is open, also during a measurement.
  If the protection of the tester took it off, if it was changed at the
  tester, or if a command did not get through, the wizard resets its
  outputs, says what happened and closes the point. On the page of a
  voltage go one page back and press **Next** again; for a current press
  **Apply**.
- **After a trip find the cause first.** The tester keeps the error of an
  overcurrent until you **turn its knob** (an overheat goes by itself once
  it has cooled), and until then the protection of the anode does not trip
  a second time: the wizard puts no voltage on before the error is gone.
  Then try a lower voltage.
- **Enter presses only the button it is on.** In a field it ends the typing;
  in the field of the source voltage (current channels) it puts the typed
  voltage on the load, as **Apply** does. While a typed voltage is not set,
  the page names the one that is, and **Measure** and **Next** are greyed
  out. More than the resistor is rated for, or than the tester gives
  (200 mA from Ua, 40 mA from Ug2), is marked ⚠ before it is set.
- **Measure waits until the reading stands still**, then averages. An anode
  needs half a second, the grid let go from −24 V about 4 s to −2 V, a
  heater up to 15 s to 12 V. Ten readings are looked at even when you
  average fewer (about 2.5 s for an output at rest). One far off the others
  is left out of the mean — a pulse picked up by the leads, a digit lost in
  an answer — and **N** then shows how many were averaged; the same goes for
  the tester's own reference and for the range stitch. When the last one is
  far off, the wizard reads on: the output may have gone to another level,
  the one your meter shows by now. A reading that still
  moves after half a minute, or with more than a fifth of wild ones, is
  taken and marked ⚠, on its page and with the fit: check the load and the
  leads (the stitch is refused then).
- The reading of the meter can be typed as soon as **Measure** is pressed:
  the keys go to its field. Read the meter when its figures have stopped.
- A measurement belongs to the voltage and the resistor it was taken at:
  another voltage, or another resistor on the preparation page, drops it
  and the meter reading with it. A slip in the meter reading alone is
  corrected with **Back** — nothing has to be measured again.
- A point without a meter reading is not left: the page asks for it.
- Voltages of your own must leave the two points at least 4 mA apart (the
  computed ones are 5 mA or more): nearer, a small error of a reading
  becomes a large one of the correction, and the result page refuses them.
- The resistor is entered **in ohms**: 8.2 kΩ is 8200.
- **A correction that moves either of the two points by more than 6 % is
  marked ⚠** on the result page, READ and SET alike (a step or two of the
  reading never are). It may be true, but before you apply it check what it
  rests on: the range and the units of the meter, the figures typed, the
  leads, and for a current the value entered for the resistor — 10 kΩ
  entered with 9.1 kΩ in the socket, and every current after that reads 9 %
  low.
- **Cancel**, Esc or the cross work at any moment, also while the wizard
  is measuring: the outputs are reset and nothing is commanded after that.
- The range stitch (Ia high) sets its voltages itself, up to the band of the
  ranges and down into it by five volts at a time; they stand on the
  load while it runs and at no other time.
- The wizard commands its test points **uncalibrated on purpose** — it
  characterizes the raw device transfer. Re-running it after a previous
  calibration is fine.
- Ia has two hardware ranges (20 mA / 200 mA) calibrated independently.
  The device reports the range of every reading and the application
  applies the matching coefficients; the wizard refuses a measurement
  whose samples did not come from the range being calibrated — change
  the source voltage or the resistor and measure again.
- The current pages run with Ug1 = 0 V: at the usual −24 V the grid
  charge pump biases the current readings through the bench leads by a
  lead-dependent 0.1–0.4 mA, at 0 V it is quiet. Keep the cathode lead
  short and next to the anode lead. Ug1 returns to −24 V when the wizard
  closes.
- When calibrating one heater channel (Uh or Ih) the other heater
  setpoint is zeroed for the duration of the measurement, and both are
  safely reset when the wizard closes.
- On Finish or Cancel the wizard resets every channel it touched to a
  safe state; if that reset fails you get an explicit error dialog — do
  not walk away from the device until you see the wizard close cleanly.

## Verifying the result

- **Test buttons** (Manual Edit section): enter a test value and compare
  **Set** (calibrated) vs **Set raw** (uncalibrated) against your meter.
- **Manual tab**: command e.g. Ua = 250 V — the meter should read
  250 ± 1 V.
- **Scan check**: scan the same tube before and after calibration with
  identical settings — the curves should differ by less than the channel
  tolerances.
- **Ia range step**: calibrate Ia low first, then Ia high — its wizard
  ends with the **range stitch**, which reads one current inside the
  switch-over band on both ranges and ties the 200 mA offset to the 20 mA
  calibration there, whatever the resistor does. To check, with the
  calibration resistor still connected raise the source voltage in the
  Manual tab from 0.014 × R to 0.018 × R volts (10 kΩ: 140 → 180 V) and
  watch Ia in the Calibration tab's live table, which names the range of
  each reading: the values just before and just after the range switch
  should agree within ~0.05 mA at the switch-down on firmware 1.16.Y.12
  (the reference tester measured −0.001 / +0.039 mA on a 9.84 kΩ load)
  and within ~0.15 mA with firmware before 1.16.Y.12, which reported the
  200 mA range in 0.1 mA steps. What remains is the 20 mA range
  compressing on its last steps before the switch-up (−0.1 mA at 14 mA,
  −0.27 at 16.8): the compressed reading delays the switch, so the last
  20 mA-range value can sit up to ~0.25 mA low when the voltage step
  leaves it at 16.7–16.8 mA (6.61 kΩ load, 2 V steps: +0.24 mA at the
  switch-up, −0.02 at the switch-down). The stitch cannot remove it —
  it is a shape of the 20 mA range above the stitch current, not an
  offset. A low-value resistor for Ia high (2 kΩ,
  ≥ 50 W) widens its fit to 20 / 112 mA and pins the gain of the range at
  high currents; the seam stays with the stitch.
- **Ig2 linearity**: what the two points correct on the reference tester —
  the raw channel reads about 1.3 % low at 20 mA against 10 mA; after
  the fit it holds ±0.03 mA from 10 to 20 mA, with about 0.1 mA left
  below 10 mA (the tester's own Ug2 reading, with its 1 V resolution,
  cannot resolve that part — a voltmeter can). The channel is quiet
  (frame-to-frame spread under 0.01 mA) and the 20 mA point loads a
  6.6 kΩ resistor with only 2.6 W, so it does not drift while you read.

## How the corrections are applied

- **READ** corrections apply to every measurement everywhere (scan, SRK,
  health, manual readings, live panels).
- **SET** corrections pre-correct every working-point command (scan,
  SRK, health, manual tab, preheat). When non-zero SET coefficients are
  loaded, the log records one INFO line at startup saying so.
- Shutdown and zeroing commands are **always raw** by design — a
  calibrated "zero" could command a non-zero voltage.

## Limitations

- Two-point calibration is linear: residual device nonlinearity near the
  extremes of a range is not corrected. Measured on the reference tester:
  the 20 mA range reads progressively low above ~15 mA (−0.1 … −0.2 mA
  at 16.5 mA, where firmware 1.16.Y.11 switches to the 200 mA range;
  −0.4 mA at 18.7 under the earlier threshold), so a step of a tenth or
  two of a mA can remain at the range switch-over.
- Using the tester's own Ua/Ug2 as the reference ties the current
  calibration to that channel: its voltmeter calibration (and the divider
  it reads through) must be trusted. The ADC reference is shared with the
  current channels, so a common drift cancels; what remains is the
  divider's temperature coefficient (~0.1–0.2 % over warm-up) — calibrate
  Ua/Ug2 on a warmed-up tester.
- `*_set` rows in the Coefficients table are read-only — SET is always
  derived from READ by the wizard, never edited directly.
- **Reset** / **Reset All** return channels to identity
  (gain = 1, offset = 0); remember to **Save**.

How a setpoint is corrected on its way out and its reading on its way back
is described in `FEATURES.md`, "Calibration".
