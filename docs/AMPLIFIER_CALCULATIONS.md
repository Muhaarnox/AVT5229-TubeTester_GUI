# Amplifier Calculations Reference

How LM19 computes amplifier parameters — formulas, methods, and code mapping.

---

## Units Convention

All internal calculations use:
- **Voltage:** V (Volts)
- **Current:** mA (milliamperes)
- **Resistance:** kΩ (kilohms)
- **Power:** mW (milliwatts); displayed as W where > 1000 mW
- **Distortion:** % (percent of fundamental)

Key conversion: `V × mA = mW` (no factor needed).

---

## 1. Load Lines

The load line defines the relationship between anode voltage and current
for a given circuit topology.

### SE Resistive

```
Ia = (Ub − Ua) / Ra
```

- `Ub` — supply voltage (V)
- `Ua` — anode voltage (V)
- `Ra` — load resistance (kΩ)

Code: `ResistiveLoadLine.ia_at_ua()` in `amplifier/loadlines.py`

### SE Transformer

Two load lines: DC (through winding resistance) and AC (through reflected load).

```
DC:  Ia = (Ub − Ua) / Ra_dc        (Q-point lies on this line)
AC:  Ia = Ia_q − (Ua − Ua_q) / Ra_ac   (signal swings along this line)
```

- `Ra_dc` — primary winding DC resistance (kΩ), typically 0.02–0.5 kΩ
- `Ra_ac` — reflected impedance (kΩ) = `n² × Rload`
- `Ua_q, Ia_q` — quiescent operating point

On measured curves the rest point of a bias that stands on a measured
grid level is read off that curve; of a bias between two levels — off
the curves of both, the two crossings with the DC line joined by a
straight line in the grid voltage. The curve of the nearer level alone
is the rest point of another bias.

A stage whose load line crosses fewer than three curves has nothing to
work figures out of; it names that as the reason, and for measured
curves says how many were crossed and how far the scan went. The usual
case is this stage on curves that end at the supply voltage: the signal
line runs through the rest point and above it.

Code: `TransformerLoadLine` in `amplifier/loadlines.py`

### Cathode Follower

The load sits in the cathode. In the tube's own coordinates (`Ua` —
anode to cathode) the stage has a DC path and a signal path, like a
transformer stage:

```
DC:  Ia = (Ub − Ua) / Rk                      (rest point lies on this line)
AC:  Ia = Ia_q − (Ua − Ua_q) / (Rk ∥ Rl)      (signal swings along this line)
```

- `Rk` — cathode resistor (kΩ): carries the rest current
- `Rl` — external load (kΩ), fed through a capacitor: loads the signal
  only; 0 = none, the signal then sees `Rk` alone

The whole output comes back to the grid — the follower is the limit of
the winding model of the next section, β = 1:

```
Ugk = Udrive − (Uk − Uk_q)         Uk = Ub − Ua   (cathode against ground)
```

- **Bias `Ug1` is the grid-to-cathode voltage at rest.** The cathode
  itself stands at `Ia_q·Rk` above ground (tens of volts), and the grid
  a bias below it; the results give both against ground.
- **The swing is the drive against ground** — what the preceding stage
  has to deliver. The grid-to-cathode swing is the small remainder,
  `(1 − gain)` of it.
- The screen of a pentode follower is taken as held on the cathode
  (κ = 0), the way the tube was measured.
- Measured grid levels are grid-to-cathode voltages: on the drive axis
  they stand `1/(1 − gain)` times further apart (ten times for a gain
  of 0.9). The methods that read measured curves therefore need a large
  swing to have enough levels inside it; with a fitted model there is no
  such limit.
- The rest point is found for every bias anew (it moves along the `Rk`
  line): the bias sweep and the optimizer rebuild the stage per bias.

Code: `CathodeFollowerLoadLine` in `amplifier/loadlines.py`;
`FOLLOWER_COUPLING`, `follower_rest_voltage` in
`amplifier/stage_params.py`

### Push-Pull

Center-tapped transformer, each tube sees 1/4 of anode-to-anode impedance:

```
Ra_per_tube = Ra_aa / 4
Ia = (Ub − Ua) / Ra_per_tube
```

Code: `PushPullLoadLine` in `amplifier/loadlines.py`

### Windings of the output transformer (screen tap, cathode winding)

In a stage with an output transformer (SE transformer, push-pull) the
screen and the cathode can be tied to windings of that transformer: the
screen to a tap of the primary or to a winding of its own (ultralinear),
the cathode to a cathode feedback winding (QUAD II, unity-coupled
McIntosh). One model covers all of them. Two fractions describe a stage,
both as turns relative to the **anode** winding:

```
x = screen winding  / anode winding    (negative: the winding reversed)
Γ = cathode winding / anode winding    (≥ 0)
```

The analysis works in the tube's own coordinates — every voltage against
the cathode, the way the curves were measured. With `d = Ua − Ub` (the
anode-to-cathode voltage minus the supply voltage) the windings add:

```
β = Γ / (1 + Γ)           Ug1k   = U_drive + β·d
κ = (x + Γ) / (1 + Γ)     Ug2k   = Ug2 + κ·d
                          I_load = Ia + κ·Ig2
R_tube = Ra · (1 + Γ)²    R_dc   = Ra_dc · (1 + Γ)
```

- `β` — share of the anode-to-cathode swing that reaches the grid: the
  depth of the local feedback (the cathode winding as a fraction of the
  anode-plus-cathode winding).
- `κ` — the same share for the screen. The same fraction of the screen
  current flows through the windings and reaches the load.
- `R_tube` — the load the tube sees. `Ra` (`Ra_aa` in push-pull) stays
  what the transformer is specified with: the impedance of the anode
  winding.
- `U_drive` — grid voltage against **ground**: what the previous stage has
  to deliver. The grid-to-cathode voltage is smaller by the cathode swing
  `β·|d|`.
- The windings carry no voltage where the anode sits at its supply, so
  the rest point does not depend on `x` and `Γ` (apart from the DC drop
  of the windings), and the screen idles at its own supply `Ug2`.

The circuit equation, the spectrum and the output power use `I_load`;
anode dissipation, quiescent current and plotted points use `Ia`.

Known circuits as points of the model:

| Circuit | x | Γ | β | κ |
|---|---:|---:|---:|---:|
| Pentode | 0 | 0 | 0 | 0 |
| Ultralinear 43 % | 0.43 | 0 | 0 | 0.43 |
| Triode connection | 1 | 0 | 0 | 1 |
| Cathode winding, screen on its supply (QUAD II, 1:9) | 0 | 1/9 | 0.100 | 0.100 |
| Cathode winding + ultralinear | 0.33 | 0.1 | 0.091 | 0.391 |
| "Super pentode" | −0.33 | 0.1 | 0.091 | −0.209 |
| Unity coupled (McIntosh) | −1 | 1 | 0.500 | 0 |

Small-signal check (linear valve with transconductance `S`, internal
resistance `Ri`, `μ = S·Ri`, screen `m` times weaker than the grid, no
screen current in the load):

```
K    = S·R / (1 + S·R·(1/μ + κ/m + β))
Rout = Ri / (1 + μ·(κ/m + β))
```

**Printed forms.** Transformer makers state a cathode winding in three
ways; the panel accepts all of them and converts to `Γ` and to the
impedance of the anode winding `Ra` (`lm19/amplifier/winding_forms.py`):

| Printed | Γ | Load printed next to it |
|---|---|---|
| p % of the anode turns | p / 100 | Ra |
| Zk ohms (Zkk, cathode to cathode, for a pair) | √(Zk / Ra) | Ra |
| b % of the whole winding | b / (100 − b) | Ra·(1 + Γ)² — the whole winding |

Impedances of windings on one core go as the square of their turns, so
the same winding is `Zk = Γ²·Ra` ohms, and the whole anode-plus-cathode
winding is `Ra·(1 + Γ)²` — the load the tube works into. A load the
program computes (an optimizer point, a load sweep) is written back with
the turns kept: in ohms the figure of the winding moves with the load.

**Referred to the anode winding.** The stage is solved in the tube's own
coordinates; gain and resistances are handed out the way the load is
specified — against the anode winding, per volt of drive:

```
gm' = gm·(1 + Γ)      ra' = ra / (1 + Γ)²      μ' = μ / (1 + Γ)
K   = μ'·Ra / (ra' + Ra)                       Zout = ra' ∥ Ra
```

with `gm`, `ra`, `μ` of the stage model (local feedback included). SRK is
a measurement of the tube alone and is compared with the bare model at
the voltages its electrodes have at the rest point of the stage.

**Where the stage is searched.** The intersections of a model stage are
taken at the grid-to-CATHODE levels the tube was measured at; with a
cathode winding the drive voltage of such a point lies higher by the
cathode swing and is found first (`find_stage_intersections`). A point
of a stage with windings carries the drive voltage as `ug1`, the
grid-to-cathode voltage as `ugk`, the screen-to-cathode voltage as
`ug2k` and the load current as `il`. The search runs up to the supply
voltage even when the scan stopped below it (`model_ua_ceiling`): the
rest point of a transformer stage sits at the supply.

**Who sees the windings.** They act through a tube model of a matched
pair. Without one the request is dropped as a whole (warning
`coupling_needs_model`); the 5-point method on a pair works on the
measured composite and gets the load line without the windings (warning
`ul_tap_ignored_by_method`). The amplitude sweep of a pair runs on the
stage model whenever the panel numbers do. When the screen swings beyond
the screen voltages the tube was measured at, the result carries
`screen_outside_measured`: the model extrapolates there.

**Windings on measured curves.** Measured curves hold every electrode at
a fixed voltage against the cathode, so they stay valid in a stage with
windings exactly as long as the screen does not move against the
cathode: a triode has no screen, and a screen winding equal and opposite
to the cathode winding gives `κ = 0`. One rule decides it for the
analysis and the optimizer (`windings_need_model`; a share `|κ|` below
0.001 counts as zero). The windings then do two things, both applied to
the curves without a model:

```
load of the tube:   Ra·(1 + Γ)²,   Ra_dc·(1 + Γ)           (as above)
drive of a level:   Udrive = Ugk − β·(Ua − Ub)             (single-ended)
                    Udrive = bias + (Ugk − Ugk_rest) + β·v (pair)
```

`Ugk` is the measured Ug1 level of a curve, `(Ua, Ia)` the point where
the line of the stage crosses it. For a pair `v` is the voltage across
half the primary that the joint solution of both tubes gives at that
level (§8, with `R_tube = Ra_aa·(1 + Γ)²/4` as the load of one tube) and
`Ugk_rest` the grid level the tubes rest at. A measured point of such a
stage carries the drive as `ug1` and the level as `ugk`.

The rest point needs the same care. With DC resistance in the cathode
winding the grid at rest sits below the bias by `β·Ra_dc'·Ia`, so the
rest point does not lie on the curve of the bias level: the DC line is
crossed with every curve, the crossings are referred to the drive axis,
and the rest point is read at the bias (`data_rest_point`).

Parameters read off the curves (or SRK) are those of the tube alone. The
stage has its local feedback on top, then the referral to the anode
winding:

```
ra_stage = ra / (1 + β·μ)      μ_stage = μ / (1 + β·μ)      gm unchanged
```

and the slope is read around the grid-to-cathode voltage of the rest
point, not around the bias. Because the measured levels spread out on
the drive axis (for a pair in class A by the factor
`1 + 2·gm·β·R_tube / (1 + 2·R_tube/ri)`), a given swing holds fewer of
them: the polynomial method gives way to 5-point sooner, and a small
swing ends as sparse data.

Code: `windings_need_model` (`stage_params.py`), `_refer_to_drive` (`stage_points.py`),
`data_rest_point` (`rest_point.py`), `stage_composite` (`pair_composite.py`).

Idealizations: the windings are perfectly coupled; the DC resistance of
the windings sets the rest point only, and the drop it causes is shared
by the windings in proportion to their turns (exact for a tap of the
primary and for a cathode winding whose resistance follows its turns;
for a separate screen winding on a supply of its own the screen's DC
shift is overstated by about `x·Ra_dc·Ia`, a few volts); the bias is
fixed and the grid is referred to ground. Not covered: leakage
inductance between the anode and cathode windings (the practical limit
of the circuit in class AB/B), core magnetization in single-ended
stages, self-bias in the cathode circuit.

What the windings do to an EL84, each row driven until the grid just
reaches the cathode (regenerate: `py tools/stage_windings_table.py`;
`P1` — power of the fundamental, `ri` — internal resistance of one
valve with its windings, referred to the anode winding):

EL84 push-pull: Ub = Ug2 = 300 V, Ra_aa = 8 kΩ, bias −11 V, half-primary 100 Ω

| Arrangement | x | Γ | Iq, mA | Drive, ±V | Cathode, ±V | P1, W | THD, % | ri, kΩ |
|---|---|---|---|---|---|---|---|---|
| pentode, screen on its supply | 0.00 | 0.00 | 36.1 | 11.0 | 0.0 | 21.17 | 12.88 | 183.80 |
| screen tap 43 % | 0.43 | 0.00 | 35.3 | 11.0 | 0.0 | 11.17 | 3.22 | 4.21 |
| triode connection | 1.00 | 0.00 | 34.2 | 11.0 | 0.0 | 4.85 | 0.76 | 1.80 |
| cathode winding 10 % | 0.00 | 0.10 | 32.7 | 35.4 | 24.0 | 15.89 | 4.02 | 0.87 |
| cathode winding 10 % + tap 43 % | 0.43 | 0.10 | 31.9 | 31.0 | 19.7 | 9.92 | 1.12 | 0.71 |

EL84 single-ended transformer: Ub = Ug2 = 250 V, Ra = 5.2 kΩ, bias −7.3 V, winding 100 Ω

| Arrangement | x | Γ | Iq, mA | Drive, ±V | Cathode, ±V | P1, W | THD, % | ri, kΩ |
|---|---|---|---|---|---|---|---|---|
| pentode, screen on its supply | 0.00 | 0.00 | 46.8 | 7.3 | 0.0 | 6.67 | 14.71 | 96.35 |
| screen tap 43 % | 0.43 | 0.00 | 45.7 | 7.3 | 0.0 | 2.80 | 1.60 | 3.88 |
| triode connection | 1.00 | 0.00 | 44.2 | 7.3 | 0.0 | 1.01 | 0.38 | 1.67 |
| cathode winding 10 % | 0.00 | 0.10 | 42.1 | 27.7 | 19.9 | 4.43 | 3.26 | 0.81 |
| cathode winding 10 % + tap 43 % | 0.43 | 0.10 | 41.1 | 23.7 | 16.0 | 2.49 | 0.55 | 0.66 |

The cathode winding buys a triode-like internal resistance at most of
the pentode's power; the price is drive voltage (three times the
pentode's for a tenth of the turns) and a cathode that swings tens of
volts against the heater. The idle current falls a little with the
windings because the winding resistance in the cathode acts as bias.

Validation: the model reproduces the calculated tables of its source on
that source's own valve equation (maximum power of eight circuits within
2 %, drive range within 0.1 V), the appendix formulas of Williamson &
Walker exactly, and agrees with an LTspice netlist that has the windings
as real coupled inductors (distortion within 1.2 %, power within 0.05 %
on eleven stages).

Code: `StageCoupling`, `CoupledStageModel`, `wrap_model_for_stage`,
`build_stage_load_line` in `lm19/amplifier/stage_params.py`. Sources:
"Menno van der Veen — Special Coupling Techniques Between the Valves and
the Transformer (book chapter 3)", "Williamson & Walker — Amplifiers and
Superlatives (Wireless World, 1952)", "McIntosh & Gow — Description and
Analysis of a New 50-Watt Amplifier Circuit (Audio Engineering, 1949)" —
see the Sources section.

### A pentode as a triode (screen on the anode)

The current of the screen comes through the load as well, so the load line
is met by `Ia + Ig2` — both were measured at every point of such a scan:

```
I_load = k * Ia,    k = 1 + ΣIg2 / ΣIa     (over the readings of the scan)
```

The share of the screen hardly changes along the curves of a tube (on the
scans of fifteen tubes 6 to 24 % of the anode's current, within a tenth of
itself), so one figure tells the two apart where the anode alone is meant:
its dissipation, its rest current, the marks of the stage on the plot — the
line of the load is drawn there at `I_load / k`. Transconductance and
internal resistance of the stage are those of both currents (`k·S`, `ra/k`).
A model fitted to such a scan describes the anode and is given the same `k`
(`TriodeConnectedTube`). A measured EL84 (`k` = 1.11) at 250 V, −8 V, on
3.5 kΩ rests at 35 mA of the anode and 39 of the load; on the anode alone
the same swing came out with 7 % less power and a tenth more output
impedance.

The subcircuit of such a tube has one pin for both electrodes, and its current
is that of both (`Kg1/k` of a Koren model, `G·k` of a Dempwolf one;
`SpiceFitResult.load_per_anode`). The check in LTspice divides the mean current
of that pin by `k` before it sets it beside the engine's, which is the anode's.

Code: `load_per_anode()`, `CurvesOfATube` in `lm19/amplifier/tube_curves.py`.

### Resistor in series with the screen

The screen of a pentode is seldom on a stiff supply. A dropping resistor
from the anode supply sets its voltage in a voltage amplifier; a stopper
of a few hundred ohms sits in the screen lead of an output stage. The
analysis takes such a resistor `Rg2`, the voltage `Us` it is fed from
(the anode supply unless another is entered) and whether a capacitor
stands across it. In the tube's own coordinates, on top of the windings:

```
Ug2k = Us + κ·d − Rg2·Ig2*
```

**No capacitor.** `Ig2*` is the screen current of the moment: the screen
follows its own current — local feedback through the screen. The
equation is implicit (the screen voltage depends on the current it
causes) and is solved inside the stage model, at every point the model
is read at:

```
e(s) = s − (Us + κ·d) + Rg2·Ig2(Ua, Ug1k, s) = 0
```

`e` rises with `s` by at least a volt per volt, so it has one root
between "the whole current of the unloaded screen dropped" and "nothing
dropped". Arrays are solved by Newton steps from the feed voltage down
(the excess and its slope read in one call of the tube model), with a
bracketed search as the fallback; the solvers of the stage itself keep
their one unknown. On a tube whose currents are linear in the electrode
voltages (`Ia = S·(Ug1k + Ug2k/M) + Uak/Ri`, `Ig2 = σ·Ia`) every slope
of the tube is divided by

```
LOOP = 1 + S·Rg2·σ / M
```

and the gain of a resistance-coupled stage falls by the factor the
handbook gives for an unbypassed screen resistor:

```
B = 1 + Rg2·gm / (m·μt·(1 + RL/rp))      m = Ia/Ig2, μt = triode mu
```

(its example — 6J7, RL 0.25 MΩ, Rg2 1.5 MΩ, gm 850 µmhos, μt 20, m 4 —
gives B ≈ 16.5).

**Capacitor across the resistor.** The resistor then acts on the rest
point alone: the capacitor carries no current at rest, so the stage
rests where it would without it, and under signal the screen keeps the
drop found there:

```
Ug2k = Us + κ·d − Rg2·Ig2(rest)
```

This is the idealization the analysis already applies to the resistance
of the windings: whatever a signal does to the mean currents is not fed
back into the operating point. The capacitor is taken across the
resistor: with a screen tap the screen keeps following its winding,
only the drop is held. A model of such a stage belongs to ONE rest
point — the sweeps that move the rest point (bias, resistive load)
build it anew for every point they visit.

**The settled state.** The numbers above are those of a burst of
signal. Under a signal that lasts the capacitor holds the drop of the
screen current averaged over the cycle, and that current depends on the
screen voltage the drop leaves. The settled drop `D` is the root of

```
D − Rg2 · mean over the cycle of Ig2(screen held D below its feed) = 0
```

The mean falls as the screen sags, so the left side rises with `D` and
has one root. It lies between the drop held at rest and the drop of the
mean current found with it (the first-order figure, which overstates
the sag — by a tenth to three times in the stages below). The root is
searched inside that bracket; stepping "the drop of the mean current of
the last drop" diverges once `Rg2` times the slope of the screen
current exceeds one, which a dropping resistor of a hundred kilohms
does. The stage that holds the settled drop is then analysed like any
other, by the method of the panel. Shown next to the numbers of the
panel, never in their place: the supply and the windings are not taken
as sagging, so "the amplifier under a sustained signal" as a whole is
not what this state is.

EL84 (Koren fit), Ub = 300 V, resistor fed from 300 V, with capacitor;
settled state by the analysis and by an LTspice run whose capacitor
follows the mean current (20 signal periods of time constant, measured
after 10 of those):

| Stage | Sag, V | At rest: THD / P1 | Settled, analysis | Settled, LTspice |
|---|---|---|---|---|
| SE resistive, 22 kΩ | 2.0 | 3.83 % / 1.91 W | 4.12 % / 1.90 W | 4.12 % / 1.90 W |
| SE resistive, 100 kΩ | 7.5 | 13.0 % / 1.50 W | 16.1 % / 1.34 W | 16.1 % / 1.34 W |
| SE transformer, 22 kΩ | 3.4 | 6.73 % / 5.08 W | 7.28 % / 4.94 W | 7.36 % / 5.04 W |
| PP class A, 22 kΩ | 1.9 | 1.60 % / 6.62 W | 1.62 % / 6.55 W | 1.62 % / 6.55 W |
| PP class AB, 4.7 kΩ | 4.5 | 8.90 % / 16.7 W | 8.41 % / 16.1 W | 8.42 % / 16.1 W |
| PP class AB, 22 kΩ | 18.0 | 6.72 % / 14.3 W | 4.00 % / 11.8 W | 4.03 % / 11.8 W |

(The single-ended transformer stage agrees to 1–2 % only: in the
netlist the feed choke still carries the rest current of the first
cycles when the screen has already settled.)

**Rest point** — where the curve of the bias crosses the DC line of the
stage, with the screen behind its resistor; the same with and without
the capacitor.

**What the results add**: what feeds the screen, the screen voltage and
current at rest, the drop and the dissipation of the resistor at rest
and under signal, the lowest and the highest screen voltage of the
cycle (no capacitor) or the settled state (capacitor): where the screen
then stands, its mean current, the distortion and the power there. The
amplitude sweep gets a second curve, the stage settled under each
swing. The screen dissipation is counted at the voltage the screen
really has.

One model, EL84 (Koren fit), SE transformer stage, Ub = 300 V, bias
−8 V, ±5 V drive, 5.2 kΩ:

| Screen feed | Screen at rest, V | P1, W | THD, % |
|---|---|---|---|
| stiff 250 V (as measured) | 250 | 4.94 | 7.25 |
| 4.7 kΩ from 280 V, with capacitor | 268 | 5.64 | 5.32 |
| 4.7 kΩ from 280 V, no capacitor | 268 | 4.68 | 3.73 |
| 22 kΩ from 300 V, with capacitor | 253 | 5.08 | 6.73 |
| 22 kΩ from 300 V, no capacitor | 253 | 2.35 | 1.97 |

**Where it applies.** SE, SE transformer and push-pull, one resistor
per tube. A resistor common to both screens of a pair WITH a capacitor
is that arrangement with twice the value per tube (the common node
drops the sum of two equal currents and the capacitor holds it for
both); without a capacitor it is not modelled.
The screen behind a resistor stands at a voltage the tube was not
measured at, so a fitted tube model is required (of a matched pair in
push-pull); without one the resistor is dropped and the panel says so.
A cathode follower takes none (its screen is taken as held on the
cathode); a triode has no screen. The optimizer does not compute the
resistor and reports that. A ⚠ line appears when the screen works
outside the screen voltages the tube was measured at.

Validation: closed forms of a linear valve for the rest point, the
signal current, the gain and the power in all three circuits, with and
without the capacitor; the handbook factor `B`; an LTspice netlist with
a real resistor and capacitor — distortion within 0.4 %, power within
0.07 % on 21 stages (three circuits, with and without the capacitor,
behind a screen tap and with a cathode winding).

Code: `StageCoupling.screen_resistor`, `CoupledStageModel`,
`stage_at_rest` in `lm19/amplifier/stage_params.py`;
`screen_feed_summary` in `lm19/amp_summaries.py`. Sources:
"Radiotron Designer's Handbook, 4th ed. (Langford-Smith, 1953)", "Valve
Wizard — The Small-Signal Pentode (Merlin Blencowe)" — see the Sources
section.

---

## 2. Harmonic Distortion Analysis

Three methods available, selectable in UI via HD Method dropdown.

### 2a. 5-Point Method (default)

Based on Radiotron Designer's Handbook (Langford-Smith, 1953).

Samples the Ia(Ug1) transfer characteristic at 5 points spaced at
0°, ±60°, ±90° of a sinusoidal signal cycle:

```
i_0        = Ia at Ug1_bias                    (center)
i_max      = Ia at Ug1_bias + half_swing       (positive peak)
i_min      = Ia at Ug1_bias − half_swing       (negative peak)
i_high_half = Ia at Ug1_bias + half_swing/2    (60° point)
i_low_half  = Ia at Ug1_bias − half_swing/2    (60° point)
```

Fourier coefficients:

```
B1 = (i_max − i_min + i_high_half − i_low_half) / 3     (fundamental)
B2 = (i_max + i_min − 2·i_0) / 4                        (2nd harmonic)
B3 = (i_max − i_min − 2·(i_high_half − i_low_half)) / 6 (3rd harmonic)
```

Distortion:

```
HD2 = |B2 / B1| × 100%
HD3 = |B3 / B1| × 100%
THD = √(HD2² + HD3²)
```

Output power:

```
Pout = (Ia_pp × Ua_pp) / 8    [mW]
```

where `Ia_pp = i_max − i_min` (mA), `Ua_pp = |Ua_min − Ua_max|` (V).

**Where the ordinates come from.** The centre is the bias itself, read
between the crossings of the load line with the measured curves where
it falls between two levels — not the level nearest to it: a level
taken for an ordinate it only stands near is another operating point,
and with three levels in the swing it makes B3 exactly half of B1. The
swing is the one asked for, held to the widest symmetric swing the
crossings leave around the bias; an unset swing IS that widest one. On
measured curves the other four ordinates are read between the crossings
in the same way. A stage that has a model reads all five off the model,
at their own drive voltages (`compute_distortion_model`): the crossings
at the measured levels still set the window, but on the drive axis of a
stage with feedback they stand far apart — ten times as far for a
cathode follower — and a straight line between two of them is not the
stage.

**Grid levels.** A scan reads the grid voltage back with every point.
The readings of one level differ by the noise of the reading (−7.057,
−7.053, −7.050 V); rounded each on its own they may fall on both sides
of a rounding boundary and make two curves of one. They are gathered
into one level standing at the mean of its readings, to a hundredth of
a volt (`snap_grid_levels`: readings within 0.05 V of each other). The
level is kept as it was read: rounded to a tenth of a volt the spacing
of the levels would be off by up to a tenth of a scan step, and the
distortion read between them by as much as its own size.

**Strengths:** Fast, no fitting needed, works with sparse data (three
crossings inside the swing are enough for a single tube's second
harmonic; its third harmonic, and anything of a pair, needs a level
between the bias and the ends of the swing — see the 5-point guards in
§9).
**Limitations:** Only HD2 + HD3. On measured curves — linear
interpolation between the crossings.

Guard: `B1 ≤ MIN_B1_MA (0.01 mA)` → result rejected. The five ordinates
are READ off the crossings; below one count of a measured current they
are the same number and their differences describe nothing. The methods
that SOLVE the stage from a model (DFT, the model Chebyshev of a pair)
have no such count to stay above: their floor is the residual a sample
is solved to (`MIN_SOLVED_B1_MA`, a nanoampere), the same for a single
tube and for a pair.

The result is marked `insufficient_signal` (the panel then withholds
the THD line) when the signal delivers less than `MIN_SIGNAL_POWER_SHARE`
(a ten-thousandth) of what the tube dissipates at rest:
`Pout < 1e-4 · Ua0 · Ia0` — a milliwatt for a ten-watt output tube,
six microwatts for a voltage amplifier that draws half a milliampere.
The optimizer drops a grid point by the same share.

Code: `compute_distortion()` in `amplifier/five_ordinates.py`

### 2b. Chebyshev Polynomial Method

Decomposes Ia(Ug1) along the load line into Chebyshev polynomial series.
Key identity: `Tn(cos θ) = cos(nθ)` — coefficients directly give harmonic amplitudes.

```
1. Normalize Ug1 → u ∈ [−1, +1]:  u = (Ug1 − bias) / half_swing
2. Fit:  Ia(u) ≈ Σ cn·Tn(u)      (Chebyshev polynomial fit)
3. HDn = |cn / c1| × 100%         (nth harmonic distortion)
4. THD = √(Σ HDn²)                (n = 2..max_harmonic)
```

Overfit protection: `max_harmonic ≤ 2·n_points / 3` (`CHEBYSHEV_OVERFIT_RATIO = 3`).
Minimum: `max_harmonic ≥ 3` (HD2 + HD3 at least).

Points of the fit (`_chebyshev_window`, one function for the single-ended
stage and the pair): those with `|u| ≤ 1.05` (`CHEBYSHEV_BOUNDARY`), each
at its own `u` — a point moved onto the edge carries the current of
another drive voltage. An edge with no point within 0.05 of it
(`CHEBYSHEV_EDGE_COVER`) takes the nearest point beyond it: the
polynomial is then read at the edge between points, not where its degree
carries it past the last point inside. On sparse levels the difference
is the whole figure — a cubic through four measured levels of an EL84
read 0.88 % where 5-point reads 5.46 %; with the level beyond the open
edge it reads 5.94 %. Fewer than four points with nothing to add (the
edges on levels, or no level beyond an open edge) — the method declines
and the stage is read by 5-point (see the fallback below).

Few levels inside the swing (a single tube; `CHEBYSHEV_MIN_LEVELS = 5`): the
polynomial is not the characteristic between them. Against the spectrum of the
tube itself, on eight tubes, seven hundred stages with a grid step of 0.25 to
20 V, resistive and behind a transformer, the share of THD more than a tenth of
itself out:

| Levels with `abs(u) ≤ 1.05` | polynomial through them | curve between them |
|---|---|---|
| 2 | 25–29 % | 13–18 % |
| 3 | 24–28 % | 5–7 % |
| 4 | 5–20 % | 0–4 % |
| 5 | 3–6 % | — |
| 6 and more | 0 | — |

With fewer than five the nodes of the decomposition are read off a monotone
piecewise cubic through all the crossings (`_between_the_crossings`, the curve
the two tones of the IMD pass through) and HD2 and HD3 are given; with fewer
than `IMD_MIN_CROSSINGS` = 4 the result carries `few_levels` and the panel says
that THD is approximate. A pair has no such edge (its THD is a few tenths of a
per cent, and is out by a tenth or two of a per cent at any count): it is read
by the polynomial.

**Strengths:** HD2–HD9 from measurement data. No sampling artifacts.
**Limitations:** Needs ≥ 7 points for HD2–HD4. Can overfit with few points.
**Best for:** Measured data with 10–30 intersection points.

Code: `compute_distortion_chebyshev()` in `lm19/amplifier/chebyshev.py`

### 2c. DFT Method (model only)

Generates a synthetic sinusoidal drive, computes Ia(t) using the tube model
+ load line, then applies FFT to extract harmonics.

```
1. Ug1(t) = bias + half_swing × cos(2π·t/N)    (N = 1024 samples)
2. For each t: solve Ua where model.ia(Ua, Ug1) = load_line.ia(Ua)
   (fixed-point iteration with Newton-Raphson refinement), to a
   residual of 1e-6 mA
3. FFT:  spectrum = rfft(Ia(t))
4. HDn = |spectrum[n]| / |spectrum[1]| × 100%
5. THD = √(Σ HDn²)
```

The residual has to be small against the signal current, which is not
known before the stage is solved: a voltage amplifier on a quarter of a
megohm swings a hundredth of a milliampere, and a stage with heavy
feedback (a cathode follower, a cathode winding) keeps its distortion a
thousand times below its signal. A nanoampere is below both; solved
tighter still, the distortion does not move.

Newton can stop short of that residual where the characteristic of a
model bends sharply — the knee of a pentode at a high drive, where the
probe of the slope steps over the bend and the steps cycle. Such a
sample is finished by bisection when its circuit equation has a single
root: the bracket `[0, top]` is widened until the tube draws more than
the line carries at its top, the residual is read on a grid inside it,
and when it rises along the whole grid (the line falls, the tube's
current does not, so the crossing is unique) the cell where it changes
sign is bisected to the same residual. A sample Newton has already
solved is not touched. A residual that falls anywhere on the grid
means the equation may have more than one root, and bisection would
pick one of them blindly: such a sample stays unsolved, counted in
`n_not_converged` and told by the panel.

One more sample is solved with the cycle, at the bias itself: the rest
point of the stage (`ua_0`, `ia_0` — the point the other two methods
report as well). It takes no part in the spectrum. A curved
characteristic rectifies, so the mean current of the cycle (`ia_mean`,
with `ua_mean`) differs from the rest current: the supply delivers
`Ub × ia_mean` while the signal lasts, and the tube rests — and is held
to its dissipation limit — at the rest point.

**Strengths:** HD2–HD9, infinite resolution, no interpolation artifacts.
**Limitations:** Requires a fitted model (Koren/Dempwolf/Reefman). Slower.
**Best for:** Fitted models — most accurate.

Code: `compute_distortion_dft()` in `amplifier/dft.py`

### Method selection (auto mode)

```
source = "measurements" → Chebyshev
source = model name     → DFT (requires model; if unavailable → 5-point)
push-pull pair, fitted model of a matched pair → DFT
Chebyshev returns None  → fallback to 5-point
DFT without model       → fallback to 5-point
```

A push-pull pair has one result. It is taken from the model whenever a
matched pair has one: a model has no limit on how many measured levels
fit into the swing, needs no continuation of the curves where the
anodes leave the scan, and gives the harmonics up to the ninth. The
measured curves alone give the same pair (§8) — within what was
measured. An unset
swing means the same to every method of a pair: the widest symmetric
swing the measured grid levels allow around the bias — for a model
method that reach is taken to the drive axis
(`pair_auto_drive_swing`). A single-ended stage follows the same rule
(`stage_auto_drive_swing`): the model method takes the reach of the
stage points at the measured levels, on the drive axis — for a cathode
follower that is ten times the reach of its grid. Only a bias that
leaves no room inside the measured levels falls back to ±3 V.

Code: `resolve_hd_method()` in `amp_figures.py` (selects the method by
source name and by whether a pair has a model);
`pair_method_runs_on_model()` — the one answer to "do these numbers
come from the model", shared by the panel, the amplitude sweep and the
notice below.
Dispatcher: `_compute_hd()` in `amplifier/sweeps.py` (handles fallback in the sweeps).

The results panel and the live working line take the same fallback
through `fallback_to_5point()` in `amp_figures.py`, shared by the
single-ended and push-pull routers. A refused method is retried once
with 5-point; on success the substitution becomes a warning
(`hd_fallback_5point`, carrying the method that was replaced) **and**
changes `method_used`, so the label printed beside every figure names
the method that produced it. If 5-point refuses as well, the label is
left alone and `dist_error` carries the reason.

---

## 3. Intermodulation Distortion (IMD)

The SMPTE two-tone figure. A low tone f1 = 60 Hz and a high tone
f2 = 7 kHz are mixed 4 : 1 by amplitude, their sum peaking at the
half-swing S the harmonics of the stage were computed at:

```
e(t) = Ug1_bias + S · (0.8·cos ω1·t + 0.2·cos ω2·t)

IMD2 = ( A(f2 − f1)  + A(f2 + f1)  ) / A(f2) × 100%
IMD3 = ( A(f2 − 2f1) + A(f2 + 2f1) ) / A(f2) × 100%
IMD_total = √(IMD2² + IMD3²)
```

`A(f)` is the amplitude of the load current at that frequency. The figure
is how deep the low tone modulates the high one, which is what a meter of
the standard shows (“SMPTE RP 120-2005 — Measurement of Intermodulation
Distortion in Analog Audio Systems”, section 3): a tone modulated by a
share m carries two side tones of m/2 each, so both are counted. A stage
whose curve bends by the second order alone has IMD2 = 3.2 · HD2. The stage
is solved without memory, so the figures depend on the two amplitudes,
not on the frequencies; the spectrum is taken over the common period of
the two tones (no leakage).

**With a tube model** the two tones drive the stage, and its circuit is
solved at every sample — the same signal line and the same solver as the
DFT of a single tone. A cycle that does not solve at every sample gives
no figures.

**On measured curves** the two tones pass through the transfer
characteristic of the stage over the swing: the cubic through its
crossings with the measured levels there (load current against drive).
Four levels inside the swing are the fewest that set it — with fewer
there are no figures, and the panel says so. For a cubic
`a1·x + a2·x² + a3·x³` the figures have a closed form (A1 = 0.8·S,
A2 = 0.2·S):

```
IMD2 = 2·|a2|·A1 / |a1 + a3·(0.75·A2² + 1.5·A1²)| × 100%
IMD3 = 1.5·|a3|·A1² / |a1 + a3·(0.75·A2² + 1.5·A1²)| × 100%
```

Both grow with the swing (IMD2 as S, IMD3 as S²). A push-pull pair is
not put through the two tones: its panel says that it has no IMD
figures.

The check in LTspice runs the same two tones at the same peak drive and
reads the same side tones; it has the reactances of the circuit, the
analysis does not.

Code: `compute_imd_model()`, `compute_imd()` in
`lm19/amplifier/imd.py`; the tones — `IMD_*` in
`lm19/amplifier/constants.py`.

---

## 4. Stage Parameters

### Small-signal parameters (gm, ra, μ)

Three sources, in priority order:

1. **Model** (highest accuracy): central finite differences on `model.ia()`:
   ```
   gm = ΔIa / ΔUg1  at constant Ua    (Δ = 0.05V)
   ra = ΔUa / ΔIa   at constant Ug1   (Δ = 1.0V)
   μ  = gm × ra
   ```
   The internal resistance is the model's own, megohms included (a
   small-signal pentode; a screen that follows its own current
   multiplies it further). A curve flat within rounding gets 1 GΩ — the
   stage then has the gain of a current source.

2. **Numerical** (from measurements) — the slopes of the measured curves
   AT the rest point, across the grid levels and along the anode: the
   reading the S/R/K of a scan takes, one function for both. All the
   curves around the point are read together, each reading by how near it
   stands to it (`curve_slopes.py`):
   - a triode, and a pentode whose screen follows the anode, — the current
     goes by one voltage, `Ug1 + Ua/μ`, and by about its power 3/2: `Ia^(2/3)`
     is fitted with a cubic of it; `1/μ` may change by some per cent along
     the curves. `gm` is the slope at the point, `ra = μ/gm`. A scan that ends
     at the point along the anode goes on in the less negative levels, and
     the other way round;
   - a pentode on a screen supply of its own — `gm` is the slope across the
     levels of their currents at the rest anode voltage: every level gives
     its current there (read between its two readings around it; a curve
     that ends a step or two short — a hot curve cut by the dissipation
     limit of the scan — is continued along the slope of its end, no
     further than 15 V), and a cubic goes through two to four of them on
     each side. `ra` — the curves are of about one shape along the anode,
     each a share of its current at the point; the shape bends hardly at all
     above the knee - its readings are taken no farther than 0.4 of the anode
     voltage -, and its slope changes a little from level to level: the
     bend of a single curve, and most of its slope, is lost in the noise of
     the readings. The current drifts, too, by up to 0.4 % from one reading
     to the next while the tube warms up, and a curve is taken in two halves,
     up from the voltage of the screen and then down from it: the drift is
     told from the slope by the order of the readings on that way
     (`curve_slopes._as_taken`), whatever order the points are kept in.

   The shape comes from the record of the run (the mode it was scanned
   in), else from the readings. Where only one side of the rest point has
   levels that reach it, or the curves end at it, the slopes are continued
   from that side and a ⚠ line says that the gain is an estimate. Against
   the law of simulated tubes, scanned with the noise of the tester in 345
   ways, `gm` of a triode is off by 1.4 % (by 6 % at the worst) and `ra`
   by 2.4 % (9 %); `1/ra` of a pentode by 11 %. `ra` of the
   scans of twelve real EL84 stands 10 % above that of their health tests on
   the average (which measure it by itself, to ±9 %); read without the drift
   it stood 47 % above. Measured curves cannot
   resolve a slope flatter than 999 kΩ (a slope reading negative is the
   noise of such a curve): that figure is then used, the gain computed
   with it is a lower bound, and a ⚠ line says so — a fitted model gives the real
   figure. The load sweep reads the gain and Zout of each of its rows
   off the screen level its crossings stand on.

3. **SRK** (fallback): S/R/K measured on the tube at the rest point.

   **Cross-check:** where S/R/K were measured at the rest point, they stand
   beside `gm` and `ra` of whichever source gave them, and a difference of more
   than 20 % is marked. "At the rest point": the centre of the S/R/K zone lies
   within `Q_WINDOW_UA_V` (15 V) and `Q_WINDOW_UG1_V` (1 V) of it, with the
   screen at the voltage of the stage (`UG2_ZONE_TOLERANCE`, 5 V) or on the
   anode as in the curves. S/R/K read off the scan itself are not used: they are
   the slopes of the same curves.

### Voltage gain

**SE (common cathode):**
```
Gain = μ × Ra / (ra + Ra)
Gain_dB = 20 × log₁₀(Gain)
```

**Cathode Follower:**
```
Gain = μ × R / (ra + (μ + 1) × R),   R = Rk ∥ Rl    (≈ 1 for large R)
```

`gm`, `ra` and `μ` shown for a follower are those of its tube at the
rest point; the feedback is in the gain and in Zout.

### Output impedance

What the external load sees.

**SE with a resistor in the anode** — the resistor belongs to the stage:
```
Zout = ra × Ra / (ra + Ra)    (ra ∥ Ra)
```

**SE with a transformer, a tube of a pair** — the load itself stands at the
anode, and the tube alone drives it:
```
Zout = ra
```

**CF:**
```
Zout = ra / (μ + 1) ∥ Rk    ≈ 1/gm
```

The resistance of the windings of the transformer is not in these figures.

### Damping Factor

```
DF = load / Zout             (transformer: Ra / ra; cathode follower: Rl / Zout)
```

Higher DF = better load control (less output impedance relative to load).
A pentode behind a transformer damps next to nothing: an EL84 with
ra = 98 kΩ on 5.2 kΩ gives 0.05. With a resistor in the anode, or a
follower without Rl, no external load is known and there is no DF.

### Auto-bias cathode resistor

```
Rk = |Ug1_bias| / Ik
Ik = Ia + Ig2     (pentode: screen current adds to cathode current)
```

`Ig2` at the rest point (here and in `Pg2 = Ug2 · Ig2` of the panel) is read
off the measured curves the way the anode current there is: along the curve
of each grid level at the rest anode voltage, then between the two levels
around the bias — `RestingScreen` in `amplifier/sweeps.py`, one answer for the
panel, Auto Q and the optimizer. `Ug2` is the level the stage is computed at; a
screen that was tied to the anode during the scan stands where the anode rests
(plus the offset of the scan). Where the rest point lies past the end of the
scan the curve is carried on along its last slope, at no less than its last
reading: an estimate, marked as that of the anode is.

Code: `compute_stage_params()`, `model_gm_ra()`, `_numerical_gm_ra()` in `amplifier/stage_params.py`, `by_one_law()`, `by_one_shape()` in `amplifier/curve_slopes.py`

---

## 5. Negative Feedback (NFB)

Global feedback around ONE single-ended stage (resistive or transformer
load). The user specifies its depth in dB at small signal.

**Small-signal figures** — the linear formulas:

```
D = 10^(NFB_dB / 20)              (feedback factor)
β = (D − 1) / Gain_open           (share of the anode swing returned)

Gain_closed = Gain_open / D
Zout_closed = Zout_open / (1 + (D − 1) × (Zout_open + load) / load)
Zout_closed = Zout_open / D       (no external load known)
DF_closed   = load / Zout_closed
```

The gain falls by the depth the loop has with the load in place, the
output impedance by the depth it has with the load taken off, where the
stage amplifies more ("Radiotron Designer's Handbook, 4th ed.", Ch. 7
Sect. 1(ii)E: `1 + μβ` against `1 + Aβ`). For a triode behind a
transformer the two are close, for a pentode they are far apart: 6 dB
around an EL84 halve its gain and bring its Zout down from 98 to 4.7 kΩ.

**Distortion is not divided by D: the closed loop is solved.** The anode
of a single stage falls when its grid rises, so the grid of the loop is

```
Ug = Uin + β · (Ua − Ua_rest)
```

and the stage is solved with that grid, at the drive that gives the
OUTPUT the stage has without feedback at the swing analysed (the
fundamental of its load current): distortion with and without feedback
is compared at the same output. The line of the panel names that drive
and the depth of the loop at this swing, `20·log10(drive / swing)`.

A tube driven hard has less gain than at rest, so the loop is then
shallower than its small-signal figure, and `THD / D` comes out too
good — on an EL84 stage at 20 dB: 0.094 % solved against 0.093 % by the
quotient at a 1 V swing, 1.08 % against 0.55 % at 5 V.

- **With a tube model** the loop is solved sample by sample with the
  solver of the DFT; β is counted against the small-signal gain of the
  stage to its anode, read off the model at rest.
- **On measured curves** a measured level is a voltage at the grid: with
  feedback the input that puts the grid there is higher by
  `β·(Ua − Ua_rest)`. The crossings are referred to the input, and the
  method that read the stage (5-point or Chebyshev) reads it again
  there. Levels that end before the drive the same output needs are
  told, not extrapolated. A stage with transformer windings is solved on
  a model only.
- **A Chebyshev reading that jumps** may find no drive with the same
  output at all: a crossing entering the window raises the degree of the
  fit, and the output read steps over the one wanted — the search swings
  between two drives. Such a loop is read by 5-point, whose ordinates
  move with the drive smoothly, with feedback and without it alike (the
  figure without feedback in that line is 5-point's too), and the line
  names both methods. The limits of the levels themselves (they end
  before the drive, too few stand inside it) hold for 5-point as well and
  are not read again.

A loop that cannot be solved shows no distortion figure and says why.

**Limitations:** one stage; no phase shift and no question of stability
— the transformer and the other stages of a real loop are not modelled.
Around a push-pull pair and a cathode follower the feedback is not
computed: the setting is greyed out. The optimizer and the swing plot
do not account for the feedback, and say so when it is on.

Code: `compute_nfb_effect()`, `compute_closed_loop_model()`,
`compute_closed_loop_curves()` in `lm19/amplifier/feedback.py`.

---

## 6. Headroom (Maximum Swing)

Determines the maximum symmetric signal amplitude before clipping.
Four limits are evaluated:

1. **Cutoff:** Ia → 0 on the negative swing (tube stops conducting): the
   first measured level below the bias at which the current is gone, not
   the lowest level of the scan
2. **Grid current:** the grid reaches the cathode on the positive swing
   (grid starts drawing current). Without a cathode winding that is
   Ug1 → 0 V; with one the cathode rises with the signal, and the limit
   lies at a positive drive voltage — it is found on the grid-to-cathode
   voltage, not on the drive voltage
3. **Data limit:** ran out of measured Ug1 range
4. **Curve ends:** the next level was measured, and its curve ends before the
   load line — at the last Ua of the scan, or at a limit that stopped it

The grid current is taken to set in 0.1 V below the cathode. How much of it
flows is not told: the tester does not measure it.

Result: `max_swing = min(swing_neg, swing_pos)` (V). A sweep of the swing
goes past the cutoff, as far as the levels of the scan do (`swing_reach`):
a stage driven past its cutoff distorts, and the sweep is there to show how.

Code: `compute_headroom()` in `amplifier/sweeps.py`

---

## 7. Average Plate Dissipation

Numerical integration of Pa = Ua × Ia over one signal cycle (64 samples).
Accurate for all operating classes (A, AB, B).

```
Pa_avg = (1/N) × Σ Ua(θ) × Ia(θ)      for θ = 0..2π

Pa at Q-point (no signal):   Pa_q = Ua_q × Ia_q
Pa under signal (Class A):   Pa_signal ≈ Pa_q − Pout
Pa under signal (Class AB):  Pa_signal computed numerically (Pa_q − Pout is inaccurate)
```

For each sample θ, Ug1(θ) = bias + swing × sin(θ), then Ua is found by solving
the load line equation with Newton-Raphson iteration. In a stage with
transformer windings the equation balances the load current (anode
current plus the screen share), while the dissipation is integrated with
the anode current.

Code: `compute_pa_avg()` in `amplifier/sweeps.py`

---

## 8. Push-Pull Analysis

### Composite characteristic

The pair on its load: both tubes solved together on their measured
curves. For every measured grid level of tube A the unknown is the
voltage `v` across half the primary:

```
Ia_A(Ua_rest − v, level) − Ia_B(Ua_rest + v, mirror level) = v / R
Ia_composite = v / R                       R = Ra_aa / 4
```

Each tube is read where its anode is. The falling anode takes current
off the working tube (its internal resistance, the knee of a pentode),
the rising one gives some to the idle tube; once the idle tube is cut
off the working one feeds the load alone — the class-AB kink comes out
of the equation, not out of a rule. The same equation is solved for a
tube model in §9 (`compute_distortion_dft_pp`); here the currents come
from the measured surface.

The mirror level is taken about the grid level the tubes REST at, and
the drive of a point is its level plus what a cathode winding takes
back:

```
Udrive = bias + (level − level_rest) + β·v
level_rest = bias + β·(Ua_rest − Ub)
Ia(Ua_rest, level_rest) = (Ub − Ua_rest) / Ra_dc        (rest point)
```

— the laws a stage model follows (§1). In class A, with the slope `gm`
and the internal resistance `ri`:

```
Ia_composite = 2·gm·e / (1 + 2·R·(gm·β + 1/ri))         e — drive off the bias
```

For a **matched pair** the composite is odd-symmetric → even harmonics
(HD2) cancel. For a **mismatched pair** each tube is read off its own
curves and rests where its own current puts it; the HD2 residual is the
balance error. The mean currents of two different tubes are not one. Their
difference goes through the winding and leaves no voltage on it - a
transformer holds none, its resistance apart:

```
Ia_A(Ua_rest − v, level) − Ia_B(Ua_rest + v, mirror level) − I0 = v / R
mean of v over a cycle = 0                               (gives I0)
```

I0 is that of the swing the pair is read at (`_over_its_own_mean`), so two
different tubes are solved anew at each swing. (Taken for a part of the
signal, the difference of the rest currents stood on the load as tens of
volts: of two 300B, 7 % apart in μ, the hotter one was told 21 W where it
takes 26.) A point is used only where BOTH tubes stand on measured
levels: tube A up to its highest level, tube B up to its own — past
that nothing was measured, and the highest curve is not read in its
place. Both are read at ONE screen voltage, that of their common supply:
a tube measured at another one has no curves for the pair.

**How the curves are read** (`MeasuredSurface`): linear between the
nodes of a curve, the root of the current linear between the grid
levels; below the lowest measured
level — the 3/2 law fitted to the two lowest curves at that anode
voltage. Where a real scan is thin:

- a level of a pentode with a **single reading** (a hot curve the scan left
  after its first point) is held at it. Past the last whole curve a level
  held so belongs to the pair as long as it gives more current than the one
  before it, as a tube does with its grid higher; held at a reading taken far
  below where the anode stands, it gives less, and is left out — a hole in
  the characteristic there made of a sound pair one of 73 % THD. Held at a
  current the load cannot carry, it bottoms the anode, and the load gets what
  the supply drives through it (`Ub/R`), not that current: by it a pair of
  EL84 at 200 V read 37 W where there is room for 7;
- a curve taken **in two runs**, whose grid voltage read further apart
  than the readings of one level are gathered (two levels), is joined
  when the pieces are within 0.11 V and their anode voltages do not
  overlap;
- **past the scan of a triode**, or of a pentode with its screen on the
  anode, a curve goes on as the one above it does from the same current.
  The current of such a tube goes by one voltage, that of its grid and a
  share 1/μ of that of its anode, so its curves are one curve moved along
  the anode: what the scan did not reach on one of them it read on the
  next. The slope a curve ends with misses it by tens of milliamperes: an
  EL84 as a triode that carries 0.2 mA at 300 V and −18 V carries 21 mA at
  400 V. The share is a little less from curve to curve, so the rise taken
  over is scaled by what the two curves do where the one ends (sixty volts
  on, a 12AU7 of a curved μ is read within 9 %, a 12AX7 within 3);
- **elsewhere outside the scanned anode voltages** a curve goes on along
  the slope it has at that end — a plateau flat —
  but no farther than the curve itself was scanned; past that the
  current is held. The slope of an end describes its neighbourhood: a
  piece of a few readings continued three hundred volts along its own
  noise put megawatts into a pair.

The rest point of a tube does not depend on the load of the pair. It is
found once for a supply, a winding resistance, a feedback and a bias,
and kept with the pair of surfaces: a run that tries many loads at one
bias does not solve it again.

The last point matters for every pair. The rising anode reaches
`Ub + v`, past the supply voltage most scans stop at; the falling one
may drop under the first reading of a hot curve, where a pentode has its
knee and nothing measured says where. The result therefore tells how far
the anodes went outside the scan (`anode_beyond_scan_v`) and what share
of the fundamental was read there (`anode_beyond_scan_fraction`: above
the scan — what the continuation adds to the current the curve ended
with; below it, and above it past what anything tells, — the whole
current of that tube). Above
`B_EXTRAP_WARN_EDGE_FRACTION` (0.15) the panel and the optimizer show
`pp_anode_beyond_scan`: scan a wider range of Ua, or fit a model. The
part no reading of any curve tells (`KEY_GUESSED_SHARE`: that along a
slope, not that along the next curve of a triode) is weighed apart: a pair
read for the larger part that way is not offered by the optimizer at
all (§9).

Agreement with the model the curves were generated from (5-point on the
curves against the joint solve of the model, mW):

| pair | curves at the supply voltage | curves, solved together | model |
|---|---|---|---|
| 12AU7, 250 V, −8 V, Ra_aa 40 kΩ, ±5 V | 3325 | 235.3 | 234.7 |
| 12AU7, Ra_aa 10 kΩ, ±5 V | 831 | 296.6 | 296.6 |
| EL84, 300 V, −9 V, 8 kΩ, ±6 V | 9850 | 8516 | 8520 |
| EL84, −7.5 V, ±7.5 V | 19829 | 13992 | 14007 |
| EL34, 400 V, −15 V, 6.6 kΩ, ±12 V | 53481 | 34047 | 34094 |

(In the first row the idle tube's anode is 19 V past the scan and 30 % of
the signal is read there, off the next curves — the notice is shown.)

### The curves as measured

`composite_characteristic` is the classic quick construction: every
current read at ONE anode voltage, the supply:

```
Ia_composite(Ug1) = Ia_A(Ug1) − Ia_B(2·bias − Ug1)
```

It is a picture of the measured curves, not the pair on a load. In
class A it shows `(1 + 2R/ri)` times the current the pair delivers,
`(1 + 2R/ri)²` in power — the middle column of the table above: several
times for a triode, and tens of percent for a pentode driven to its
knee. It is kept for two things: the reach of the measured grid levels
(`pair_auto_drive_swing`), and the reference curve on the Transfer tab
next to numbers that came from a stage model whose windings the curves
cannot carry.

### PP distortion

5-point method applied to the composite characteristic:
```
B1, B2, B3 → HD2, HD3, THD    (same formulas as SE)
balance_error = HD2            (measure of tube mismatch)
```

### PP output power

```
Ua_swing = Ia_pp × Ra_per_tube    (V)
Pout = (Ia_pp × Ua_swing) / 8    (mW)
```

where `Ra_per_tube = Ra_aa / 4` for center-tapped transformer.

Code: `stage_composite()`, `build_pair_surfaces()`, `pp_distortion()`,
`composite_characteristic()` in `amplifier/pair_composite.py`;
`MeasuredSurface` in `amplifier/measured_surface.py`

---

## 9. Optimizer

Multi-parameter search for optimal operating point.

### HD method (`OptimizerConstraints.hd_method`)

User selects the harmonic distortion method via UI combobox. The
optimizer uses different methods for grid (fast pre-selection) and
refine (final accurate ranking) phases:

| `hd_method` | Grid phase | Refine top-N (Pareto) |
|---|---|---|
| `5point` | 5-point | 5-point |
| `chebyshev` | Chebyshev | Chebyshev |
| `dft` | DFT (requires model) | DFT |
| `auto` | Chebyshev | DFT for a grid computed on the model, else Chebyshev |
| `auto`, push-pull pair with a fitted model of a matched pair | DFT | DFT |

`auto` is the sensible default: fast Chebyshev grid catches sparse-data
degeneracies (returns None when sample density is insufficient), then
DFT refines the Pareto candidates of a grid computed on a tube model.

**A point is refined on what found it** (`OptPoint.on_model`,
`optimizer_refine._stages_to_try`). A resistive stage at one supply is read
off the measured curves even with a model ticked, and the two give it different
figures (THD of 1.04 % off the curves and 1.60 % on Koren of the same scan).
With the grid on the one and the refinement on the other the points of both
stood in one list, and the first of them was that of whichever flattered.

A push-pull grid is the exception: with a model of a matched pair
`auto` runs the grid on the model too (no limit on the measured levels
inside a swing, no continuation of the curves outside the scan). A run
on the measured curves (no model, a mismatched pair, 5-point or
Chebyshev picked by hand) solves the pair on its measured surfaces,
built once per run (`build_pair_surfaces` — they depend on neither the
supply voltage nor the load); it reports `pp_anode_beyond_scan` when at
its optimum the anodes leave the scan far enough for the continuation
of the curves to carry a visible share of the signal (§8).

If `dft` is requested but no model is fitted, optimizer falls back to
Chebyshev and sets `result.warning = "dft_no_model_fallback"`.

**5-point sparse-data guard:** before extracting harmonics,
`compute_distortion()` requires ≥ `MIN_CURVES_IN_SWING = 3` actual
measurement Ug1 curves to fall within the swing window, with at least
one strictly inside. Otherwise the 5 sample points become linear
interpolations between only 2 data lines, b2/b3 ≈ 0 algebraically, and
THD reports as fake-near-zero. Diagnostic code: `DIST_ERR_SPARSE_DATA`.

**No level between the bias and the ends of the swing**
(`_level_between_bias_and_ends`, one predicate for both circuits):
between its points a characteristic is read along straight lines, so
its value at half the swing lies on the chord from the bias to the end
unless a level stands between them, and b3 then reads zero whatever the
tube. A point nearer the bias or an end than the readings of one grid
level spread (0.05 V) stands at it.

- *A single tube* still reads its second harmonic — the bend across the
  three levels. The third is not read: `hd3` is None, the result carries
  `KEY_HD3_NOT_READ`, and THD is the second harmonic alone. It is no
  bound on the whole THD: the third harmonic is missing from it, and
  the second read off three points is itself rough — on the simulated
  tubes the figure came out from 18 % above the true THD to several
  times below it near the knee of a pentode, where the third harmonic
  leads. Wherever such a THD is printed (the panel, the 2D line, the
  feedback line, both reports, the plot readouts and notes, the
  load-sweep dialog, the LTspice check, the comparison of sources) HD3
  is a dash and the THD is marked "(HD2 only)" after its unit; the
  engine adds the warning `hd3_not_read`; the HD3 curve of the sweep
  plots has a gap at such rows (the rows carry the flag). A model reads
  its own ordinates and is not affected.
- *A pair* (`five_point_on_composite`) cancels the second harmonic as
  well: three levels with the bias on the middle one pass the guard
  above and leave it nothing to read — a 12AU7 pair on levels 2 V apart
  reads THD 0 at a 2 V swing and 0.10 % at 2.5 V. It gets no figures and
  the reason `DIST_ERR_PP_NO_LEVEL_BETWEEN`. A swing set wider than the
  levels allow is judged at the swing it is held to, and so is an unset
  one. The sweeps of a pair leave such swings out.

Choosing by the smallest THD (the optimizer, Auto Q, "optimize Ra", the
"Min THD" line of the load-sweep dialog) does not yet tell a THD of the
second harmonic alone from a whole one.

**Push-pull HD methods:** PP supports the same 4 methods as
SE. Implemented as separate functions in `amplifier/pair_on_curves.py` and
`amplifier/pair_on_model.py`:

| `hd_method` | PP function | Source |
|---|---|---|
| `5point` | `pp_distortion()` | composite + 5-point |
| `chebyshev` | `compute_distortion_chebyshev_pp()` | composite + Chebyshev fit |
| `dft` | `compute_distortion_dft_pp()` | model-based DFT on composite |
| `auto` | DFT with a model of a matched pair, else Chebyshev — in both phases | dispatcher |

For matched pair the composite Ia(Ug1) is mathematically odd-symmetric
around bias → even Chebyshev coefficients ≈ 0 → HD2,HD4 ≈ 0 (correct
physics, not artifact). DFT on the model is the smoothest variant and
typically gives the lowest THD for matched pair (no measurement noise);
Chebyshev/5-point on real measurements may report higher THD due to
data discretization. All three labels appear as `OptPoint.hd_method`:
`5point` / `chebyshev_pp` / `dft_pp`.

**Self-consistent Ua/Ia solve in `compute_distortion_dft_pp`:** at
each time sample Newton-iterates on tube curve
`Ia = model.ia(Ua, Ug1, Ug2)` ∩ load line
`Ia = (Ub − Ua)/Ra_per_tube`. Critical for a stage with transformer
windings (screen tap, cathode winding — see §1): the screen and the grid
follow the anode-to-cathode voltage, `Ug2k = Ug2 + κ·(Ua − Ub)`,
`Ug1k = U_drive + β·(Ua − Ub)`, so without the solve Ua stays ≈ Ub and
the windings have no effect at all. With it, the varying Ua modulates
both electrodes during the signal cycle → the ultralinear linearisation
(lower THD, lower Pout vs pentode), the triode connection and the local
feedback of a cathode winding come out of the circuit equation.

**EL84 PP physical sanity:** the table "What the windings do to an EL84"
in §1 (pentode / screen tap 43 % / triode connection / cathode winding,
each at the onset of grid current). The ratios follow the published
rule of thumb (Aiken, «UL myths»): ultralinear power 50–90 % of the
pentode's, triode connection 25–50 %.

### Resistive vs Transformer load — pitfall for output stages

For SE/PP **output pentode amplifiers** the plate is wired to Ub through
the **primary of an output transformer**, not a resistor. Mixing these
up gives nonsense Q-points:

|  | ResistiveLoadLine | TransformerLoadLine |
|---|---|---|
| DC behaviour | Ia × Ra drops on resistor | Ia × Ra_dc (~50–500 Ω) — negligible |
| Q-point Ua | `Ub − Ia·Ra` (low if Ra·Ia ≳ Ub) | `Ub − Ia·Ra_dc ≈ Ub` |
| AC swing | Same as DC (resistor is non-reactive) | Reflected `n²·Rload`, separate slope |

For EL84 SE pentode at Ub=250V, Ia_q=48mA, "Ra"=5.2k:
- **ResistiveLoadLine**: Ua_q = 250 − 48·5.2 = **10 V** → tube saturates → ~0.5 W achievable
- **TransformerLoadLine** (ra_dc=0.1, ra_ac=5.2): Ua_q ≈ **245 V**, full ±5 V swing → **3–5 W** matching Mullard datasheet

When to use:
- **Resistive**: driver/voltage-amp stages where the output drives a high-impedance grid (Ra typically 50–250 kΩ, Ia low, voltage drop budget is fine).
- **Transformer**: every output power stage feeding a loudspeaker, headphone, or low-impedance load.
- **Cathode follower**: `CathodeFollowerLoadLine` — anode straight on Ub, the rest point on the cathode resistor, the signal on that resistor in parallel with the external load.

**EL84 SE pentode physical sanity** (TransformerLoadLine, ra_dc=0.1,
ra_ac=5.2): see the single-ended table "What the windings do to an EL84"
in §1. For reference, the Philips EL84 datasheet gives 5.7 W at 10 % THD
for this operating point (Va = Vg2 = 250 V, Ra = 5.2 kΩ) at a drive a
little below the onset of grid current, which is where the table's
pentode row sits (6.7 W at 14.7 %). No published reference is on file
for the ultralinear and the cathode-winding single-ended rows.

### Three phases

1. **Grid sweep** — coarse search over Ub × Ug2 × Ug1 × Ra. Ub is a
   *virtual* analysis parameter: the load line `Ia = (Ub − Ua)/Ra`
   shifts over the same measured I-V family, so Ub-sweep works on
   raw measurements too (not only fitted models) and applies to all
   circuit topologies (SE / SE-XFMR / CF / PP). Ub varies when
   `constraints.ub_range != None`; otherwise fixed at the supplied
   `ub`. Ug2 goes over the screen levels the tube was measured at, in
   both paths: a run on a model takes the ones inside its Ug2 range
   (a level read as 174 V at some points and 175 V at others is one
   level), so that the point it finds can be shown next to the measured
   curves. Only a range that holds none of them is swept over an even
   grid, and the run warns about it (`screen_off_measured_levels`). Data that
   read no voltage of the screen have no levels: the range does not act, and
   the screen stays where the stage has it.

2. **Swing sweep** — top-20 points re-evaluated at multiple swing levels
   (30%–100% of max swing, `DEFAULT_SWING_STEPS = 5`). Intersections
   cached per `(Ub, Ug2, Ra)` to avoid recomputation.

3. **Pareto refinement** — scipy Nelder-Mead on up to 8 Pareto front
   points in parallel (`ThreadPoolExecutor`, 4 workers). The vector
   includes Ub when `ub_range != None`, plus Ug1, Ra, and swing. It moves by
   the steps the fields of the panel hold (`lm19/stage_fields.py`), ends when
   the result changes by less than a thousandth, and is started once more
   from where it ended. The
   screen stays on the measured level of the point (it is varied only
   in a run that was given no measured levels). The swing is held to what
   the point it has moved to allows — to the grid current on the one side, to
   the last grid level on the other (`_held_to_its_reach`) — not to the reach
   of the point it started from: as the bias went to zero, the swing went on,
   and a 12AU7 was offered at 0.0 V of bias and 6.6 V of drive, half a cycle
   in grid current, with the figures of a model that knows none. A pair goes
   as far as the highest level it is given, and in both phases it is given
   those up to the cathode (`_up_to_the_cathode`).

**Points that are not offered.** An optimizer looks for extremes, and
the extremes of a calculation that went wrong are the first it finds.
A point is left out of the result altogether — the plot, the lists,
the candidates of the swing sweep — when its figures cannot be trusted:

- the circuit did not solve at one or more samples of the cycle (the
  "power" of such a point is that of an anode held at zero volts);
- the harmonics together exceed the fundamental (THD above 100 %):
  pulses of current, not an amplifier stage;
- more than half of the signal of a pair was read where no reading tells
  anything (§8). A smaller share, and one the next curve of a triode
  tells, stays a warning.

The result then carries `untrusted_points_dropped`.

**How sure the THD of the point offered is.** A pair has little of it, and the least
of thousands of stages read off measured curves is that whose errors of the readings
cancel: 0.0006 % was offered of a pair of EL84. The curves of the point are therefore
read again forty times with the noise of the tester in them (`thd_not_told`:
`noise_of_a_current` in every current, half a step of the reading in the voltages; by a
polynomial, whatever the method of the run: five ordinates know nothing of the fifth
harmonic, and the stage where they read none is the one it is left alone in), and
where the 95th percentile of what comes out is over one and a half times the THD read,
the run says that figure (`OptimizerResult.thd_may_be`). Tried on tubes of a known law
(an EL84 and an ECC82 by Koren, scanned with such errors, 40 runs): the stages offered
read 0.00–0.84 %, had 0.20–1.44 % in truth, and never more than the figure told.

The choice itself goes by the THD read. Ranked by what a scan tells from none — a floor
of the noise under every figure — the run went for the stages with the most signal, for
those have the lowest floor, and they distort more: 0.6–1.1 % in truth for the EL84
against 0.3–0.5.

**A transformer stage without a model** is read off the measured curves as
the panel reads it (`MeasuredStage`): on the line through its rest point, the
anode next to Ub, and under a signal on the line of its mean current. The
anode swings above the supply, so the swings offered end where the scan does;
the run says so (`se_xfmr_no_model`), and curves that end at Ub leave nothing
to offer. (Read along a straight line from Ub, as
if the load were a resistor, a 300B was offered with 0.8 W of the 9 it gives
there at 5 % of distortion.)

Where the curve of the bias ended before the rest point — a scan cuts a hot
one short at its dissipation limit, and the colder ones go on — the current
there is read along the slope it ends with. Of a triode, whose curves rise ever steeper,
that is too little: 11.7 W told, 17.5 W by the whole scan; and within one
step of the scan too — a 6S19P read every 20 V, 18 V past its last reading:
10.5 W told, 13.0 W by its whole scan. A pair read off its curves rests at
the supply voltage as well: a 12AU7 scanned to 250 V at Ub 300 V comes out
at 3.6 W of 4.1. Such a point keeps how far outside it was read
(`OptPoint.rest_beyond_scan_v`; up to `REST_AT_LAST_READING_V` is no
distance — a scan set to end at Ub reads up to a volt beside it), its
dissipation is marked `≈` wherever it is printed
(`stage_text.dissipation_sign`), and the run says so (`rest_beyond_scan`).
The panel speaks of it by the same rule, of a single tube
(`RestOnCurves.beyond_scan`) and of a pair; of two different tubes it tells
how far out the farther one rests.

### Optimization targets

| Target | Score function |
|--------|---------------|
| `min_thd` | THD (lower = better) |
| `max_pout` | −Pout_mW (more negative = more power) |
| `balanced` | THD − 0.5 × log₁₀(Pout_mW) (trade-off) |

### Pareto front

Set of points where you can't improve THD without reducing Pout (and vice versa).
Computed by sorting valid points by THD ascending, keeping those with
increasing Pout.

### Constraints

- `pa_max_w` — anode dissipation limit (W), at the rest point of the
  stage; of a pair of different tubes — for the hotter one
- `pg2_max_w` — screen dissipation limit (W), from the card of the tube
  analysed: the screen voltage times the screen current at the rest point.
  The current is read as the panel reads it — off the measured curves of
  that screen level, and off the model only where they give none; of a pair
  of different tubes — that of the tube whose screen takes more. The figure
  is kept with the point (`OptPoint.pg2_mw`) and shown beside its Pa
- `ua_max_v` — the voltage the anode may rest at, from the same card (half a
  volt over it, the order of the drop in a winding, is still at it). The
  supply itself is not limited by it: behind a resistive load the anode rests
  far below

  A point over either is not offered whatever its swing (`_Card`): neither
  depends on it. 0 — the card gives no such limit
- `pout_min_w` — minimum output power (W)
- `amp_class` — "A" / "AB" / "any"
- `class_a_power_mode` + `class_a_power_value` — PP class-A power threshold (see below)

### Class A power threshold (PP only)

In a push-pull amplifier, class-A operation persists only while both
tubes conduct. The transition to class AB occurs when the off-going
tube reaches cutoff: its current has fallen by the whole of its own
rest current `Iq` — the quiescent current of ONE tube. The
corresponding output power:

```
P_A = Iq² × Ra_aa / 2         (Iq of one tube in A, Ra_aa in Ω, P_A in W)
```

Derivation: the two halves of the primary carry the anode currents in
opposite senses, so the current that works through the whole of it is
half their difference. At the boundary one tube is at zero and the
other at `2·Iq`: the half-difference has come from 0 to `Iq`, which is
its amplitude. Into the load between the anodes it gives
`P = Iq²/2 × Ra_aa`. (The same from the voltage: each anode swings
`Iq × Ra_aa/2`, the primary twice that, `P = (Iq·Ra_aa)² / (2·Ra_aa)`.)

Data sheets and articles often give the rest current of the PAIR,
`I₀ = 2·Iq`; with it the same power reads `I₀² × Ra_aa / 8`. The two
divisors are not interchangeable: the current of one tube divided by 8
gives a quarter of the power.

Sanity: 6L6 triode PP, 109 mA for the two tubes (54.5 mA each),
Ra_aa = 5 kΩ → `0.0545² × 5000 / 2 = 0.109² × 5000 / 8` = 7.4 W, against
the empirical "7.5 W class A before cutoff".

The formula is exact for tubes with straight curves. Those of a real one
bend near cutoff: the current of the off-going tube falls slower than
that of its partner rises, and the stage leaves class A later. So the
figure is the LEAST the pair keeps in class A, and the table of
candidates shows it as `≥ … W`. Of two different tubes the cooler one
reaches cutoff first, and its rest current is the one taken
(`lm19/optimizer_point.py::class_a_power_w`; checked against a pair solved
step by step in `tests/test_the_power_the_optimizer_offers.py`). The class
of a point at its own swing is that of the tube that comes nearer to its
cut-off, whichever of the two is named first.

The optimizer accepts the threshold in two modes:
- `absolute` — minimum P_A in watts (`class_a_power_value` is W)
- `percent` — fraction of point's max output (`class_a_power_value` × Pout/100)
- `off` — no filter

Filter applies to PP only; for SE/SE-XFMR/CF the field `p_classA_w` in
`OptPoint` stays at 0.

Sources: Aiken «Last Word on Class A», sound-au.com Class A.

### Circuit support

All 4 circuit types supported via `_make_load_line()`:
SE, SE Transformer, Cathode Follower, Push-Pull.
PP uses `pp_distortion()` instead of `compute_distortion()`.

### Transformer windings in the optimizer

`OptimizerConstraints` carries the windings of the stage (§1): a fixed
screen tap `ul_tap_manual` (negative — a reversed winding) and a fixed
cathode winding `cathode_winding`, both as turns relative to the anode
winding. Push-pull can sweep either: `ul_tap_mode` with presets or a
range, `cathode_winding_range` with `cathode_winding_steps`; the grid
then runs over every (tap, cathode winding) pair. The SE Transformer
circuit takes the fixed values.

One rule, the same as in the analysis: the windings act through the
stage model. The stage model and the load line of every evaluation —
grid, swing sweep, refinement — are built from one `StageCoupling` and
one supply voltage. Where the measured curves stay valid with the
windings (§1, "Windings on measured curves": a triode, a screen that
rides on the cathode) a run without a model computes them on the curves;
a triode has no screen tap, so a tap sweep is skipped for it. Any other
run that has no such model (no fit, a mismatched pair, the 5-point
method on a pentode pair, a circuit without a transformer) drops the
windings as a whole and reports `windings_not_applied`; a sweep that
cannot run reports `ul_sweep_skipped`.

`OptPoint.ul_tap` and `OptPoint.cathode_winding` are the windings the
point was actually computed with — zero where they were dropped. The
refinement takes them from the point, and applying a point applies them,
so the analysis reproduces the point's numbers.

Drive of a point without a swing of its own: the reach of the measured
grid levels, which is a grid-to-CATHODE swing. For a pair with a cathode
winding the drive that takes the grid there is found by scaling
(`pp_drive_swing_for_grid_swing`); single-ended stages get it from the
intersections at the measured grid levels (`find_stage_intersections`).

Code: `optimizer.py`, `optimizer_point.py`, `optimizer_refine.py`, `optimize_worker.py`

---

## 10. SPICE Export

### Subcircuit (.sub)

Three model types: Koren, Dempwolf, Reefman. Fitted to measurements
using scipy. Subcircuit name = filename stem.

### Amplifier schematics (.asc)

Templates, each for a triode and a pentode: SE, SE Transformer, CF, PP
(on an output transformer) and the bare-tube test schematic.

The transformer stages (SE Transformer, PP) and the cathode follower
are written with the operating point of the analysis:

```
grid source   SINE(Ug1 swing 1k)             second tube of a pair: phase 180°
Ug1           bias of the panel              none given: middle of the measured grid range
swing         half-swing of the panel        unset: the swing the analysis took; exported
                                             without an analysis: min(Ug1 − Ug1_min,
                                             Ug1_max − Ug1), a bias outside the measured
                                             range: a quarter of it
cathode       straight on ground, or on its cathode winding
screen        the Ug2 level the stage was analysed at; with a screen resistor — what the
              resistor is fed from, the resistor (and its capacitor) between that and
              the screen, one per tube
```

No cathode resistor in a transformer stage: the bias is fixed and
referred to ground, as in the analysis. A cathode follower carries the
Rk and Rl of the panel (Rl behind a capacitor) and its bias is the
grid-to-cathode voltage: the grid source stands on a net that holds the
rest voltage of the cathode (10 MΩ, 10 µF), and the screen supply of a
pentode is tied to the cathode. SE Resistive has the cathode resistor that
sets the bias of the panel, `|Ug1| / (Ia + Ig2)` at rest, its supplies higher
by the drop across it, and a DC sweep.

The capacitor across a screen resistor is sized for a time constant of
10 s: it holds the drop of the rest current for the whole run, the
state the numbers of the panel belong to.

Transformer model:
```
L_primary   = Ra / (2π × f_low)       (H)   Ra_aa for a pair
L_half      = L_primary / 4           (H)   one tube's half of a pair
L_secondary = L_primary / n²          (H)
n²          = Ra / Rload
K1 … 0.9995                           (coupling coefficient)
```

The coupling coefficient sets the leakage inductance
`L_primary·(1 − K²)`; with 0.9995 it is a thousandth of the primary and
the upper corner `Ra / (2π·L_leak)` lies near 20 kHz for a 20 Hz lower
corner.

Screen tap `x` and cathode winding `Γ` of a transformer stage (§1)
become extra windings on the same core, in turns of the anode winding of
their own tube (`L_anode` = `L_primary`, or `L_half` for a pair):

```
L_cathode = L_anode·Γ²      Rser = Ra_dc·Γ       in the cathode return
L_screen  = L_anode·x²      Rser = Ra_dc·|x|     in the screen feed
```

phased so that the cathode rises when the anode falls and a positive tap
makes the screen follow its own anode. A triode gets no screen winding.
In LTspice the tube then sees the whole anode-plus-cathode winding, i.e.
the load `Ra·(1 + Γ)²` of §1, without any change to `L_primary`.

PP mismatched: two .sub files, two .include, different SYMBOL names for X1/X2.

### Schematic validation

`tests/test_amp_schematic_windings.py` hands every generated schematic
to LTspice: the netlist must leave no pin unconnected, every net must
sit on at least two pins and every winding in the coupling statement;
the two tubes of a pair must have their grids on their own inputs. A
transient run must show the cathode at `Γ` and the screen at `−x` volts
per volt across the anode winding, the anodes of a pair in antiphase,
both tubes drawing alike and the load across the secondary.

Because a transformer stage is exported with the operating point of the
analysis, the run is also an acceptance test of the export: the power
of the fundamental in the load against `pout_fund_mw` of the analysis
(DFT, same tube model), EL84 at Ub 250 V, bias −9 V, swing ±5 V:

| Stage | Plain | Cathode winding 10 % | + screen tap 43 % |
|---|---:|---:|---:|
| Push-pull, Ra_aa 8 kΩ | −0.4 % | −1.6 % | −1.2 % |
| SE Transformer, Ra 5 kΩ | +4.0 % | −1.1 % | −0.9 % |

The remainder is what the analysis idealizes: the winding resistance in
the signal path, leakage, and — for the plain single-ended pentode — the
shift of the operating point a large signal causes on a real
transformer.

### Round-trip validation

`tests/test_ltspice_roundtrip.py` exports model → runs LTspice batch →
parses .raw → compares Ia point-by-point with Python model. RMS < 5%.

Code: `spice_export/`, `ltspice_asc.py`, `ltspice_raw.py`

---

## 11. Sweeps

### THD vs Amplitude (`sweep_amplitude`)

Sweeps half_swing from 0.5V to max headroom — on a model no less far than
the swing the figures of the panel are read at. At each step computes
THD, HD2, HD3, Pout using selected HD method; HD4 and HD5 are `None` in a row whose
method did not read them.

The sweeps of a pair (`sweep_pp_amplitude`, `sweep_ra_pp`) read it by the method of
the panel as well: five ordinates know nothing of the fifth harmonic, which a pair
may have the most of, and where the third one passes zero they gave a THD of 0.04 %
beside the 0.43 % of the panel. The rows of the swing carry what the anode and the
screen of each tube take over the cycle (`pa_avg_mw`, `pg2_avg_mw` and those of tube
B): `swing_over_the_card` tells the swing from which a limit is passed, 0 where it is
passed at rest.

### HD vs Ra (`sweep_ra`)

Sweeps Ra from min to max. At each Ra: computes intersections, distortion,
gain, Zout, Pa. Supports transformer mode (AC load line).

### The bias of least distortion (`AmplifierEngine.bias_of_least_distortion`)

The Auto Q button. The stage of the panel — its circuit, its source, its
method — is figured anew at every one of `BIASES_TRIED` biases over the measured
levels and at the bias it stands at: behind a transformer, in a pair, in a
cathode follower and behind a bypassed screen resistor the rest point of each
draws a line of its own. All of them at ONE swing, that of the panel (unset — half
of the one it shows, which the middle of the levels alone can hold); a bias the
curves do not hold it at is left out.

No bias is offered at which a tube goes over Pa max, or its screen over the Pg2
max of the card, at rest or averaged over the signal: the hotter a tube the less
it distorts, and the search would end there — an EL84 at 300 V of the screen was
sent to −1.6 V, 5.4 W of the two its screen may take. When no bias is left, the
window says so.

### Points a sweep leaves out

A point of a sweep is no row when its figures are not to be trusted
(see "Points that are not offered") or when the method read a smaller
swing than the point asks for: the measured curves end before the
swing there — a scan ends its hot curves at the anode dissipation — and
the method holds the swing to the widest the crossings leave
(`manual_swing_clamped`). Such figures are those of another stage; drawn
among the rest they would pass for the asked one, and a search for the
least THD would pick them first (a smaller swing distorts less). The
sweep hands its caller the reason of each point it left out
(`LEFT_OUT_REASONS`: the reasons not to trust, and `SWEEP_SWING_HELD`),
the panel and the load-sweep dialog count the two kinds on their own
lines. The swing sweep runs up to the headroom of its crossings, so its
own points hold their swings.

Whether a swing is held is one comparison for every method
(`SWING_HOLD_TOLERANCE_V`, 0.1 V): a swing set within it of the widest
the crossings leave is that widest one. The tester reads a level a few
hundredths of a volt beside the voltage it was told, and the last swing of a
sweep, start + span × 1.0, can stand an ulp above it.

A load sweep with the swing on auto holds the swing of the stage at its
own load: each load left to its own widest swing is read at another
swing — rows of different stages drawn as one curve (THD 18.5 → 10.4 %
where the curves stop holding the wider one). The engine holds the swing
its own figures of the stage were taken at; the load-sweep dialog hands
the load of the panel (`swing_at`) and the sweep reads the swing there
the way it reads its rows. Loads that do not hold that swing are left out
as above. A stage with no figures at its own load has no swing to hold:
the sweep has no rows, and the reason is the one the stage gives at its
load. Every row of a load sweep carries the swing it was read at
(`half_swing`); the dialog names it in its title.

"Optimize Ra" picks the least THD of the load plot of the panel, swept
over its own loads (0.1…10 × Ra within 0.5…200 kΩ, 100 of them, from the
configuration): `AmplifierEngine.load_sweep` runs the one call the plot
is drawn by (`_sweep_loads`) — the source the tools compute with (the
ticked model, else the measured curves), the method of the panel and the
swing its figures were taken at, the stage model, line and windings of
the engine. A sweep of its own read 5-point whatever the method of the
panel and a swing of its own reading: it set another minimum than the
plot draws, and refused where the plot had rows (a model at the edge of
the measured levels, where the panel reads ±3 V). Which loads a sweep
must hold besides its even ones is the caller's to say (`include`,
`swept_loads`: added wherever they lie, unless a node already stands
there). The button adds every load of the load plot of the panel
(`load_plot_loads`) that its factors take in, the load of the panel among
them: its least THD is then never above the mark of the plot (its own
coarser grid stepped over the window the swing holds in, and set 2.84 kΩ
beside a mark at 4.0), and a press does not move off a load no swept load
beats (left between two nodes, a second press moved off the load the
first found to a worse one). The absolute limits bound the even grid
alone: a voltage stage above 200 kΩ kept no load of its own, and a press
went from 1.69 % to 1.82 %. Factors set to look elsewhere leave the load
of the panel out. Factors and limits that do not overlap — the factors
above the upper limit or below the lower one — leave no load: the button
sweeps nothing and names both ranges (`msg.Ra_range_empty`); swept from
one end to the other, the empty range set a load both exclude (ECC82 at
220 kΩ with the factor 2: 270.3 kΩ). A range of one load is swept. With no rows
the button says why: the reasons the loads were left out for; else the
reason the panel gives at its own load, with the figures it names; else —
the panel has figures — that the method reads the swing window at none
of the loads (the panel itself fell back to 5-point there). A stage whose
rest point the curves do not give, or one they cannot carry, has figures
at no load and is not swept.

The load plot of the panel and the sweep of the tools hold one swing by
one rule (`_held_swing`): the swing set, else on auto the one the figures
of the stage were taken at; none where no load has figures. Where the
analysis stops before any method at the load of the panel — too few
crossings there — a swing set still sweeps the loads that have figures,
on the plot as in the dialog and the button (the plot stayed empty beside
them). The load plot spans its factors of the load of the panel within
its absolute limits (0.2…5 × Ra within 0.5…100 kΩ, 60 loads; the swing
plot 40 swings — the keys `amp_sweep_*` of the configuration), stretched
to that load where a limit stops short of it (a voltage stage above
100 kΩ), and holds the load as a node: the
curve reaches the line the plot draws at it, and its mark is not above
the figures of the panel (a node beside it, left out, ended the curve
short of the load). The marks of the least THD and the most power stand
on the curve of the source the tools compute with
(`AnalysisResult.tools_source`) — the curve the button picks its load
from. A note stands where the axes leave it room: along the loads it is
tied to its point as far across its width as the point stands along the
axis — the axis holding every curve and the line of the load of the
panel — so a note narrower than the plot stays inside it wherever the
point is (by halves of the axis, a note wider than the room beside a
point near the middle ran off); above a point in the lower half of what
the left axis holds (the harmonics, THD and whatever else is drawn on it)
and below one in the upper half; the two notes of one point stand one
over the other.

The figures a reason names — how many crossings and how far up the anode
the curves were scanned, the span of the grid levels the load line
crosses, the current window and the fundamental of a signal too weak —
are read by one function (`diagnosis_figures`) for the panel and for the
load-sweep dialog; a generic sentence beside the panel's exact one sent
the user to the wrong control. The dialog finds its reason on the
measured curves in the order the analysis does (`reason_on_curves`: the
rest point of a transformer stage before the crossings). It sweeps the
measured curves whatever the source of the panel, and its refusal says
so. Besides its own even grid it sweeps the loads of the load plot of the
panel inside its range (`show_ra_sweep(plot_loads=)` ←
`load_plot_loads`), the load of the panel among them: its own grid read
3.4 kΩ beside the mark of the plot at 4.0 on the same curve.

A series whose points read no screen voltage keeps the voltage the user
gives its analysis for as long as the data on the plots stay: it is part
of the one recipe of the stage the analysis, the tools and the live line
take (the screen level of the window first). Every tool takes the stage
by that recipe — Auto Q, the optimizer and the line of its mode, the
exported schematic too: the snapshot of the panel alone holds no screen
level, and Auto Q and the optimizer ran a model of a pentode at a screen
of 0 V beside a panel computed at the voltage given (THD 42.87 %,
Pout 0). The screen a model runs at is one rule for the analysis and the
tools (`AmplifierEngine.model_screen`): the level of the stage; none for
a triode model; else the middle of the screen readings, readings of no
screen left out. With no voltage to run a model with a screen at, the
analysis asks for one and the tools refuse, saying why; a request
cancelled leaves no stage — the plots, the warnings and the result kept
for the report of the last analysis go (`_forget_the_analysis`). The list of
calculation levels offers screen voltages only (`screen_levels`): the
"0" a series without a screen read is no level.

The line of the optimizer's mode says where the screen of a run stands,
by the rule the run takes it by: the screen levels of the series
analysed (`StageOfThePanel.screen_levels` — the levels a run on the curves
sweeps and a run on the model takes within its range, by the rule and
threshold the lists of the panel are built with); else the level of the
stage, named in the line, where the data or the model have a screen;
else none — a triode model runs without a screen whatever the data read.
On the model the line says too whether the screen range is swept. It
said "Ug2 from data" of a series without screen readings run at the
voltage the user gave.

The points of such a series are all taken whatever level the stage is
asked at, as where a level holds no point — but they mix no levels: the
warning that a screen level matched no points and the levels are mixed
(`ug2_filter_empty` of the engine, `ug2_filter_no_match` of the
optimizer, the line in the log) stands only where points read at screen
voltages are left mixed (`ug2_filter_mixes_levels`). A series read at one
screen level mixes nothing either: the warning there says that the
figures are of the curves of that level (`ug2_filter_other_level` — of
the engine with the level, of the optimizer as its own code).

An extreme of a sweep — the least THD, the most power — standing on its
first or last drawn row is no extreme found: the curve may go on past
it, where the range ends or the points were left out. The plot notes,
the dialog and "Optimize Ra" say so (`sweep_edge_mark`).

### Reading a sweep at a point

`read_sweep_at(rows, axis, at)` reads a sweep as its curves are drawn:
the row standing at `at` (within a share of 1e-9 of it: the drive of the
panel an ulp past the last row reads that row), else straight between
the two rows around it
— a figure one of them lacks (a third harmonic not read) is not read
between them, and a THD of the second harmonic alone in either is that
between them too; nothing outside the rows. The crosshair readout of the
sweep plots and the engine column of the LTspice check by drive read it
so.

Code: `sweep_amplitude()`, `sweep_ra()`,
`read_sweep_at()` in `lm19/amplifier/sweeps.py`

---

## UI → Calculation → Result Mapping

How user actions in the interface trigger calculations and where results appear.

### Controls → Parameters

| UI Control | Location | Sets Parameter | Used By |
|-----------|----------|---------------|---------|
| **Ub** spinbox | Parameters section / Plot Options | Supply voltage | Load line, Pdc, Pa, optimizer |
| **Ra** spinbox | Parameters section / Plot Options | Load resistance | Load line, Gain, Zout, sweep_ra |
| **Ug1** spinbox | Parameters section / Plot Options | Bias point | Q-point, distortion, headroom |
| **Swing** spinbox | Parameters section / Plot Options | Signal amplitude | Half_swing for distortion (0 = auto max) |
| **Pa max** spinbox | Parameters section | Thermal limit | Headroom, optimizer constraint |
| **NFB** checkbox + spin | Parameters section | Feedback (dB) | compute_nfb_effect → Gain/Zout; compute_closed_loop_* → THD |
| **Circuit** combo | Circuit section | se / se_xfmr / cf / pp | Load line type, stage param formulas |
| **Ra_dc** spinbox | Circuit (SE Xfmr) | Winding DCR | TransformerLoadLine DC path |
| **Rk, Rl** spinboxes | Circuit (CF) | Cathode resistor / external load | CathodeFollowerLoadLine (rest point on Rk, signal on Rk ∥ Rl), CF gain and Zout |
| **Ra_aa** spinbox | Circuit (PP) | Anode-to-anode | PushPullLoadLine, Ra_per_tube = Ra_aa/4 |
| **Screen tap** spinbox | Circuit (SE Xfmr, PP) | x — screen winding / anode winding | StageCoupling → stage model (screen follows the anode), screen share of the load current |
| **Cathode winding** spinbox + form | Circuit (SE Xfmr, PP) | Γ — cathode winding / anode winding; the load field is converted to the anode winding | StageCoupling → stage model (grid feedback), load line × (1 + Γ)² |
| **Matched** button | Circuit (PP) | Same/different tubes | composite_characteristic points_b |
| **Source** combo | Source & Data | Series ID | Which measurement data to analyze |
| **HD method** combo | Source & Data | 5point/chebyshev/dft | _compute_hd dispatcher |
| **Show HD4/5** checkbox | Parameters section | Display HD4/HD5 | UI display only (computed by Chebyshev/DFT; where the method did not read a harmonic its curve has a gap, and the legend says why it has none at all) |
| **Show Gain/Zout/Pa** checkbox | Parameters section | Extra curves on Ra plot | sweep_ra includes stage params |
| **Auto Q** button | Parameters section | — | bias_of_least_distortion → sets Ug1 |
| **Opt Ra** button | Parameters section | — | sweep_ra → min THD → sets Ra |
| **Run** (Optimizer) | Optimizer section | — | optimize_* → Pareto front |
| **Pareto** toggle | Optimizer section | — | Switch left plot to Pareto view |

### Calculation Pipeline

When any parameter changes (`settings_changed` signal):

```
amp_control_panel.params_snapshot()
    ↓
amp_engine.analyze(params)
    ├── _make_load_line(params)     → LoadLine object
    ├── _get_intersections()        → load line × tube curves
    ├── _resolve_hd_method()        → "5point" / "chebyshev" / "dft"
    ├── compute_distortion*()       → HD2, HD3, THD, Pout
    ├── compute_imd_model() / compute_imd() → IMD2, IMD3 (two tones)
    ├── compute_headroom()          → max_swing, clip limits
    ├── compute_stage_params()      → Gain, Zout, DF, gm, ra, μ
    ├── compute_nfb_effect()        → Gain/Zout with feedback (if NFB enabled)
    ├── compute_closed_loop_*()     → THD of the solved loop (if NFB enabled)
    ├── compute_pa_avg()            → Pa under signal (if model available)
    ├── sweep_amplitude()           → left plot data (THD vs Swing)
    └── sweep_ra()                  → right plot data (HD vs Ra)
    ↓
amplifier_tab.render(result)
    ├── Left plot:  THD & Pout vs Amplitude (or Pareto)
    ├── Right plot: HD vs Ra (+ Gain/Zout/Pa if enabled)
    └── Results HTML: Q-point, distortion, power, stage params
```

### Where Results Appear

| Result | Where Displayed | Format |
|--------|----------------|--------|
| Q-point (Ua, Ia, Ug1) | Results section, Load Line info bar | `Q: Ua=160V Ia=1.91mA Ug1=-8.0V` |
| Mean point under signal (DFT) | Results section, when it leaves the rest point | `Under signal: mean Ia=33.9mA (+6.9 % vs rest), mean Ua=236V` |
| Follower: power in the load Rl | Results section, with an external load | `In the load Rl: Pout 0.64 mW, P1 0.63 mW — 9 % of the figures above` |
| HD2, HD3, THD | Results section, left plot (curves) | `HD2=6.3% HD3=0.0% THD=6.3%` |
| HD4, HD5 | Results section (if > 0.1%), left plot (if checkbox) | Shown when Chebyshev/DFT |
| Pout | Results section, left plot (right Y axis) | `Pout=0.023W` (always Watts) |
| IMD2, IMD3 | Results section, with the standard, the peak drive and what the tones were passed through | `IMD (SMPTE: …): IMD2=4.50% IMD3=0.50%` |
| Gain, Zout | Results section | `Gain=11.5 (21.2dB) Zout=11.8kΩ` |
| DF (Damping Factor) | Results section | `DF=4.0` |
| Rk (auto-bias) | Results section | `Rk=4.2kΩ` |
| Pa, Pa_avg | Results section, Ra plot (if checkbox) | `Pa=0.31W Pa_avg=0.28W` |
| Headroom | Results section | `Swing_max=8.0V (cutoff)` |
| Transformer windings | Results section; 2D markers and info line | Load of the tube / of the anode winding, ri; drive vs grid-to-cathode; cathode and screen swing; `gk` / `g2` under each marker |
| NFB effect | Results section (if NFB enabled) | `NFB 6.0 dB (one stage, at small signal): Gain=5.8 … DF=8.0`, then `NFB, the loop solved …: THD=… at the same output` |
| Chebyshev notice | Results section | `Chebyshev: HD2–HD6 (need more Ug1 curves for higher harmonics)` |
| Method tag | Results section | `[numerical]`, `[model]` or `[srk]`; with measured S/R/K beside it `[S/R/K ✓]` or `[S/R/K ⚠ 25%]` |
| Sweep curves | Left plot (THD vs Swing), Right plot (HD vs Ra) | Interactive: hover for tooltip |
| Pareto front | Left plot (after optimizer) | Click to apply parameters |
| Optimizer status | Optimizer section | `Grid: 400 pts, 180 valid, 12 Pareto. THD=3.2% Pout=0.42W` |

---

## Worked Example: 12AU7 SE Resistive

**Given:** Ub = 250V, Ra = 47kΩ, Ug1 = −8V, Swing = 4V
(Koren model, `quick_triode("12AU7")`)

**Step 1: Q-point**
- Load line: Ia = (250 − Ua) / 47 mA
- At Ug1 = −8V: Ua = 160V, Ia = 1.91mA
- Pa_q = 160 × 1.91 = 306 mW (within Pa_max = 2.75W)

**Step 2: 5-point sampling** (half_swing = 4V)

| Point | Ug1 | Ia | Ua |
|-------|-----|-----|-----|
| i_min | −12V | 1.05 mA | 201V |
| i_low_half | −10V | 1.45 mA | 182V |
| i_0 (center) | −8V | 1.91 mA | 160V |
| i_high_half | −6V | 2.43 mA | 136V |
| i_max | −4V | 3.01 mA | 108V |

**Step 3: Fourier coefficients**
- swing = 3.01 − 1.05 = 1.96 mA
- half_diff = 2.43 − 1.45 = 0.98 mA
- B1 = (1.96 + 0.98) / 3 = 0.98 mA
- B2 = (3.01 + 1.05 − 2 × 1.91) / 4 = 0.06 mA
- B3 = (1.96 − 2 × 0.98) / 6 = 0.00 mA

**Step 4: Distortion**
- HD2 = |0.06 / 0.98| × 100 = 6.3%
- HD3 ≈ 0.0%
- THD = 6.3%

**Step 5: Output power**
- Ia_pp = 1.96 mA, Ua_pp = |201 − 108| = 93V
- Pout = (1.96 × 93) / 8 = 22.7 mW

**Step 6: Stage parameters** (from model at Q-point)
- gm = 0.98 mA/V, ra = 15.7 kΩ, μ = 15.4
- Gain = 15.4 × 47 / (15.7 + 47) = 11.5 (21.2 dB)
- Zout = 15.7 × 47 / (15.7 + 47) = 11.8 kΩ

---

## Physical Sanity Limits

All results are checked against physical limits (constants in `lm19/constants.py`):

| Metric | Sanity limit | Meaning |
|--------|-------------|---------|
| THD | < 50% (`MAX_SANE_THD_PCT`) | Hard clipping ≈ 48%; normal < 20% |
| Pout | > 0 | Negative power = computation error |
| Ia_q | > 0 | Tube must conduct at Q-point |
| B1 (read off points) | > 0.01 mA (`MIN_B1_MA`) | Below a count of the measured current the points say nothing |
| B1 (solved from a model) | > 1e-6 mA (`MIN_SOLVED_B1_MA`) | Below the residual of the solve there is nothing to divide by |

---

## Code → Formula Cross-Reference

| Formula | Function | File |
|---------|----------|------|
| B1, B2, B3 | `compute_distortion` | amplifier/five_ordinates.py |
| B1, B2, B3 off a model | `compute_distortion_model` | amplifier/five_ordinates.py |
| Grid levels of a scan | `snap_grid_levels`, `grid_levels` | analysis.py |
| Chebyshev HDn | `compute_distortion_chebyshev` | amplifier/chebyshev.py |
| DFT HDn | `compute_distortion_dft` | amplifier/dft.py |
| IMD2, IMD3 | `compute_imd_model`, `compute_imd` | amplifier/imd.py |
| Gain, Zout, DF | `compute_stage_params` | amplifier/stage_params.py |
| CF Gain, Zout | `compute_stage_params` (CF branch) | amplifier/stage_params.py |
| gm, ra (model) | `model_gm_ra` | amplifier/stage_params.py |
| gm, ra (data) | `_numerical_gm_ra` | amplifier/stage_params.py |
| NFB effects | `compute_nfb_effect`, `compute_closed_loop_model`, `compute_closed_loop_curves` | amplifier/feedback.py |
| Headroom | `compute_headroom` | amplifier/sweeps.py |
| Pa average | `compute_pa_avg` | amplifier/sweeps.py |
| PP composite | `composite_characteristic` | amplifier/pair_composite.py |
| PP distortion | `pp_distortion` | amplifier/pair_on_curves.py |
| Optimizer score | `_score` | optimizer_point.py |
| Load lines | `ResistiveLoadLine` etc. | amplifier/loadlines.py |
| Transformer L | `generate_amp_schematic` | ltspice_asc.py |

## Sources

Materials this document rests on. The full registry of the project
external sources (all entries, statuses, local copies) — `SOURCES_INDEX.md`.

### Aiken Amps — The Last Word on Class A
- url: <https://www.aikenamps.com/index.php/the-last-word-on-class-a>
- type: theory
- role here: §«Class A power threshold»
- note: Definition used for the optimizer's class-A constraint: class A =
  plate current in every output device flows for the full 360 deg of the
  cycle at full unclipped output. Key claims consumed by this project: PP
  class A gives exactly 2x the power of SE class A under the same plate
  voltage / bias / effective load; the bias METHOD (fixed vs cathode) does
  not determine the class; dissipation is maximal at idle in class A and
  does not rise with signal (unlike AB/B). Basis for `P_A = Iq^2*Ra_aa/2`
  (Iq of one tube; with the current of the pair the divisor is 8).

### Rod Elliott (ESP) — Class-A Amplifiers Explained
- url: <https://sound-au.com/class-a.htm>
- type: theory
- role here: §«Class A power threshold»
- note: Second, independent statement of the class-A boundary used to cross-
  check the Aiken definition: the amplifier stays in class A only while the
  signal current stays below the idle current, so the class-A power ceiling
  is fixed by Iq and the load, and an amplifier leaves class A long before
  clipping. Efficiency ceiling (25% SE / 50% PP theoretical) and heat-at-
  idle consequences documented there too.

### Menno van der Veen — Special Coupling Techniques Between the Valves and the Transformer (book chapter 3)
- url: <https://mennovanderveen.nl/images/producten/VDV-2100-CFB-PPS_/2018-11-09_VDV-2100-CFB__CFBH-applications.pdf>
- type: theory
- local_copy: `theory/vanderveen_special_coupling_techniques_ch3.pdf`
- status: downloaded
- role here: §1 «Windings of the output transformer» — the general model
  with a screen winding `x` and a cathode winding `Γ`, and the tables the
  model is accepted against
- note: Equations 3.1.1–3.1.12 give the electrode voltages and the
  effective current of a push-pull stage whose screens and cathodes are
  tied to transformer windings; the pentode, ultralinear, triode,
  cathode-feedback and unity-coupled circuits are points of one
  two-parameter family. Tables 3.2.1 and 3.12.2 list calculated and
  measured maximum power and effective internal resistance for 2×EL34;
  the valve equation and its parameters are given, so the tables can be
  recomputed.

### Williamson & Walker — Amplifiers and Superlatives (Wireless World, 1952)
- url: <https://www.worldradiohistory.com/UK/Wireless-World/50s/Wireless-World-1952-09.pdf>
- type: theory
- local_copy: `theory/williamson_walker_1952_amplifiers_and_superlatives.pdf`
- status: downloaded
- role here: §1 «Windings of the output transformer» — the small-signal
  gain and output-resistance formulas the model is checked against
- note: Compares triode, tetrode, distributed-load and cathode-coupled
  (Acoustical / Q.U.A.D.) output stages. The appendix derives gain and
  output resistance for a load distributed between anode and screen and
  for the same winding moved into the cathode circuit; the latter adds
  grid feedback of the same fraction on top of the screen feedback.

### McIntosh & Gow — Description and Analysis of a New 50-Watt Amplifier Circuit (Audio Engineering, 1949)
- url: <https://www.cieri.net/Documenti/Schemi/McIntosh%20-%20Description%20and%20analysis%20of%20a%20new%2050%20watt%20tube%20amplifier%20circuit.pdf>
- type: theory
- local_copy: `theory/mcintosh_gow_1949_new_50w_amplifier_circuit.pdf`
- status: downloaded
- role here: §1 «Windings of the output transformer» — the unity-coupled
  circuit as the limiting case of the model (equal anode and cathode
  windings, screen bootstrapped from the opposite winding)
- note: Original description of the unity-coupled output stage: the
  primary is split equally between anode and cathode circuits of each
  valve, which halves the impedance the valves work into and removes the
  class-B switching transients caused by leakage inductance between the
  halves of a conventional primary.

### Radiotron Designer's Handbook, 4th ed. (Langford-Smith, 1953)
- url: <https://worldradiohistory.com/ENCYCLOPEDIAS/Radiotron-Designers-Handbook-4th-Edition-1953.pdf>
- type: theory
- local_copy: `theory/radiotron_designers_handbook_4ed_1953.pdf`
- status: active
- role here: §1 «Resistor in series with the screen» — the loss of gain
  of a resistance-coupled pentode with an unbypassed screen resistor
- note: Ch. 12 Sect. 3(iii), eqn (1a): B = 1 + Rs·gm/(m·μt·(1 + RL/rp)),
  with m the ratio of plate to screen current and μt the triode mu; the
  limiting loss of voltage gain at very low frequencies is 1/B. Worked
  example: 6J7, RL 0.25 MΩ, Rs 1.5 MΩ, gm 850 µmhos, μt 20, m 4 — B ≈
  16.5. The screen feedback of the analysis reproduces the factor on a
  linear valve.

### Valve Wizard — The Small-Signal Pentode (Merlin Blencowe)
- url: <https://www.valvewizard.co.uk/pentode.html>
- type: theory
- local_copy: `theory/blencowe_valvewizard_pentode.html`
- status: downloaded
- role here: §1 «Resistor in series with the screen» — how the screen
  dropping resistor is chosen and what the screen bypass capacitor does
- note: The screen voltage of a resistance-coupled pentode is set with a
  dropping resistor from the HT supply, sized from the screen current
  (EF86 example: 150 V / 0.38 mA = 395 kΩ); the bypass capacitor holds
  the screen voltage steady and affects the gain more than the cathode
  bypass capacitor does.
