# Sources Index

Registry of external sources, datasets and theory materials.
Shared across projects: an entry describes the SOURCE and the copy kept in
this folder — never a path into the consuming project.

## Entry format

```md
### <Source name>
- url: <https://...>            # n/a + reason when it cannot be downloaded
- type: data | theory | documentation | tool
- local_copy: <path>            # relative to this file when inside the folder
- status: active | updated | downloaded | not_downloaded | archived
- added_on: YYYY-MM-DD          # plus updated_on when the source is replaced
- role: <why this source is kept>    # optional, when the note does not say it
- note: <what is inside, extracted data, verification status>
```

## Sources

### TDSL (Duncan Tube Data Sheet Locator)
- url: <https://tdsl.duncanamps.com/show.php?des=...>
- type: data
- local_copy: n/a
- status: active
- added_on: 2026-02-26
- note: Primary source for lamp limits and reference values.

### Frank Pöcnet datasheets (fallback)
- url: <https://frank.pocnet.net/>
- type: documentation
- local_copy: n/a
- status: active
- added_on: 2026-02-26
- note: Fallback datasheets when TDSL entries are unavailable.

### Names one tube is sold under: Radiomuseum, Wikipedia, Cyclowiki
- url: <https://radiomuseum.org/tubes/tube_6j32p.html>, <https://radiomuseum.org/tubes/tube_6sc7gt.html>, <https://radiomuseum.org/tubes/tube_6080.html>, <https://en.wikipedia.org/wiki/EL34>, <https://cyclowiki.org/wiki/Двойные_электровакуумные_триоды_производства_СССР>, <https://hobbielektronika.hu/forum/getfile.php?id=194617>
- type: data
- local_copy: n/a
- status: not_downloaded
- added_on: 2026-12-13
- role: equivalent names of a type, Soviet and military ones above all
- note: Read as search extracts, the pages were not saved. Radiomuseum: 6Zh32P (6Ж32П) = EF86; 6SC7GT = 6N10S (6Н10С) = CV1970; 6080 = ECC230 = CV2984, of the 6AS7G kind. Wikipedia: the Soviet analogue of the EL34 / 6CA7 is the 6P27S (6П27С). Cyclowiki, a list of Soviet double triodes: 6N23P (6Н23П) - ECC88. The list of the Hungarian forum: 6N23P - E88CC, 6922, ECC88, 6DJ8; 6F3P (6Ф3П) - ECL82, 6BM8; 6N15P (6Н15П) - ECC31, ECC91, 6J6. None is a maker's document, and they disagree on 6P33P (6П33П) and 6P43P (6П43П): either is given as the EL86, the second also as the EL84.

### JJ Electronic datasheet (ECC99 fallback)
- url: <https://www.jj-electronic.com/images/stories/product/preamplifying_tubes/pdf/ecc99.pdf>
- type: documentation
- local_copy: `lamp_datasheets/ECC99_jj.pdf`
- status: downloaded
- added_on: 2026-02-26
- note: Fallback for ECC99 limits/ratings.

### Norman Koren (model theory and Tuparam data)
- url: <https://www.normankoren.com/Audio/Tube_params.html>
- type: theory
- local_copy: `spice_models/koren/`
- status: active
- added_on: 2026-02-26
- note: Core equations and fitting reference for SPICE export/tests.

### Next-Tube datasets
- url: <https://next-tube.com/data.php>
- type: data
- local_copy: `data/next_tube/`
- status: active
- added_on: 2026-02-26
- note: 18 tubes, empirical measurements converted to unified JSON.

### Next-Tube SPICE libraries
- url: <https://next-tube.com/zip/>
- type: data
- role: reference SPICE models for validation
- local_copy: `spice_models/next_tube/`
- status: downloaded
- added_on: 2026-04-11
- note: |
    5 SPICE model libraries by A. Karpov (next-tube.com):
    PSlib.zip (PSpice), MC7.zip (Micro-Cap), Model.zip (SEcalcS),
    Tube_ORCAD.zip (extended ORCAD), Tube_Msim10.zip (MSIM-10, largest).
    Koren-equation based models for same 18 tubes as the datasets.

### Duncan Munro — Leach Model SPICE Libraries
- url: <https://duncanamps.com/technical/spice.zip>
- type: data
- role: reference SPICE models — alternative Leach 3/2 power law
- local_copy: `spice_models/duncan/`
- status: downloaded
- added_on: 2026-04-11
- note: |
    18 .INC files (12AX7A, 6L6GC, KT88, etc.) using Leach model (3/2 power law).
    Different equation structure from Koren — academic reference only.

### LTspice Community / EXCEM — Tube Libraries
- url: LTwiki mirror (originally from Intusoft/EXCEM)
- type: data
- role: reference — alternative TRIO1/PENT1/HEAT1 model primitives
- local_copy: `spice_models/ltspice_community/`
- status: downloaded
- added_on: 2026-04-11
- note: |
    Tube.lib, Tube97.lib, tube1.lib — Koren mirror from LTwiki.
    VACUUM.LIB, vacuumnl.lib — EXCEM/Intusoft models (19 KB, different equation structure).
    Academic reference for alternative modeling approaches.

### Norman Koren — Tuparam raw data
- url: <https://www.normankoren.com/Audio/Tuparam.zip>
- type: data
- local_copy: `data/tuparam/`
- status: downloaded
- added_on: 2026-04-11
- note: |
    Matlab .m files with measured tube data (12AX7A, 7025, 6550).
    Gold standard — data used by Koren himself for model fitting.
    6–11 points per tube, carefully selected across operating range.

### loadline_plotter datasets
- url: <https://github.com/andmarti1424/loadline_plotter>
- type: data
- local_copy: `data/loadline_plotter/`
- status: active
- added_on: 2026-02-26
- note: Digitized datasheet curves for fitting/regression checks.

### pypsucurvetrace / curvetracedata
- url: <https://github.com/mbrennwa/curvetracedata>
- type: data
- local_copy: n/a (upstream .dat files not archived here; only datasets derived
  from them are kept by the consuming project)
- status: active
- added_on: 2026-02-26
- note: High-density measured curves for test coverage and import validation.

### µTracer User Manual (SRK measurement methodology)
- url: <https://www.dos4ever.com/uTracer3/uTracer3_user_man.pdf>
- type: theory
- local_copy: `theory/utracer_user_manual.pdf`
- status: downloaded
- added_on: 2026-02-28
- note: |
    Section 5.1–5.2: Quick Test methodology for gm, Rp, mu.
    Central difference: measure at Vo−δV and Vo+δV, default δV = 10% of bias voltage.
    Triode: 5 measurements, pentode: 7 measurements.
    Recommends fixed ADC range and high averaging (16×) for high-Rp pentodes.

### Gamma Electronics — Transconductance Tube Tester Test Standard
- url: <https://www.gammaelectronics.xyz/ax_0205_transcond.html>
- type: theory
- local_copy: `theory/gamma_electronics_transconductance_standard.html` (text only, figures not stored)
- status: downloaded
- added_on: 2026-02-28
- note: Accuracy standards for gm measurement; typical 5–10% accuracy for vintage testers.

### Radiotron Designer's Handbook, 4th ed. (Langford-Smith, 1953)
- url: <https://worldradiohistory.com/ENCYCLOPEDIAS/Radiotron-Designers-Handbook-4th-Edition-1953.pdf>
- type: theory
- local_copy: `theory/radiotron_designers_handbook_4ed_1953.pdf`
- status: active
- added_on: 2026-03-05
- note: |
    Primary reference for amplifier theory. Ch. 7: 5-point selected-ordinate method for
    harmonic distortion (B1/B2/B3 derivation). Ch. 5: small-signal gain, Zout.
    Ch. 12: feedback & cathode follower. Ch. 13: push-pull cancellation.
    Ch. 7 Sect. 1(ii)E (added 2026-12-24): voltage feedback divides the plate resistance
    by 1 + mu*beta, the gain by 1 + A*beta (6V6-GT of mu 218 and gain 17: a halved gain
    is a plate resistance 13.8 times lower). Ch. 20 Sect. 2(x): a loudspeaker is damped
    by the effective plate resistance of the output valve, referred to the secondary.
    Full derivation reproduced in AMPLIFIER_THEORY_APPENDIX.md.
    Valve life (added 2026-11-17): Ch. 1 Sect. 1 - oxide-cathode life is governed by the
    excess of emission over the peak current required; emission usually rises early in
    life, peaks, then falls, and the user notices nothing until peaks can no longer be
    supplied without distortion (~50,000 h for a large cathode at low current, <1000 h for
    tiny battery valves). Ch. 3 Sect. 2(iii)D - no schedule of instantaneous tests can
    predict the performance a valve will give in operation; control life tests run
    500-1000 h on ~5 valves/type/week, accepted if the average life is >= 80 % of the test
    duration. Ch. 3 Sect. 2(iv)b - R.M.A. ET-107 life-test end points (typical US
    practice), at rated heater voltage: 65 % of rated transconductance for r-f/i-f
    amplifiers, 50 % of rated conversion transconductance (and 65 % of oscillator grid
    current) for converters, 50 % of rated transconductance for general-purpose triodes,
    50 % of rated power output for output types, 40 % of minimum rated current for diodes,
    80 % of rated current or voltage for rectifiers, 70 % of normal a.c. output for
    resistance-coupled amplifier types. Ch. 3 Sect. 1(iii)e - dynamic tests at reduced
    heater voltage (6.3 V types at 5.5 V) control activation in manufacture, but
    specifications normally set no requirement at reduced heater voltage during life.
    Ch. 3 Sect. 5 - the point in life at which a valve should be replaced depends on the
    application and on the performance the user expects.
    Screen feed (added 2026-11-21): Ch. 12 Sect. 3 (pp. 496-506), resistance-coupled
    pentodes - "a series resistor from the plate supply voltage is generally preferred";
    a voltage divider from the supply is the alternative (valves with wide screen-current
    tolerances); an unbypassed screen resistor gives degeneration. Partial triode
    ("ultra-linear") operation is described only for output stages, with the screen on a
    tap of the output transformer primary (Ch. 13 Sect. 3(xii), p. 570; Sect. 5(x),
    p. 587). The resistance-coupled chapter has no screen tap on the plate load.

### Valve Wizard — The Small-Signal Pentode (Merlin Blencowe)
- url: <https://www.valvewizard.co.uk/pentode.html>
- type: theory
- local_copy: `theory/blencowe_valvewizard_pentode.html` (text only, figures not stored)
- status: downloaded
- added_on: 2026-11-21
- note: |
    Tutorial on the resistance-coupled small-signal pentode stage (EF86 example).
    Screen feed: "The usual way to set the screen voltage is with a screen dropping
    resistor from the HT supply", sized from the screen current (about one fifth of the
    anode current for the EF86; 150 V / 0.38 mA = 395k in the worked example); the screen
    bypass capacitor holds the screen voltage steady and goes to the cathode, not to
    ground; it affects gain more than the cathode bypass capacitor does. No arrangement
    with the screen tapped on the anode load is described.

### ResearchGate — Methods for Computing Harmonic Distortion (paper)
- url: <https://www.researchgate.net/publication/242307545_METHODS_FOR_COMPUTING_HARMONIC_DISTORTION_IN_LOW_FREQUENCY_POWER_AMPLIFIER>
- type: theory
- local_copy: n/a
- status: active
- added_on: 2026-03-05
- note: |
    Academic paper summarizing selected-ordinate methods (3-, 5-, 7-, 11-point).
    Confirms B1/B2/B3 formulas from RDH.

### Terman — Electronic and Radio Engineering, 4th ed. (1955)
- url: n/a (book: Terman F.E., McGraw-Hill, 1955)
- type: theory
- local_copy: `theory/terman_electronic_and_radio_engineering_4ed.pdf`
- status: downloaded
- added_on: 2026-03-05
- note: |
    §13.5: Selected-ordinate method for harmonic analysis — independent derivation
    confirming RDH formulas. §13.7: Intermodulation distortion via Taylor series.
    §7: Tube models (gm, ra, μ). A 1072-page scan of the 4th edition is now archived
    here (Digital Library of India copy), so the section-level citations above can be
    verified against the text instead of from memory.

### Valley & Wallman — Vacuum Tube Amplifiers (MIT Rad. Lab. Vol. 18, 1948)
- url: <https://archive.org/details/MITRadiationLaboratorySeries>
- type: theory
- local_copy: `theory/valley_wallman_vacuum_tube_amplifiers_1948.pdf`
- status: downloaded
- added_on: 2026-03-05
- note: |
    Ch. 1-2: Rigorous small-signal vacuum tube models. Thevenin/Norton equivalents.
    Gain = μ·Ra/(ra+Ra), Zout = ra‖Ra. Foundation for all SE stage parameter formulas.
    766-page scan archived here (Digital Library of India copy); the details page of
    the series collection itself offers no direct download.
    Sec. 11.6 (pp. 421-423): what a change of the heater voltage does, told as a shift of
    the grid bias. Table 11.1, 20 % of the heater voltage: 210 mV for a 6SN7 at 2 mA, 425 at
    10.9 mA; 6AC7 210 and 290 mV; 6AG7 220 mV at 10 mA and 325 +- 50 mV at 40 mA. "For higher
    currents ... much more variation from tube to tube". Fig. 11.8: the lag of a 6SL7 after an
    abrupt change of the heater voltage is over in 10-25 s.

### Blencowe — Designing Tube Preamps for Guitar and Bass, 2nd ed. (2012)
- url: n/a (book: Merlin Blencowe, 2012)
- type: theory
- local_copy: n/a
- status: updated
- added_on: 2026-03-15
- note: |
    Practical supplement for tube-stage interpretation; used as secondary reference,
    not as primary source of equations.
    2026-03-15: full book not downloaded; related author materials saved separately.

### Terman Electronic and Radio Engineering metadata pages
- url: <https://books.google.com/books?id=LAgjAAAAMAAJ> ; <https://openlibrary.org/works/OL7456725W/Electronic_and_radio_engineering>
- type: documentation
- local_copy: n/a (catalogue shells; the book itself is stored — see the Terman 4th ed. entry)
- status: not_downloaded
- added_on: 2026-03-15
- note: Bibliographic confirmation only (edition/year/page count). No direct chapter text access.

### Terman Radio Engineer's Handbook (1943, Archive copy)
- url: <https://archive.org/download/in.ernet.dli.2015.126496/2015.126496.Radio-Engineers-Handbook.pdf>
- type: theory
- local_copy: `theory/terman_radio_engineers_handbook.pdf`
- status: active
- added_on: 2026-03-15
- note: Downloaded successfully as alternative Terman source; not a direct replacement for 1955 E&RE section citations.

### Valve Wizard — Cathode Follower (Merlin Blencowe)
- url: <https://www.valvewizard.co.uk/accf.html>
- type: theory
- local_copy: `theory/blencowe_valvewizard_cathode_follower.mht`
- status: downloaded
- added_on: 2026-03-15
- note: Author-maintained explanatory article; used as supplemental intuition, not primary equation source.

### Triodes at Low Voltages (Merlin Blencowe PDF)
- url: <https://valvewizard.co.uk/Triodes_at_low_voltages_Blencowe.pdf>
- type: theory
- local_copy: `theory/blencowe_triodes_low_voltage.pdf`
- status: active
- added_on: 2026-03-15
- note: Downloaded successfully from Valve Wizard site; supplemental reference.

### Next Electronics — Harmonic Distortion in Amplifiers Tutorial
- url: <https://next.gr/tutorials/audio-electronics/harmonic-distortion-in-amplifiers-tutorial>
- type: theory
- local_copy: `theory/next_electronics_harmonic_distortion.html`
- status: updated
- added_on: 2026-03-05
- updated_on: 2026-04-03
- note: |
    THD = sqrt(V2²+V3²+...)/V1. IMD from Taylor series: a2 generates 2nd harmonic,
    a3 generates 3rd harmonic. Push-pull cancels even harmonics by symmetry.
    The stored copy is the page itself (16 sections: THD, IMD, Taylor series,
    measurement techniques, linearization, amplifier topologies); figures are
    referenced, not embedded, so diagrams need the live site.

### SMPTE RP 120-2005 — Measurement of Intermodulation Distortion in Analog Audio Systems
- url: <https://pub.smpte.org/doc/rp120/20050406-pub/rp0120-2005_stable2015.pdf>
- type: documentation
- local_copy: `theory/smpte_rp120_2005_intermodulation.pdf`
- status: downloaded
- added_on: 2026-12-26
- role: what the two-tone intermodulation figure is
- note: Two tones, 60 Hz and 7000 Hz (+/-3 %), the high one 12 dB +/-1 dB below the low one; the peak amplitude of the complex wave is to be told with the result. Section 3: the analyzer "shall be calibrated to provide an indication of percentage modulation of the high-frequency component after removal of the low-frequency component" - so the figure is the depth of the modulation, both side tones of an order over the high tone, and not their mean.

### Audio Precision — More about IMD (Bruce Hofer, 2013)
- url: <https://www.ap.com/news/more-about-imd>
- type: documentation
- local_copy: `theory/audio_precision_hofer_more_about_imd.pdf`
- status: downloaded
- added_on: 2026-12-26
- note: How an analyzer reads the SMPTE figure (the low tone removed, the rest demodulated) and the MOD one, which measures the products of the second and third order one by one and adds them arithmetically: the same figure when the distortion is amplitude modulation alone.

### TubeCad — Cathode Follower Output Stage & Simple Tube Math
- url: <https://tubecad.com/2005/June/blog0049.htm>
- type: theory
- local_copy: `theory/tubecad_cathode_follower.mht`
- status: downloaded
- added_on: 2026-03-05
- note: |
    CF gain = mu*Rk/(ra+(mu+1)*Rk), Zout ≈ ra/(mu+1) ≈ 1/gm.

### VTADiy — Push-Pull Loadline in Class AB
- url: <https://www.vtadiy.com/book/chapter-4-integrated-push-pull-vacuum-tube-amplifier/4-1-output-stage-or-power-stage/4-1-6-push-pull-loadline-in-class-ab/>
- type: theory
- local_copy: `theory/vtadiy_push_pull_loadline_class_ab.mht`
- status: downloaded
- added_on: 2026-03-05
- note: |
    Class A: each tube sees Ra_aa/2. Class AB/B: each tube sees Ra_aa/4.
    PP output power: P = V_aa_pk² / (2*Ra_aa).

### VTADiy — Output Stage (Power Stage) of a Vacuum Tube Amplifier §4.1
- url: <https://www.vtadiy.com/book/chapter-4-integrated-push-pull-vacuum-tube-amplifier/4-1-output-stage-or-power-stage/>
- type: theory
- local_copy: `theory/vtadiy_push_pull_output_stage.mht`
- status: downloaded
- added_on: 2026-08-02
- note: |
    Chapter-level page of the already-indexed §4.1.6 «Push-Pull Loadline in Class AB».
    Covers the output stage
    as a whole: reflected primary impedance, class A vs class AB operation, and why
    each tube sees Ra_aa/2 while both conduct and Ra_aa/4 once the partner cuts off
    (the kink of the impedance).

### Vacuum-tube.eu — Push-Pull Transformer Impedance
- url: <https://www.vacuum-tube.eu/www.voltsecond/Push-Pull_Z/Push-Pull_Pri_Z.html>
- type: theory
- local_copy: `theory/vactube_push_pull_impedance.mht`
- status: downloaded
- added_on: 2026-03-05
- note: |
    Impedance scales with N². Half-primary → (N/2)² = N²/4, so Ra_per_tube = Ra_aa/4.
    Verified PushPullLoadLine.ra_per_tube formula.

### DAFx-23 — A Quadric Surface Model of Vacuum Tubes for Virtual Analog Applications
- url: <https://dafx.de/paper-archive/2023/DAFx23_paper_15.pdf>
- type: theory
- local_copy: `theory/modern_dafx23_quadric_vacuum_tube_model.pdf`
- status: active
- added_on: 2026-03-15
- note: Modern digital tube-modeling reference (virtual analog). Supplemental context, not a primary source for classic closed-form SE/PP equations.

### Aiken Amps — Designing Common-Cathode Triode Amplifiers
- url: <https://www.aikenamps.com/index.php/designing-common-cathode-triode-amplifiers>
- type: theory
- local_copy: `theory/modern_aiken_common_cathode_triode_amplifiers.mht`
- status: downloaded
- added_on: 2026-03-15
- note: Practical explanatory material for common-cathode/load-line design; used as modern secondary reference.

### Aiken Amps — The Last Word on Class A
- url: <https://www.aikenamps.com/index.php/the-last-word-on-class-a>
- type: theory
- local_copy: `theory/aiken_last_word_class_a.mht`
- status: downloaded
- added_on: 2026-08-02
- note: |
    The definition of class A by the current: class A = plate current in
    every output device flows for the full 360 deg of the cycle at full unclipped output.
    Key claims: PP class A gives exactly 2x the power of SE
    class A under the same plate voltage / bias / effective load; the bias METHOD
    (fixed vs cathode) does not determine the class; dissipation is maximal at idle in
    class A and does not rise with signal (unlike AB/B). Basis for `P_A = Iq^2*Ra_aa/2`
    (Iq - quiescent current of ONE tube; with the current of the pair the divisor is 8).

### Rod Elliott (ESP) — Class-A Amplifiers Explained
- url: <https://sound-au.com/class-a.htm>
- type: theory
- local_copy: `theory/sound_au_class_a_amplifiers.html` (text only, figures not stored)
- status: active
- added_on: 2026-08-02
- note: |
    Second, independent statement of the class-A boundary used to cross-check the
    Aiken definition: the amplifier stays in class A only while the signal current
    stays below the idle current, so the class-A power ceiling is fixed by Iq and the
    load, and an amplifier leaves class A long before clipping. Efficiency ceiling
    (25% SE / 50% PP theoretical) and heat-at-idle consequences documented there too.

### Stanford CCRMA — Real-Time Wave Digital Simulation of Cascaded Vacuum Tube Amplifiers
- url: <https://ccrma.stanford.edu/~jingjiez/publications/Real-Time%20Wave%20Digital%20Simulation%20of%20Cascaded%20Vacuum%20Tube%20Amplifiers%20using%20Modified%20Blockwise%20Method.pdf>
- type: theory
- local_copy: `theory/modern_stanford_wdf_cascaded_tube_amplifiers.pdf`
- status: active
- added_on: 2026-03-15
- note: Downloaded successfully on retry; modern wave-digital simulation reference.

### IEEE — A Vacuum-Tube Guitar Amplifier Model Using Long/Short-Term Memory Networks
- url: <https://ieeexplore.ieee.org/document/8479039/>
- type: theory
- local_copy: n/a (landing page only — read online)
- status: not_downloaded
- added_on: 2026-03-15
- note: IEEE landing/metadata page saved locally; full paper PDF access is paywalled in current environment.

### Hafler & Keroes — An Ultra-Linear Amplifier (Audio Engineering, 1951)
- url: <https://rubli.net/classic_amps/files/articles/ulamp/ulamp.htm>
- type: theory
- local_copy: `theory/hafler_keroes_ultralinear_amplifier.mht`
- status: downloaded
- added_on: 2026-03-20
- note: |
    Original 1951 paper defining ultralinear output stage. Screen tap at ~18.5% of plate
    load impedance gives optimal blend of triode (low Zout) and pentode (high power).
    Key finding: IM distortion minimum at narrow band of screen/plate impedance ratio.
    Patent #2710312 (1955). Foundation for Dynaco Mark II and most UL amplifiers.

### Williamson & Walker — Amplifiers and Superlatives (Wireless World, 1952)
- url: <https://www.worldradiohistory.com/UK/Wireless-World/50s/Wireless-World-1952-09.pdf>
- type: theory
- local_copy: `theory/williamson_walker_1952_amplifiers_and_superlatives.pdf` (pp. 357-361 extracted from the full issue)
- status: downloaded
- added_on: 2026-11-21
- note: |
    D. T. N. Williamson and P. J. Walker, "Amplifiers and Superlatives: An Examination
    of American Claims for Improving Linearity and Efficiency", Wireless World,
    September 1952, pp. 357-361. Primary source for the distributed-load output stage
    and for its cathode-coupled ("Acoustical Q.U.A.D.") variant.
    Distributed load (Fig. 1): the screen is tapped on the primary, x = common winding /
    total winding; x = 0 is a tetrode, x = 1 a triode. Fig. 2 (single valve) and Fig. 3
    (push-pull) plot output power, relative gain, output resistance and distortion
    against x. In push-pull, with up to 30 % of the winding common the distortion falls
    faster than the gain; the advantage is small and is lost with imperfect balance.
    Q.U.A.D. circuit (Fig. 4): the common portion of the winding is moved into the
    cathode. For the anode and screen circuits this is identical to Fig. 1; the only
    difference is that the voltage across the common winding is also applied in the
    grid circuit as negative feedback. The screen goes to a decoupled supply point, so
    screen and anode voltages may differ. First introduced in 1945 (footnote 4).
    Appendix (mu = Ea/Eg = gm*Ra, m = Es/Eg, hence Ea/Es = mu/m; screen current in the
    load neglected as "normally less than 10 per cent"):
      distributed load   gain A = [mu*RL/(Ra+RL)] / [1 + x*(mu/m)*RL/(Ra+RL)]
                         Rout   = mu / (gm*(1 + x*mu/m))
      Q.U.A.D. case      gain   = A / (1 + x*A)
                         Rout   = Rout(distributed) / (1 + x*mu'),  mu' = mu/(1 + x*mu/m)
    Figures quoted for the Q.U.A.D. output stage (two KT66): 12 W from a 320 V supply
    with 72 V peak grid-to-grid drive, THD of the stage alone not above 0.7 %, output
    resistance about half the load resistance, 8 dB less overall feedback needed than
    with triodes for the same distortion. The value of x used is not stated.
    Table I, triode-connected / tetrode / distributed load / Q.U.A.D.: efficiency
    27 / 38 / 36 / 36 %, relative power 1 / 1.4 / 1.35 / 1.35, relative distortion just
    below grid current 1 / 2 / 1.5 / 0.5, load-to-output resistance ratio
    2-4 / 0.05-0.1 / 0.5-1 / 2.
    Also states that the 1947 Wireless World amplifier has a triode output stage, and
    names imperfect coupling between the windings (leakage reactance, self-capacitance)
    as the practical limit: response peaks, ringing, oscillation at high frequencies.

### McIntosh & Gow — Description and Analysis of a New 50-Watt Amplifier Circuit (Audio Engineering, 1949)
- url: <https://www.cieri.net/Documenti/Schemi/McIntosh%20-%20Description%20and%20analysis%20of%20a%20new%2050%20watt%20tube%20amplifier%20circuit.pdf>
- type: theory
- local_copy: `theory/mcintosh_gow_1949_new_50w_amplifier_circuit.pdf`
- status: downloaded
- added_on: 2026-11-21
- note: |
    F. H. McIntosh and G. J. Gow, Audio Engineering, December 1949 (scan of the article,
    six pages plus an advertisement page; the whole issue is at worldradiohistory.com,
    Audio-1949-Dec.pdf). Primary source for the unity-coupled output stage (McIntosh
    50W-1, two 6L6-G).
    Problem: in class AB / B the leakage reactance between the two primary halves puts
    a notch in the output wave where conduction passes from one tube to the other; for
    6L6 the ratio of primary inductance to leakage reactance has to be 80,000 to 1 or
    better for 1 % distortion at 20 kc/s with full output down to 20 c/s. Solution: the
    two primaries are wound together bifilar, and each tube has half of its load in
    the plate circuit and half in the cathode circuit.
    Screen: fed so that it sits at plate d.c. potential while staying at the a.c.
    potential of its own cathode - screen-to-cathode voltage is constant and pentode
    efficiency is kept.
    Stated consequences: impedance between the tubes 1000 ohms instead of 4000 (250
    instead of 1000 ohms from either side to ground) - a 4-to-1 reduction that also
    cuts the effect of stray capacitance; "almost the entire gain in this final stage
    is lost by virtue of the feedback resulting from this method of loading".

### Menno van der Veen — Special Coupling Techniques Between the Valves and the Transformer (book chapter 3)
- url: <https://mennovanderveen.nl/images/producten/VDV-2100-CFB-PPS_/2018-11-09_VDV-2100-CFB__CFBH-applications.pdf>
- type: theory
- local_copy: `theory/vanderveen_special_coupling_techniques_ch3.pdf`
- status: downloaded
- added_on: 2026-11-21
- note: |
    Book chapter (pp. 87-136) that the author distributes as the application document
    for his VDV-2100-CFB/H toroidal output transformer; the file does not name the
    book. General model of a push-pull stage whose transformer carries a screen-grid
    winding and a cathode winding, verified against measurements.
    Definitions: x = Nsch/Np (screen winding), Gamma = Nk/Np (cathode winding), both
    relative to the ANODE primary; dVa = change of the anode voltage against ground.
      Vk   = -Gamma*dVa
      Vg1k = Vg1 + Gamma*dVa
      Vg2k = Vg20 + (x + Gamma)*dVa
      Vak  = Va + Gamma*dVa
      Ieff = Ia + x*Ig2 + Gamma*Ik     (eq. 3.1.9, Ik = Ia + Ig2: the current that
                                        drives the anode half-winding)
      ri   = (d Ieff / d Va)^-1 per valve; ri-eff = the two in parallel; the pair
             drives Zaa/4.
    Convention: Gamma is cathode turns over ANODE turns; as a fraction of the total
    (anode + cathode) winding the same tap is Gamma/(1 + Gamma).
    Points of the (x, Gamma) plane: pentode (0, 0); ultralinear (0.33, 0); triode
    (1, 0); CFB with screens on a constant supply (0, 0.1) - "in reality ... still a
    case of screen grid negative feedback", the circuit used by Audio Research;
    "Super Pentode" (-0.33, 0.1), screen positive feedback sized so that Ieff follows
    Ia; CFB + UL (0.33, 0.1); CFB + triode (1, 0.1); unity coupled (-1, 1), screens
    cross-connected to the opposite anodes so that screen-to-cathode voltage stays
    constant.
    Model against measurement, 2 x EL34, Va0 = 450 V, 45 mA per valve, Zaa = 3296 ohm,
    S = 4.53 mA/V (tables 3.2.1 / 3.2.2; calculated / measured, power error 7 %):
      circuit (x, Gamma)            Pmax, W     ri-eff, ohm
      pentode (0, 0)                74 / 74     15700 (measured, model input)
      ultralinear (0.33, 0)         55 / 55     2541 / 2390
      triode (1, 0)                 27 / 27     844 / 840
      (-1, 0.1)                     no values: valve currents rise drastically, test aborted
      Super Pentode (-0.33, 0.1)    78 / 80     1239 / 1230
      CFB (0, 0.1)                  72 / 63     842 / 830
      CFB + UL (0.33, 0.1)          53 / 49     622 / 610
      CFB + triode (1, 0.1)         26 / 27     387 / 400
    With cathode feedback the grid-to-ground drive range is found from the cathode
    swing added to the grid-to-cathode range (0 to -72.4 V here). Unity-coupled example
    (2 x EL34, 450 V, 5 mA idle): the control grid has to swing from +192.9 V to -278 V;
    the drive requirement is named as the one drawback of the circuit.

### Menno van der Veen — Universal System and Output Transformer for Valve Amplifiers (AES 118th Convention, 2005)
- url: <https://www.mennovanderveen.nl/images/onderzoek-ontwikkeling/publicaties/download_3.pdf>
- type: theory
- local_copy: `theory/vanderveen_aes6347_universal_system_2005.pdf`
- status: downloaded
- added_on: 2026-11-21
- note: |
    AES Convention Paper 6347, author's manuscript. Places valve output stages in one
    system by where local feedback is applied - at the screen grid (fixed supply,
    ultralinear tap, triode) and at the control grid through a cathode winding - for
    single-ended, push-pull and paralleled push-pull stages. Twenty circuits built
    around one universal toroidal transformer and EL34 valves; Table 4 gives measured
    power, bandwidth, output impedance and gain for each (column alignment is lost in
    the text layer - read the numbers from the page image). Names: push-pull pentode
    with positive screen feedback plus cathode feedback = "Super Pentode", push-pull
    ultralinear plus cathode feedback = "Super Triode". No formulas; the mathematical
    model is in the author's book chapter on special coupling techniques.

### Keith Snook — QUAD II Valve Power Amplifier (schematic 11175, output transformer data)
- url: <https://keith-snook.info/quad-ii-valve-power-amplifier.html>
- type: documentation
- local_copy: `theory/snook_quad_ii_valve_power_amplifier.html` (text only, figures not stored)
  (schematic: `theory/quad_ii_schematic_11175_snook.pdf` from <https://keith-snook.info/schematic/QUAD-II-Schematic.pdf>)
- status: downloaded
- added_on: 2026-11-21
- note: |
    Restorer's page on the Acoustical QUAD II (2 x KT66 push-pull, 15 W) and his redraw
    of factory drawing 11175 issue 1. Evidence for how the QUAD II output stage is
    actually wired - a secondary source (dissection and measurement, not factory
    winding data).
    Schematic: both KT66 screens go to the 330 V rail taken after the smoothing choke
    and decoupled by C4 - there is no screen tap on the output transformer. Output
    transformer T1: anode windings X-Y and Y-Z with HT (340 V) at Y; separate cathode
    windings U-V and V-W whose centre V returns to ground through the shared bias
    network R12 180 ohm / C5 (26 V); 65 mA per valve.
    Transformer data from the page: primary sections of about 477 turns each (3 layers
    of about 159), cathode windings a single layer of about 159 turns each, "giving the
    1:9 cathode feedback"; unloaded voltage ratios X-Y = 100 V, Y-Z = 100 V, U-V = 11 V,
    V-W = 11 V. Derived here: cathode / anode turns 1:9 (three 477-turn sections per
    half make 1431 turns - the page does not total them), i.e. the cathode winding is
    0.11 of the anode winding and 0.10 of the total.

### Output transformer datasheet — Vanderveen VDV-2100-CFB-PPS (cathode feedback winding)
- url: <https://mennovanderveen.nl/images/producten/VDV-2100-CFB-PPS_/VDV-2100-CFB-PPS_datasheet-1.pdf>
- type: documentation
- local_copy: `theory/opt_datasheet_vanderveen_vdv2100_cfb_pps.pdf`
- status: downloaded
- added_on: 2026-11-21
- role: one of several catalogue parts kept to show how makers state a cathode feedback winding (there is no common notation)
- note: |
    Toroidal push-pull output transformer, 100 W. Printed: "Primary Impedance Raa =
    1.995 kOhm", "Turns Ratio Np/Ns = 19.977" (19.977^2 x 5 ohm = 1995 ohm, so Raa is
    the ANODE winding), "UL-tap = 33 %", "Cathode Feedback Ratio cfb = 10 %". Both
    percentages are turns relative to the anode primary: the designer's book defines
    x = Nsch/Np and Gamma = Nk/Np.

### Output transformer datasheet — Vanderveen VDV-1070-UC-PPS (unity coupled)
- url: <https://mennovanderveen.nl/images/producten/VDV-1070-UC-PPS/2018-11-09_VDV-1070-UC-PPS_datasheet-1.pdf>
- type: documentation
- local_copy: `theory/opt_datasheet_vanderveen_vdv1070_uc_pps.pdf`
- status: downloaded
- added_on: 2026-11-21
- note: |
    Unity-coupled toroidal push-pull transformer, 70 W. Printed: "Raa = 4 kOhm",
    "Turns Ratio Np/Ns = 28.284" (28.284^2 x 5 ohm = 4000 ohm), "UL-tap = -100",
    "Cathode Feedback Ratio cfb = 100 %". Here the printed impedance is the EFFECTIVE
    load of the anode and cathode windings together - the designer's book gives the
    same part as Zaa = Zkk = 1000 ohm with a 4000 ohm effective load - while the
    percentages stay relative to the anode winding. (Value and unit columns are
    shifted against each other in the PDF text layer.)

### Output transformer datasheet — Lundahl LL1620CFB (cathode feedback)
- url: <https://www.lundahltransformers.com/wp-content/uploads/datasheets/1620CFB.pdf>
- type: documentation
- local_copy: `theory/opt_datasheet_lundahl_ll1620cfb.pdf`
- status: downloaded
- added_on: 2026-11-21
- note: |
    C-core push-pull output transformer, sheet revision R150220. "One primary winding
    on each coil has been split in half to support Push-Pull Cathode Feedback
    applications with 25% feedback." In the connection diagram each valve has one full
    plus one half winding in the anode and one half winding in the cathode
    (1.5 : 0.5), so the 25 % is the cathode share of the TOTAL primary (one third of
    the anode winding), and the primary load impedance of the regular LL1620 sheet
    belongs to the anode and cathode windings together.

### Output transformer datasheet — Lundahl LL2785B (CFB winding)
- url: <https://hificollective.co.uk/sites/default/files/2025-03/2785B.pdf>
- type: documentation
- local_copy: `theory/opt_datasheet_lundahl_ll2785b.pdf`
- status: downloaded
- added_on: 2026-11-21
- note: |
    Single-ended output transformer for the 300B, sheet revision R250311 (distributor
    copy). "3.4k : 5,8 ohms with 16 ohms / 7% CFB winding": separate windings for an
    optional cathode feedback connection, stated both as an impedance and as a
    percentage. sqrt(16/3400) = 6.9 %, so the percentage is turns relative to the
    3.4k primary. Turns ratio 104:4 (5 ohm) and 104:5 (8 ohm).

### Output transformer data — Sowter U066 (multi-purpose, cathode feedback winding)
- url: <https://www.sowter.co.uk/specs/8774.htm>
- type: documentation
- local_copy: `theory/opt_datasheet_sowter_u066.htm`
- status: downloaded
- added_on: 2026-11-21
- note: |
    Push-pull transformer "for experimenters", 20 W. Primary connectable for an RLa-a
    of about 10k or 5k; optional cathode windings; screen taps 33 / 50 / 66 %. The
    cathode winding is printed as "Ratio Tertiary/Primary": 6 % in the 10k connection,
    12 % in the 5k connection - turns relative to the anode primary. Cites Williamson
    and Walker, AES Journal, April 1954, vol. 2 no. 2, for the "super ultra linear"
    connection.

### Output transformer data — Softone RW-40-5 (cathode feedback winding)
- url: <https://softone.a.la9.jp/english/RW-40-5/RW-40-5.htm>
- type: documentation
- local_copy: `theory/opt_datasheet_softone_rw40_5.htm`
- status: downloaded
- added_on: 2026-11-21
- note: |
    Single-ended / push-pull output transformer, 40 W, primary 3,000 or 5,000 ohms with
    UL taps, secondary 4 and 8 ohms. The cathode feedback winding is printed as an
    impedance only: "cathode feedback winding 16 ohms X 2" (the "3rd." winding, 0 to
    16 ohms). No percentage is given; against the 5,000 ohm primary a 16 ohm winding
    is sqrt(16/5000) = 5.7 % of the turns.

### Output transformer data — Toroidy TTG-CFB4000PP (cathode feedback windings)
- url: <https://sklep.toroidy.pl/en_US/p/-TTG-CFB4000PP-Tube-output-CFB-transformer-4kOhm-Cathode-Feedback-Push-pull/657>
- type: documentation
- local_copy: n/a
- status: not_downloaded
- added_on: 2026-11-21
- note: |
    Shop page, no datasheet file offered (accessed 2026-11-21). Printed: "Primary
    Impedance 4 kOhm", "Turns Ratio (Np:Ns) 31,62:1 (4 ohm), 22,36:1 (8 ohm)" - the
    4 kOhm is the anode winding; "Ultralinear tap 33%"; "CFB Windings 10% Ra". The
    last figure is not explained on the page. Read as an impedance (10 % of Ra =
    400 ohm cathode to cathode) it means 31.6 % of the anode turns; read as turns it
    means 10 %. No winding diagram is published to settle it.

### RCA Receiving Tube Manual, RC-30 (1975)
- url: <https://archive.org/details/RCA_RC-30_1975>
- type: theory
- local_copy: `theory/rca_receiving_tube_manual_rc30.pdf`
- status: active
- added_on: 2026-03-20
- note: |
    ~760 pages. Comprehensive tube data, application notes, circuit examples.
    Relevant sections: resistance-coupled amplifier data (gain/bandwidth tables),
    tube noise characteristics, maximum ratings and derating curves,
    class A/AB/B operating conditions, efficiency calculations.
    Tube life and testing (added 2026-11-17): "Electron Tube Testing" section (pp. 100-103)
    - emission falls as the tube wears out, yet coated cathodes often operate
    satisfactorily after the emission has fallen far below the original value; tubes
    reading abnormally high are as suspect as low ones; tester conditions and limits are
    set by the tester maker independently of the tube manufacturer and of the
    application, and a tester "cannot be looked upon as a final authority" - an operating
    test in the application is the best indication. "Installation" section (p. 81) - low
    heater voltage limits emission and may reduce tube life, high heater voltage
    evaporates cathode material and shortens it.

### Mullard — Circuits for Audio Amplifiers (1963)
- url: <https://www.worldradiohistory.com/BOOKSHELF-ARH/Circuits-For-Audio-Amplifiers-Mullard-1963%20.pdf>
- type: theory
- local_copy: `theory/mullard_circuits_for_audio_amplifiers_1963.pdf`
- status: active
- added_on: 2026-03-20
- note: |
    Iconic Mullard application book. Contains 5-10, 5-20, 3-3 amplifier designs.
    Phase splitter circuits (cathodyne, long-tail pair), ultralinear output stages,
    NFB design with stability analysis, practical component selection.
    Primary reference for complete amplifier design workflow.

### Valve Wizard — Cathodyne Phase Inverter (Merlin Blencowe)
- url: <https://valvewizard.co.uk/cathodyne.html>
- type: theory
- local_copy: `theory/blencowe_valvewizard_cathodyne.mht`
- status: downloaded
- added_on: 2026-03-20
- note: |
    Cathodyne gain: A = mu*R / (ra + R*(mu+2)), approx mu/(mu+2) ~ 0.95.
    Differential Zout ~ 2/gm (balanced), common-mode Zout_a ~ Ra, Zout_k ~ 2/gm.
    Overdrive behavior, grid stopper trick, DC coupling considerations.

### Valve Wizard — DC Coupled Long-Tailed Pair (Merlin Blencowe)
- url: <https://www.valvewizard.co.uk/dcltp.html>
- type: theory
- local_copy: `theory/blencowe_valvewizard_longtail_pair.mht`
- status: downloaded
- added_on: 2026-03-20
- note: |
    LTP gain = normal stage gain / 2 per output. Balance improved by 10-15% Ra2 > Ra1.
    Tail resistor approximates constant current source. Zout (equal load) = Ra || ra.
    Design procedure: choose tail voltage (25-30% HT), bias, Ra, Rk(tail).

### VTADiy — Global Negative Feedback in Vacuum Tube Amplifier
- url: <https://www.vtadiy.com/book/chapter-4-integrated-push-pull-vacuum-tube-amplifier/4-4-global-negative-feedback/>
- type: theory
- local_copy: n/a (formulas are images — read online)
- status: not_downloaded
- added_on: 2026-03-20
- note: |
    Afb = A / (1 + β*A). THD reduction factor = 1 / (1 + β*A).
    Zout reduction same factor. Bandwidth extension.
    Stability: phase margin, step network compensation (Csn || R1).
    Loop gain A*β < 1 at 180° phase shift frequency.

### MIT — Johnson Noise and Shot Noise (D.V. Perepelitsa, 2006)
- url: <https://web.mit.edu/dvp/Public/noise-paper.pdf>
- type: theory
- local_copy: `theory/mit_noise_johnson_shot.pdf`
- status: active
- added_on: 2026-03-20
- note: |
    Shot noise: I_rms = sqrt(2*e*I_dc*BW). Johnson noise: V^2 = 4*R*k*T*BW.
    Experimental verification of Boltzmann constant and electron charge.
    Used as theoretical foundation for tube amplifier noise floor estimation.

### Carniti et al. — Extending the Rosenstark Method (Electronics, 2025) [Rosenstark2025]
- url: <https://www.mdpi.com/2079-9292/14/8/1558>
- type: theory
- local_copy: `theory/modern_rosenstark_feedback_2025.pdf`
- status: active
- added_on: 2026-03-20
- note: |
    Open-access 2025 paper. Extends Rosenstark method to unify gain, frequency response,
    input/output impedance, and noise evaluation in feedback amplifiers. Eliminates need
    for Blackman's theorem or circuit simplifications. Handles multiple feedback loops
    and parasitic elements. Directly applicable to global NFB analysis in tube amps.

### DAFx 2022 — Neural Network WDF Tube Modeling [DAFx22]
- url: <https://dafx.de/paper-archive/2022/papers/DAFx20in22_paper_13.pdf>
- type: theory
- local_copy: `theory/modern_dafx22_neural_wdf_tube.pdf`
- status: active
- added_on: 2026-03-20
- note: |
    Neural networks inside wave digital filters for multiport tube nonlinearities.
    Activation function selection affects distortion characteristics.
    Complementary to DAFx23 quadric model and Stanford WDF approaches.

### Analog Ethos — Screen Voltage and Ultralinear Mode (2024)
- url: <https://www.analogethos.com/post/screen-ultralinear>
- type: theory
- local_copy: `theory/modern_analogethos_ultralinear.mht`
- status: downloaded
- added_on: 2026-03-20
- note: |
    Modern practical explanation of triode/pentode/UL modes. Screen tap ~40-45%.
    Part of comprehensive "Tube Amplifiers Explained" series (Parts 1-10+).

### SB-LAB — Negative Feedback and Zero Feedback in Tube Amplifiers (Bianchini, 2025)
- url: <https://www.sb-lab.eu/en/negative-feedback-and-zero-feedback-in-tube-amplifiers-my-position/>
- type: theory
- local_copy: `theory/modern_sblab_nfb_position_2025.mht`
- status: downloaded
- added_on: 2026-03-20
- note: |
    Experienced practitioner's position on NFB debate. Covers: benefits of moderate NFB
    (damping factor, noise, linearity), zero-NFB myths vs reality, stability criticalities
    (phase margin, bandwidth, compensation), practical trade-offs with speaker types.

### SB-LAB — Why Ultralinear in SE Designs Is a Mistake (Bianchini, 2025)
- url: <https://www.sb-lab.eu/en/the-great-myth-debunked-why-ultralinear-in-single-ended-designs-is-a-mistake/>
- type: theory
- local_copy: `theory/modern_sblab_ul_se_myth_2025.html`
- status: active
- added_on: 2026-03-20
- note: |
    Critical analysis of UL in SE topology. Argues UL is effective only in PP designs
    due to cancellation of even harmonics; in SE, UL can increase odd-order distortion
    without the benefit of push-pull cancellation. Important design caveat.

### Cascade Tubes — EL84 SE-UL Optimization (2024)
- url: <https://www.cascadetubes.com/2024/04/26/more-thoughts-on-the-el84-se-ul-optimization/>
- type: theory
- local_copy: `theory/modern_cascadetubes_el84_ul_2024.mht`
- status: downloaded
- added_on: 2026-03-20
- note: |
    Experimental EL84 UL optimization: optimal plate voltage, tap %, bias.
    Finding: beam power vs screen pentode structural differences significantly
    affect UL behavior. EL84 should not exceed 275V plate. Uses Edcor GXSE10-5K
    with 40% tap. Part of series covering 6V6, 6L6, EL84.

### Dempwolf & Zölzer — A Physically-Motivated Triode Model (DAFx-11, 2011)
- url: <https://dafx.de/paper-archive/2011/Papers/76_e.pdf>
- type: theory
- local_copy: `theory/dempwolf_dafx11_triode_model.pdf`
- status: active
- added_on: 2026-03-24
- note: |
    Original Dempwolf triode model paper. Cathode current Ik = G·(ln(1+exp(C·(Va/µ+Vg)))/C)^γ,
    grid current Ig = Gg·(ln(1+exp(Cg·Vg))/Cg)^ξ + Ig0, plate current Ia = Ik − Ig.
    8 parameters (G, µ, γ, C, Gg, ξ, Cg, Ig0). Published fits for 12AX7 (3 specimens).
    Key advantage over Koren: smooth grid current, current conservation by construction.
    Known limitation: poor Region A behavior at low Va (addressed by a Kvb_t extension in the Dempwolf v2 variant).

### Dunkel et al. — Fender Bassman 5F6-A WDF Case Study (DAFx-16, 2016)
- url: <https://www.dafx.de/paper-archive/2016/dafxpapers/37-DAFx-16_paper_53-PN.pdf>
- type: theory
- local_copy: `theory/dunkel_dafx16_bassman_wdf.pdf`
- status: active
- added_on: 2026-03-24
- note: |
    Wave digital filter implementation of Fender Bassman using Dempwolf triode model.
    Confirms 12AX7 parameters from original Dempwolf paper. Reference C++ implementation
    available in RT-WDF library (github.com/RT-WDF/rt-wdf_lib).

### Reefman — Spice Models for Vacuum Tubes Using the uTracer (Theory.pdf, 2016)
- url: <https://www.dos4ever.com/uTracer3/Theory.pdf>
- type: theory
- local_copy: `theory/reefman_utracer_spice_theory.pdf`
- status: active
- added_on: 2026-03-24
- note: |
    50-page paper by Derk Reefman (2016-01-24). Defines Derk (true pentode) and DerkE (beam tetrode)
    models with physically-motivated current splitting, constant space charge principle, secondary emission
    (Psec), variable-mu pentodes, and hexode/heptode models. Key equations: Ip,Koren with √(Kvb+Vg2²),
    Derk Ig2 = Ip/Kg2·(1+αs/(1+βVa)), DerkE Ig2 = Ip/Kg2·(1+αs·exp(-(βVa)^1.5)).
    Companion software: ExtractModel, utMax. Several ideas adopted into Dempwolf Extended v2.

### Norman Koren — Improved Vacuum Tube Models for SPICE Simulations (1996)
- url: <https://www.normankoren.com/Audio/Tubemodspice_article.html>
- type: theory
- local_copy: `theory/koren_improved_tube_models_article.mht`
- status: downloaded
- added_on: 2026-02-26
- updated_on: 2026-03-24
- note: |
    Full article with Koren model equations. Triode: E1=(Va/Kp)·ln(1+exp(Kp·(1/µ+Vg/√(Kvb+Va²)))),
    Ia=2·E1^Ex/Kg1. Pentode: E1 with Vg2, Ia·arctan(Va/Kvb). Known issues (per Reefman):
    Kg1/Kp correlation, Ig2 independent of Va, pentode-as-triode inconsistency.
    Companion page with parameter tables saved as koren_improved_tube_models.html.

### uTracer page 14 — ExtractModel and SPICE models
- url: <https://www.dos4ever.com/uTracer3/uTracer3_pag14.html>
- type: documentation
- local_copy: n/a (needs the live site — read online)
- status: not_downloaded
- added_on: 2026-03-24
- note: Ronald Dekker's uTracer page with SPICE subcircuits for Koren/Derk/DerkE models. Equations in Theory.pdf.

### TubeLib.inc — ExtractModel SPICE library
- url: <https://www.dos4ever.com/uTracer3/TubeLib.inc>
- type: data
    the planned `data/extractmodel_params.json` extract was never created)
- local_copy: `data/TubeLib.inc`
- status: downloaded
- added_on: 2026-03-24
- note: |
    213 SPICE subcircuits (164 unique tubes) fitted by ExtractModel (Reefman, Jan 2016).
    Subcircuit types (9): TriodeK (98), BTetrodeD (23), BTetrodeDE (18), DiodeK (31),
    PenthodeD (8), PenthodeDE (4), PenthodeVD (3), PenthodeVDE (4), HepthodeD (10).
    Contains Derk/DerkE parameters for EL84, EL34, 6L6GC, KT88, EF86, etc.

### White Cottage — Valve Modelling
- url: <https://whitecottage.org.uk/guitar-and-audio/valve-modelling/>
- type: theory
- local_copy: n/a (equations are images — read online)
- status: not_downloaded
- added_on: 2026-03-24
- note: |
    Detailed presentation of Derk/DerkE equations with extended knee functions:
    g(Va) = exp(-(β(1-αVg1)Va)^γ), h(Va) = exp(-(ρ(1-τVg1)Va)^θ).
    Adds Vg1-dependent knee parameters (α, γ, ρ, τ, θ) not in original Reefman paper.

### Rod Elliott (ESP) — Valves: Distortion and Intermodulation
- url: <https://sound-au.com/valves/thd-imd.html>
- type: theory
- local_copy: `theory/sound_au_valves_thd_imd.mht`
- status: downloaded
- added_on: 2026-04-03
- note: |
    Comprehensive overview of THD and IMD in tube amplifiers. Key findings:
    2nd harmonic never exists in isolation; asymmetrical clipping (SE) produces ~2.5 dB
    more IMD than symmetrical (PP). Practical FFT-based verification methodology using
    two-tone (1 kHz + 1.1 kHz) test. Challenges "even harmonics sound nice" myth.

### DIY Audio Projects — Of Loadlines, Power Output and Distortion
- url: <http://diyaudioprojects.com/mirror/members.aol.com/sbench102/po-dis.html>
- type: theory
- local_copy: `theory/diyaudioprojects_loadlines_power_distortion.mht`
- status: downloaded
- added_on: 2026-04-03
- note: |
    Classic graphical method for deriving distortion from load lines. 5-point
    selected-ordinate method: HD2 = 75*(Ia+Ie-2*Ic)/(Ia+Ib-Id-Ie),
    HD3 = 50*(Ia-2*Ib+2*Id-Ie)/(Ia+Ib-Id-Ie). Power: Po = (Ve-Va)^2/(8*Rload).
    Transfer characteristic construction from tube curves. Confirms RDH formulas.

### Kenny Peng — Chebyshev Polynomials and Harmonics (2022)
- url: <https://kennypeng.com/2022/06/18/chebyshev_harmonics.html>
- type: theory
- local_copy: `theory/kennypeng_chebyshev_harmonics.mht`
- status: downloaded
- added_on: 2026-04-03
- note: |
    Mathematical relationship between Chebyshev polynomials and harmonic distortion.
    Key identity: T_n(cos x) = cos(nx). Recurrence: T_n(x) = 2x*T_{n-1}(x) - T_{n-2}(x).
    T2 = 2x²-1, T3 = 4x³-3x, T4 = 8x⁴-8x²+1. Waveshaper synthesis via weighted
    Chebyshev sum. Limitation: precise only with cosine inputs in [-1,1].

### Power Electronics News — QSPICE FFT Analysis (Part 10)
- url: <https://www.powerelectronicsnews.com/qspice-fft-analysis-part-10/>
- type: theory
- local_copy: n/a
- status: failed
- added_on: 2026-04-03
- note: |
    How SPICE performs .FOUR analysis — DFT on simulated waveform.
    Download failed: connection timeout on repeated attempts (2026-04-03).

### Lynn Olson — The Sound of the Machine: Hidden Harmonics behind THD (Milbert)
- url: <https://milbert.com/articles/Lynn_Olsen_THD>
- type: theory
- local_copy: `theory/milbert_lynn_olson_thd.mht`
- status: downloaded
- added_on: 2026-04-03
- note: |
    Practical analysis of THD measurement limitations for tube amplifiers.
    Crowhurst analysis: feedback creates harmonics up to 81st order from pure 2nd-harmonic
    source. Triodes have lowest distortion with rapid upper-harmonic fall-off.
    Music genre affects distortion perception (sparse vs dense spectra).
    Transformer coupling gives smoothest harmonic fall-off.

### Cerdeira et al. — Integral Function Method for Harmonic Distortion (2004)
- url: n/a (paper: Solid-State Electronics 48, 2004)
- type: theory
- local_copy: n/a
- status: not_downloaded
- added_on: 2026-04-03
- note: |
    Paywalled academic paper. Integral Function Method (IFM) for determination of
    nonlinear harmonic distortion without requiring explicit Taylor series coefficients.
    Relevant as alternative analytical approach to selected-ordinate methods.

### AES E-Library — Distortion Analysis Using SPICE
- url: n/a (AES E-Library, paywalled)
- type: theory
- local_copy: n/a
- status: not_downloaded
- added_on: 2026-04-03
- note: |
    Paywalled AES paper on SPICE FFT internals for distortion analysis.
    Documents how SPICE .FOUR directive performs DFT on simulated time-domain waveforms
    to extract harmonic amplitudes and compute THD.

### Analog Devices MT-053 — Op Amp Distortion: HD, THD, THD+N, IMD, SFDR
- url: n/a (Analog Devices tutorial MT-053)
- type: theory
- local_copy: n/a
- status: not_downloaded
- added_on: 2026-04-03
- note: |
    Analog Devices tutorial on distortion metrics. Taylor series derivation of
    individual harmonic distortion components: HD2 = (1/2)*a2*A/a1,
    HD3 = (1/4)*a3*A²/a1. Defines THD, THD+N, IMD, SFDR with measurement context.
    Available from Analog Devices website but not downloaded due to access restrictions.

## Tube SPICE Model Sources (reference coefficient sets)

### Koren Original Library (Tube.lib, Tube97.lib, tube1.lib)
- url: <https://www.normankoren.com/Audio/Tubemodspice_article.html> (author page)
- type: data
- local_copy: `spice_models/koren/`
- status: downloaded
- added_on: 2026-04-06
- note: |
    Norman Koren's original tube SPICE models (1996-2001). Contains 300B, 2A3, 6550,
    6L6GC, KT88, EL34, 12AX7, 12AU7, 12AT7, 6SN7, 6SL7, 6AN8, 6C33C, 6DJ8.
    Primary source of published Koren coefficient sets.
    See also errata.txt for corrected capacitance values.
    CAVEAT: the library contains NO EL84 set — an EL84 row attributed to it is a
    misattribution. Any EL84 Koren set claiming this library as its provenance is
    in fact derived (typically templated from EL34), not published here.

### Koren_Tubes extended library — Suusi Malcolm-Brown 2008 (incl. EL84)
- url: https://polonai.se/audiofreaks/Koren_Tubes.txt
- type: data
- local_copy: `spice_models/Koren_Tubes_SuusiMB_2008.txt`
- status: downloaded
- added_on: 2026-07-06
- note: |
    Extension of Norman Koren's library (Suusi Malcolm-Brown, May-June 2008,
    160 subcircuits). The only PUBLISHED Koren EL84 set found so far, credited to
    the Mullard data sheet: MU=21.29 EX=1.240 KG1=401.7 KG2=4500 KP=111.04
    KVB=17.9 VCT=0 RGI=1000. KVB=17.9 agrees independently with a Koren fit to
    measured EL84 curves (17.9) and with datasheet calibration (kvb about 16-24).
    NB the set runs hot in the grid region (Iq(300,-11,300)=39.9 mA vs 36 mA on
    the data sheet; at -14.7 V cutoff 13.3 mA vs 7.5 mA): the knee is closer to
    the data sheet than in templated sets, the grid region is worse.

### Tube_IM.lib — Next-Tube (Eugene Karpov) tube library, 2007 vintage
- url: <https://next-tube.com/libs.php> (author's model-library page; the exact file URL
  used on 2026-04-06 was not captured and the site returns 403 to scripted fetches)
- type: data
- role: reference SPICE models: cross-check of Koren coefficients for Soviet tube types
- local_copy: `data/Tube_IM.lib`
- status: downloaded
- added_on: 2026-08-02
- note: |
    2177-line SPICE library, 116 subcircuits, internally dated 29.03.07 (74 624 B,
    MD5 `7c3204156e25ab5d1bfd18aa580effb1`). Same `Tube_IM.lib` that Next-Tube ships
    inside its own archives — provenance established 2026-08-03 by matching the file
    name AND the five in-file section headers: «*Norman Koren library», «*Duncan Munro
    library», «*Eugene V. Karpov library / For tubes manufactured in USSR», «*Mithat
    Konar library», and models «courtesy of Robert Casey, WA2ISE». The copy kept
    here is an
    intermediate revision of that lineage: PSlib.zip carries the 2001/2002 PSpice
    version (20 241 B, 26 subcircuits), Tube_ORCAD.zip the 2024 version updated by
    GaLeX with Reefman/dos4ever/Bartola models (123 082 B, 210 subcircuits) — both
    kept under `spice_models/next_tube/`, see the «Next-Tube SPICE libraries»
    entry above. NB the file name's «IM» is NOT Adrian Immler: his models
    postdate this file and use his own generic triode model, not Koren's.
    Value over the original Koren set: Soviet/Russian types absent there (6S33S, 6S19P, 6N6P, 6N23P, 6N30P-DR, 6E5P,
    6P14P/EL84, 6P15P, 6P18P, 6F3P, 6F12P, 6J32P, 6J38P, 6P36S, 6S45P-E and others),
    many with separate _T triode-connected variants. Comment header warns that Cyrillic
    «S»/«P» are transliterated (6S33S = 6C33C).
    CAVEAT: the file is community-circulated and its author/publication URL was not
    captured when it was saved; treat parameters as unverified reference material, not
    as a citable source.

### chanmix51 LTspice Tube Models (845)
- url: https://gist.github.com/chanmix51/6947361
- local_copy: n/a
- status: referenced
- added_on: 2026-04-06
- note: |
    Community SPICE models for 845, 300B, 2A3 in LTspice format.
    845 model: MU=5.355, EX=1.5, KG1=6323, KP=85.64, KVB=65.8 (Koren-equation fit).

### Bartola Valves GU-50 SPICE Model
- url: https://www.bartola.co.uk/valves/2023/03/13/gu-50-spice-model/
- local_copy: n/a
- status: referenced
- added_on: 2026-04-06
- note: |
    Ale Moglia (Bartola Valves) GU-50 Koren model, created 4-Jun-2016.
    Pentode mode: MU=6.26, EX=1.296, KG1=380.1, KG2=92411.5, KP=22.3, KVB=437.3.
    Triode mode: MU=6.18, EX=1.38, KG1=448.2, KP=22.3, KVB=700.
    Note: KG2=92411.5 is very high.

### diyAudio Community Models (KT120, KT150, 211)
- url: https://www.diyaudio.com/community/threads/pentode-spice-models-for-kt120-kt150.383522/
- local_copy: `spice_models/diyaudio_kt120_kt150_thread.mht`
- status: downloaded
- added_on: 2026-04-06
- note: |
    Community-fitted Koren pentode models for KT120 and KT150.
    KT120: MU=9.14, EX=1.35, KG1=612.3, KG2=4500, KP=31.40, KVB=20.0.
    KT150: MU=10.77, EX=1.35, KG1=475.4, KG2=886.91, KP=28.6, KVB=14.23.
    211: MU=12.0, EX=1.458, KG1=3928.74, KP=451.14, KVB=249.72 (GE VT4C).
    The thread page is archived here; earlier fetch attempts were refused (403), a
    later one succeeded, so the copy may not be reproducible from that URL.

## Optimization Method Sources (operating-point optimizer research)

### SciPy — differential_evolution reference
- url: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html>
- type: theory
- local_copy: `optimization/opt_scipy_differential_evolution.html`
- status: downloaded
- added_on: 2026-06-30
- note: |
    Key facts: `vectorized=True` passes the WHOLE population
    (S, N) to the objective in one call (numpy batch eval, kills interpreter overhead);
    `workers=-1` parallelizes via multiprocessing; `init='sobol'|'latinhypercube'`
    (Sobol covers space better than LHS per docs); `integrality` mask; constraints via
    `NonlinearConstraint` (feasibility-ranked selection); `callback` returning True or
    raising StopIteration halts the run (maps 1:1 onto a cancellation-polling
    callback);
    `polish=True` runs L-BFGS-B (or trust-constr with constraints) on the best member.
    Default popsize=15 → 15·4=60 members for a 4-parameter problem.

### SciPy — direct (DIRECT / DIRECT_L) reference
- url: <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.direct.html>
- type: theory
- local_copy: `optimization/opt_scipy_direct.html`
- status: downloaded
- added_on: 2026-06-30
- note: |
    DIRECT = deterministic Lipschitzian global optimization by adaptive hyperrectangle
    subdivision (Jones 1993); scipy default is locally-biased DIRECT_L (Gablonsky &
    Kelley 2001), efficient for problems with few local minima. Box bounds only
    (nonlinear constraints must go through penalty), `callback(xk)` supported but no
    documented early-stop return, maxfun default 1000·N. Deterministic and reproducible —
    attractive replacement for the fixed grid, but single-objective and awkward for
    Pareto-front generation.

### Martins & Ning — Engineering Design Optimization, Multiobjective chapter
- url: <https://mdobook.github.io/html/multiobj/>
- type: theory
- local_copy: `optimization/opt_mdobook_multiobjective.mht`
- status: downloaded
- added_on: 2026-06-30
- note: |
    Textbook (open web edition) guidance: weighted-sum cannot reach nonconvex Pareto
    regions and gives nonuniform spacing; epsilon-constraint reveals nonconvex portions,
    epsilon values map intuitively to objective magnitudes (e.g. "min THD s.t.
    Pout >= P_k" for a ladder of P_k) — directly matches a THD-vs-Pout front;
    NBI gives most uniform spacing at more implementation complexity; evolutionary
    (NSGA-II) recommended when a gradient-free method already fits the single-objective
    problem — whole front in one run, best with many design vars / discrete spaces.

### pymoo — NSGA-II documentation
- url: <https://pymoo.org/algorithms/moo/nsga2.html>
- type: theory
- local_copy: `optimization/opt_pymoo_nsga2.mht`
- status: downloaded
- added_on: 2026-06-30
- note: |
    Reference NSGA-II implementation (non-dominated sorting + crowding-distance
    survival, binary tournament). Handles constraints via feasibility dominance.
    Would replace grid+Pareto-collection in one algorithm, BUT: new heavy dependency
    (pymoo pulls cma, autograd etc.), and for a 4-parameter problem with ms-cheap
    evals a vectorized grid/DE + epsilon-constraint refinement achieves the same
    front without the dependency. Parked unless objective count grows (>2).

### Gavana — Global Optimization Benchmarks (2021)
- url: <http://infinity77.net/go_2021/>
- type: theory
- local_copy: `optimization/opt_gavana_global_optimization_benchmarks.mht`
- status: downloaded
- added_on: 2026-06-30
- note: |
    Large benchmark (thousands of low-dimensional test functions, 2-6 vars — same
    regime as a 4-parameter problem) of 13 global optimizers under hard evaluation
    budgets
    (100..2000, 5000, 10000). At NF=2000: BiteOpt 83.4%, MCS 82.0%, DE 75.4%,
    CRS2 73.4%, DIRECT 72.5%, DualAnnealing 72.4%, SHGO 69.8%, BasinHopping 64.7%.
    Takeaway: scipy DE / DIRECT / DualAnnealing are all competitive; with tiny
    budgets (~100 evals) MCS/SHGO/DualAnnealing/AMPGO solve 35-45% of problems.
    Index page + rankings summarized here; sub-pages not mirrored.

### Brochu, Cora, de Freitas — A Tutorial on Bayesian Optimization of Expensive Cost Functions (2010)
- url: <https://arxiv.org/pdf/1012.2599>
- type: theory
- local_copy: `optimization/opt_brochu_bayesian_optimization_tutorial.pdf`
- status: downloaded
- added_on: 2026-06-30
- note: |
    Canonical BO tutorial. BO's premise: objective is EXPENSIVE (seconds-minutes per
    eval), so it is worth spending O(n^3) GP posterior updates + acquisition-function
    optimization per point to minimize the number of samples. A load-line objective
    costs ~0.1-5 ms (numpy load line + 5-point/Chebyshev HD), so GP overhead per
    suggestion
    (>> objective cost) makes BO strictly slower than vectorized sampling. Registered
    as the standard citation for this negative decision (also applies to Optuna TPE).

### Crowhurst — Understanding Hi-Fi Circuits (Gernsback No. 64, 1957)
- url: <https://www.worldradiohistory.com/Archive-All-Audio/Archive-Audio-Collection/Gernsback-64-Understanding-Hi-Fi-Circuits-1957-Crowhurst.pdf>
- type: theory
- local_copy: `theory/crowhurst_understanding_hifi_circuits_1957.pdf`
- status: downloaded
- added_on: 2026-06-30
- note: |
    Classic Crowhurst text (Ch. 1 "Special output stages", output-load discussion).
    Shows the historical practice: the optimum load is
    found by sliding a load line over measured plate curves and reading distortion
    off selected ordinates — i.e. a 1D/2D manual search around datasheet operating
    points, NOT dense 4D enumeration.

### VTADiy — Power Stage Loadline Calculator
- url: <https://www.vtadiy.com/loadline-calculators/power-stage-calculator/>
- type: theory
- local_copy: n/a (in-browser calculator — use online)
- status: not_downloaded
- added_on: 2026-06-30
- note: |
    Representative of current DIY/CAD practice (also TubeCad, SE Amp CAD, Glassware):
    interactive manual sliders for V+, screen voltage, bias, load; instant redraw;
    distortion estimated on the single user-chosen operating point. No tool found in
    this class performs automatic multi-parameter optimization.

### Clark — Nord Modular book, Ch. 12 Distortion Effects (Chebyshev waveshapers)
- url: <https://cim.mcgill.ca/~clark/nordmodularbook/nm_distortion_effects.html>
- type: theory
- local_copy: `theory/clark_nordmodular_ch12_distortion_chebyshev.mht`
- status: downloaded
- added_on: 2026-06-30
- note: |
    Practical waveshaper treatment of Tn(cos θ) = cos(nθ): driving a static transfer
    curve with a cosine and reading harmonics IS Chebyshev decomposition. Consequence
    for implementations: sampling the transfer curve at cosine-spaced points and
    taking a DCT/FFT
    gives all HD2..HDn in O(N log N) with no least-squares polynomial fit — the
    "chebyshev" HD method can be reimplemented as a DFT of y(cos θ) (identical math,
    ~10x cheaper than polyfit). Complements existing Kenny Peng source.

## External Curve Tracer Formats

### eTracer — Digital Tube Curve Tracer (Essues Technologies)
- url: <https://www.essues.com/etracer/>
- type: documentation
- role: reference for potential future import support
- local_copy: n/a (needs the live site — read online)
- status: not_downloaded
- added_on: 2026-04-10
- note: |
    Commercial digital tube curve tracer by Chris Chang (Essues Co. Ltd., Netherlands).
    Impulse measurement method. Software: Python + NumPy/SciPy/Matplotlib (closed source).
    Export formats: CSV, text, PDF, JPEG, BMP. Config files use `.etd` extension.
    CSV format version 2.0. Header comments starting with `#`:
      `# ETRACER_CSV_FORMAT_VERSION:2.0`
      `# Each curve-set contains 6 rows: [HV1_V HV1_I HV2_V HV2_I NEGV SWEEP_SOURCE]`
      `# SWEEP_SOURCE types: 0:NONE 1:NEGV 2:HV2`
    Comma-delimited. Col 1 = curve-set index (0-based). Remaining cols = data points, nan-padded.
    6 rows per curve-set:
      Row 1: HV1_V (anode voltage, V), Row 2: HV1_I (anode current, mA),
      Row 3: HV2_V (screen/unit2 voltage), Row 4: HV2_I (screen/unit2 current),
      Row 5: NEGV (grid voltage, V, negative), Row 6: Sweep source indicator.
    Pentode: sweep_src=2 → HV2 used as screen grid. Double triodes: unit2 in rows 3-4.
    Sample data (6C4, 300B, EL156 etc.) available on site but requires registration.
    Converter exists: eTracer → uTracer/ExtractModel format (by Chris Chang).

### VT52.com eTracer Data Collection
- url: <http://www.vt52.com/etracer-files>
- type: data
- role: eTracer format reference and test data
- local_copy: `data/etracer_samples/`
  (35 CSV + 35 ETD files)
- status: downloaded
- added_on: 2026-04-10
- note: |
    ZIP archive (165 KB) with tube.cfg (.etd) and CSV scan files for ~35 tubes:
    Russian (4P1L, 6E5P, 6S45P, 6S4P, 6Z9P, etc.), US (10Y, 71, 801A, VT52, 50),
    European (D3a, E180F, E810F, EC8010, EL34, EL84, KC3, RS241).
    CSV format version 2.0, confirmed header:
      `# ETRACER_CSV_FORMAT_VERSION:2.0`
      `# Each curve-set contains 6 rows: [HV1_V HV1_I HV2_V HV2_I NEGV SWEEP_SOURCE]`
    Comma-delimited, col 1 = curve-set index, remaining = data points, nan-padded.
    ETD files = INI-style tube config (pin assignment, heater, sweep ranges, quick test refs).

### matetracer — GNU Octave eTracer Parser (Matthias Brennwald)
- url: <https://github.com/mbrennwa/matetracer>
- type: data
- role: reference: eTracer CSV format reverse-engineering
- local_copy: `data/matetracer.zip`
- status: downloaded
- added_on: 2026-04-10
- note: |
    GNU Octave scripts for reading eTracer CSV files. Key file: `met_read_tube_data.m`.
    Uses `load(file)` — confirms pure numeric CSV (no headers). 6-row grouping per trace.
    Sweep source field determines grid voltage interpretation.
    Same author as pypsucurvetrace (below).

### pypsucurvetrace — Python PSU Curve Tracer (Matthias Brennwald)
- url: <https://github.com/mbrennwa/pypsucurvetrace>
- type: data
- role: reference: alternative curve tracer data format
- local_copy: `data/pypsucurvetrace.zip`
- status: downloaded
- added_on: 2026-04-10
- note: |
    Repository archived here as a zip (9.6 MB). NB the companion DATA repository
    (curvetracedata) exceeds 120 MB and is deliberately NOT archived.
    Python-based curve tracer using lab PSUs. `.DAT` format: `%`-comment header with metadata,
    10 columns space-delimited:
      1-5: PSU1 (anode): Vnom, Inom, Vmeas, Imeas, limiter
      6-10: PSU2 (grid): Vnom, Inom, Vmeas, Imeas, limiter
    Current in Amps (not mA). Sample files in `examples/curvedata/` (6C4, 300B, etc.).

### uTracer .utd Format (Ronald Dekker, dos4ever.com)
- url: <https://www.dos4ever.com/uTracer3/uTracer3_pag5.html>
- type: documentation
- role: reference for potential future import support
- local_copy: n/a (needs the live site — read online)
- status: not_downloaded
- added_on: 2026-04-10
- note: |
    uTracer tube curve tracer data format. Three sub-formats:
    **Measurement Matrix** (8 columns, tab-separated):
      1: Point# within curve, 2: Curve#, 3: Ia (mA), 4: Is (mA),
      5: Vg (setpoint, V), 6: Va (measured, V), 7: Vs (measured, V), 8: Vh (setpoint, V).
    **Block format** (text, human-readable):
      Header: `Vg (V)  Ia (mA)`, then `Va = NNN V`, then Vg/Ia rows.
      One curve per file, single Va value.
    **List format**: sequential per-curve storage.
    Distinction: Vg/Vh = setpoints, Va/Vs = measured values.
    150+ sample .utd files at github.com/rrMacKinnon/Electrona_uTracer/SampleTubeData/.

### AVT5229 — Original Project Documentation (Elektronika Praktyczna 5/2010)
- url: <https://serwis.avt.pl/manuals/AVT5229.pdf>
- type: documentation
- local_copy: `AVT5229_article_EP_5-2010.pdf`
- status: downloaded
- added_on: 2026-04-19
- note: |
    Original article "Miernik lamp elektronowych AVT 5229" in Elektronika Praktyczna 5/2010,
    p. 39+ (multi-part series). Authors: Adam Tatuś & Tomasz Gumny (AVT Korporacja, Poland).
    Describes schematic, PCB, ATmega16 firmware (VTTester), measurement methodology,
    LCD menu, and the built-in catalog of ~100 tubes.
    Kit still sold at sklep.avt.pl/avt5229.html (product listing) and
    https://ep.com.pl/kity/13706-miernik-lamp-elektronowych-avt5229.

### AVT5229 — Vanilla firmware source, v1.16 (official AVT archive)
- url: <https://serwis.avt.pl/files/AVT5229.zip>
- type: data
- local_copy: `AVT5229_vanilla_1.16.zip` (25 451 B, MD5 `0851e6a2f9d3851809465b24edf35c98`)
  — archive contents (verified 2026-08-03):
  `TTesterLCD.c` (53 432 B, 2012-02-23 18:11, MD5 `e6688b4d75a6b711e8d7f416468cfd39`),
  `TTesterLCD.eep` (1 473 B, EEPROM image with factory tube catalog,
  MD5 `e81b85e4f3ebe763f663ab64f6393198`),
  `TTesterLCD.hex` (43 156 B, Intel-HEX flash image,
  MD5 `20340b1960f4adda2919a3bd08cf3955`).
- status: downloaded
- added_on: 2026-04-19
- note: |
    Official vanilla release of VTTester firmware v1.16 from AVT Korporacja archive.
    No UART/RS-232 protocol and no LM19 temperature-sensor support — both present only
    in the fork kept here. `historia.txt`-style changelog inside the source ends at
    `1.16 23/02/2012 dodano lampę 6F6S`. The same archive is byte-identical to the copy
    posted in forum-trioda.pl thread 12209 (attachment id=59201), which is the only
    other public location. Confirmed via agent search (GitHub, elektroda.pl, forum-trioda,
    radiokot and other RU/UA electronics forums, 2026-04-19) that no public community
    fork with UART or LM19-sensor support exists — those extensions are original
    work of the fork kept here, not derived from an external patched source.

### AVT1694 — Przystawka (Companion Adapter, EP 8/2012)
- url: <https://serwis.avt.pl/manuals/AVT1694.pdf>
- type: documentation
- role: reference for original hardware
- local_copy: `AVT1694_article_EP_8-2012.pdf`
- status: downloaded
- added_on: 2026-04-19
- note: |
    "Przystawka do miernika lamp elektronowych" in Elektronika Praktyczna 8/2012, p. 67+.
    Same authors (Tatuś & Gumny). Double-sided PTH PCB 215x65 mm that replaces the
    point-to-point wired tube-socket module of AVT5229 with a single board (mechanical
    stability, easier assembly). Electrically compatible with AVT5229 — not a redesign.
    Kit page: https://sklep.avt.pl/avt1694.html.

### Electrona uTracer Sample Data (rrMacKinnon)
- url: <https://github.com/rrMacKinnon/Electrona_uTracer>
- type: data
- role: reference: 150+ uTracer .utd sample files of 5749 tubes
- local_copy: `data/electrona_utracer_samples.zip`
- status: downloaded
- added_on: 2026-04-10
- note: |
    GitHub repo with 150+ .utd files (Block format) for 5749 tubes.
    All measured at Va=325V, swept Vg from -50 to -2V.
    Useful for testing uTracer import and tube matching features.

## Tube Health / Cathode Emission / Matching Theory

### Emission Labs TB-08 — "The right way to TEST Electron tubes"
- url: <http://www.emissionlabs.com/Articles/TECH-BULLETIN/TB-08-Testing-Emissionlabs-Tubes/testing-eml-index.html>
- type: theory
- local_copy: `theory/eml_tb08_testing_tubes.mht`
- status: downloaded
- added_on: 2026-08-01
- note: |
    Jac van de Walle (Emission Labs / JAC Music). Core claims:
    (1) wear shows as a CHANGE in gm against the tube's own factory value, not as an
    absolute gm number; (2) gm is a function of plate current, so a valid comparison
    requires setting Ug1 until Ia equals the datasheet/factory current and measuring
    gm THERE — fixed-Ug1 testing can be off by 30%; (3) pulse/curve-tracer testers
    read Ia and gm low because the anode never reaches thermal equilibrium, and
    cathode-leakage / grid-current / drift tests are invalid on a cold anode
    (needs ~5 min at full dissipation, ~30 min for drift).
    Site is HTTP-only and breaks TLS negotiation on https — fetch with curl over http.

### Emission Labs — "About Lifetime of our tubes"
- url: <http://www.emissionlabs.com/html/guarantee/About-Lifetime.html>
- type: theory
- local_copy: `theory/eml_about_lifetime.mht`
- status: downloaded
- added_on: 2026-08-01
- note: |
    Manufacturer's numeric wear scale: Ia >= 70% of the tube's OWN factory-test value
    = "good" (stated as the level where the 'good' reading begins on most testers);
    40-70% = often still usable depending on the amplifier; below 40% = problems
    likely. Also: factory marks the post-burn-in Ia and the Ug1 it was measured at
    on the box, and a later test is only comparable at that same Ug1. Slow Ia decay
    over hundreds of hours is normal wear, acceleration of the decay signals
    end-of-life. Heater-voltage discipline ("zero tolerance") is given as the
    dominant lifetime factor - over-heating empties the barium depot, under-heating
    stops regeneration.

### Accurate Tube Testing Information (tubetesting.yolasite.com)
- url: <https://tubetesting.yolasite.com/accurate-tube-testing-information.php>
- type: theory
- local_copy: `theory/tubetesting_accurate_testing.html`
- status: downloaded
- added_on: 2026-08-01
- note: |
    Practical bench description of the classic "life test": drop the heater voltage
    ~10% and note how much gm/Ia falls. A healthy cathode is space-charge limited,
    so the reading barely moves; a depleted cathode is emission limited and the
    reading collapses. A tester can push the same probe deeper — e.g. 80% heater
    ratio, scoring Ia80/Ia100 against a nominal near 0.90. Source also documents the
    +/-25% gm / +/-10% mu production spread typical for small-signal tubes.

### Miram curve knee - physical factors (arXiv 2202.08247 / IEEE TED)
- url: <https://arxiv.org/abs/2202.08247>
- type: theory
- local_copy: `theory/miram_knee_shape_arxiv_2202.08247.pdf`
- status: downloaded
- added_on: 2026-08-01
- note: |
    The Miram curve is emitted current vs cathode temperature (in practice:
    vs heater voltage). It has a plateau where emission is space-charge
    limited (current set by Child-Langmuir, nearly independent of cathode
    temperature) and an exponential branch where it is source/temperature
    limited (Richardson-Laue-Dushman). The transition is the "knee".
    Relevance: the single-point Ia80/Ia100 ratio is a
    one-sample probe of this curve; sweeping the heater and locating the
    knee measures the actual reserve. Paper also explains why real knees
    are smooth (nonuniform work function / patch fields), i.e. why a knee
    estimator must fit a transition, not look for a corner. Its only
    lifetime remark: operating near the knee, at the lowest stable
    temperature, maximizes cathode lifetime.
    The paper does NOT discuss aging. That the knee moves to higher
    temperature (heater voltage) as the cathode is consumed is documented
    by the entries "Dip test: rapid cathode activity evaluation (PTEP
    2017/11/113G02)" and "NASA CR-175116: Long life endurance testing of
    cathode assemblies for microwave tubes (Watkins-Johnson, 1986)".

### Edge effect on the current-temperature characteristic of thermionic cathodes (arXiv 2106.05311)
- url: <https://arxiv.org/abs/2106.05311>
- type: theory
- local_copy: `theory/miram_curve_edge_effect_arxiv_2106.05311.pdf`
- status: downloaded
- added_on: 2026-08-01
- note: |
    Molecular-dynamics study of Miram-curve knee smoothing on finite-area
    emitters. Companion to arXiv 2202.08247; taken together they are the
    reason to model the reserve as "heater voltage at which Ia leaves the
    plateau by X %" rather than as a geometric corner.

### Tubes 201 - How Vacuum Tubes Really Work (John Harper)
- url: <https://www.john-a-harper.com/tubes201/>
- type: theory
- role: accessible reference for space-charge vs temperature-limited operation
- local_copy: `theory/harper_tubes201.mht`
- status: downloaded
- added_on: 2026-08-01
- note: |
    Receiving-tube-level treatment of the same physics as the Miram papers:
    why a healthy tube's anode current barely responds to heater voltage
    (space-charge limited) and why a depleted cathode's does.

### Dip test: rapid cathode activity evaluation (PTEP 2017/11/113G02)
- url: <https://academic.oup.com/ptep/article/2017/11/113G02/4676043> ; open-access copy: <https://inspirehep.net/files/5909c08e4033d57c5058d3d54f1b0283> (DOI 10.1093/ptep/ptx150)
- type: theory
- role: method reference for shortened emission-reserve probing
- local_copy: `theory/ptep_2017_dip_test_klystron_cathode_activity.pdf`
- status: downloaded
- added_on: 2026-08-01
- updated_on: 2026-11-17
- note: |
    U. N. Zaib, S. Fukuda et al. (IHEP Beijing / KEK), Prog. Theor. Exp. Phys. 2017,
    113G02, CC-BY-4.0. The publisher site refuses scripted download (403 behind a bot
    check); the stored copy is the open-access PDF attached to the INSPIRE-HEP record.
    Subject: klystron cathodes (M-type impregnated and scandate). Standard activity
    check = Miram plot (emission vs heater power): 6-8 points, ~20 min thermal settling
    each, 2-3 h per tube, recommended at least once per year. After long operation the
    temperature-limited branch moves to higher temperature, so a fixed heater setting
    slides toward the knee; the setting is placed some degrees above the knee (example:
    10 % higher). Life is nearly ended when the setting needed to stay above the knee
    approaches the allowable cathode temperature (around 1200 °C, limited by barium
    evaporation or the heater supply). Dip test: heater switched off for 10 s (CW tube)
    or 40-60 s (pulsed tube, high voltage lowered 10 %); the deeper the emission dip,
    the closer the operating point to the knee. Judgement is relative to the tube's own
    accumulated dip history (scandate cathodes always show some dip); an illustration
    models successive 7 % activity losses. When dips indicate approaching end of life,
    full Miram plots once per year are used to assess the remaining life for
    procurement planning.

### Results of a high-power klystron dip test in the KEK linac (PAC 2005, WPAT053)
- url: <https://epaper.kek.jp/p05/PAPERS/WPAT053.PDF>
- type: theory
- role: field practice of trend-based screening of cathodes nearing end of life
- local_copy: `theory/kek_pac2005_klystron_dip_test.pdf`
- status: downloaded
- added_on: 2026-11-17
- note: |
    K. Nakao et al., KEK, Proc. PAC 2005 (Knoxville), pp. 3235-3237. 60 S-band 50 MW
    klystrons, ~7000 operating h/year; 5-8 tubes replaced per year, emission degradation
    being the prime cause; average klystron life ~40,000 h. Miram plots (emission vs
    heater voltage, ~30 min per point, half a day per tube) were taken for every tube
    twice a year "to accumulate any trend"; the dip test (heater off 60 s, ~15 min
    including recovery) replaced most of them. Once the heater is set properly, the
    change of dip depth tracks the change of cathode activity; the dip deepens with
    operating time. Scandate cathodes always show some dip, so only the relative change
    against the tube's own history matters. A significant change triggers a full Miram
    plot and makes the tube a replacement candidate. Sudden emission degradation also
    forced replacements during operation runs.

### Operation statistics and maintenance of the RF system in the KEK e+/e- linac (PASJ 2018, THP064)
- url: <https://www.pasj.jp/web_publish/pasj2018/proceedings/PDF/THP0/THP064.pdf>
- type: data
- role: long-term dip-test histories: gradual drift vs accelerating change before replacement
- local_copy: `theory/kek_pasj2018_klystron_operation_statistics.pdf`
- status: downloaded
- added_on: 2026-11-17
- note: |
    T. Toufuku et al., Proc. 15th Annual Meeting of PASJ (2018), pp. 978-981; Japanese
    text, English abstract. 59 S-band klystrons; tubes in service average ~64,000 h,
    removed tubes ~38,000 h. Dip-test histories of 18 klystrons with more than 90,000 h:
    the dip deepens gradually with operating time, without abrupt change. For a klystron
    removed for emission decrease the dip changes grew large after ~33,000 h; the heater
    voltage was raised first and the tube watched, then it was replaced. Tubes without
    that acceleration are judged usable for some time yet.

### NASA CR-175116: Long life endurance testing of cathode assemblies for microwave tubes (Watkins-Johnson, 1986)
- url: <https://ntrs.nasa.gov/api/citations/19870000804/downloads/19870000804.pdf>
- type: theory
- role: worked example of end-of-life projection from Miram-knee trends
- local_copy: `theory/nasa_cr175116_cathode_life_endurance_1986.pdf`
- status: downloaded
- added_on: 2026-11-17
- note: |
    R. Batra, D. Marino, final report, contract NAS 3-23346 (tests 1982-1986).
    Dispenser cathodes (Philips type B/M, Spectra-Mat, Semicon, Litton) in TWT-like guns
    at 2-4 A/cm². Failure defined as emission 10 % below the initial value. Monthly
    "T-80" check: at a fixed reference anode voltage the heater is lowered until the
    cathode current falls to 80 % of full emission, and that temperature is recorded.
    Miram curves every ~6 months; knee temperature = intersection of the tangents to the
    space-charge-limited and temperature-limited branches. End of useful life is
    projected by plotting knee temperature vs operating hours and taken as the time the
    knee reaches the operating temperature (stated to be more conservative than the 10 %
    criterion; it assumes the knee drifts linearly). Emission fell only 5-7 % over
    39,000-75,000 h, and type M emission improved during the first 10,000-20,000 h.
    Projected lives at 2 A/cm²: 60,000-111,000 h; across nominally identical units and
    current densities the projections span ~27,000 to ~350,000 h, some explicitly "based
    on two data points". Successive 6-month knee readings move by a few to ~20 °C and are
    not always monotonic.

### Physics of thermionic dispenser cathode aging (Longo, J. Appl. Phys. 94, 6966, 2003)
- url: <https://doi.org/10.1063/1.1621728>
- type: theory
- role: life-prediction model built on the evolution of the Miram curve
- local_copy: n/a (subscription journal; abstract only)
- status: not_downloaded
- added_on: 2026-11-17
- note: |
    Accessed 2026-11-17; facts below are from the abstract (Crossref record).
    R. T. Longo, J. Appl. Phys. 94 (10), 6966-6975. Dispenser cathode life model (DCLM),
    first published 1984 (IEDM, "Dispenser cathode life prediction model"), refit to newer
    life-test data. The revision fits whole cathode activity curves (current vs
    temperature) as a function of age instead of current vs time at one temperature; an
    added shape factor alpha depends on time: "the knee softens and rounds with age".
    Work function, knee position and knee shape all change with time; the refit predicts a
    longer life for M-type cathodes than the original, more conservative model.

### MIL-E-1J: Electron tubes, general specification (US DoD, 1985)
- url: <https://www.effectrode.com/wp-content/uploads/2020/05/MIL-E-1.pdf> (copy of the everyspec.com scan; index: <https://everyspec.com/MIL-SPECS/MIL-SPECS-MIL-E/MIL-E-1J_28304/>)
- type: documentation
- role: formal definition of life-test end points and of acceptance by average life
- local_copy: `theory/mil_e_1j_electron_tubes_general_spec_1985.pdf`
- status: downloaded
- added_on: 2026-11-17
- note: |
    General specification behind the JAN tube specification sheets (TSS); test methods
    are in MIL-STD-1311. Life tests "are based on degradation of certain
    characteristics"; end points and durations are set per type on the TSS. A tube is
    defective when it fails any end-point limit (with several end points, failing any one
    fails the tube). Acceptance is statistical: unless otherwise specified the average
    credited life of the sample must be at least 80 % of the test duration; in the group S
    (mean-life) plan the initial sample must average the specified life and no tube may
    fail before half of it, and sequential life-test sockets run each tube until it fails
    an end point ("end-of-life values") or reaches 2.5x the specified life. When the time
    of failure is not known exactly, credit is capped at the last good reading plus 10 %
    of the specified life.

### JAN tube specification sheets MIL-PRF-1/484 (type 6299) and MIL-PRF-1/1225 (type 6688): life-test end points
- url: <https://electrontubesassociatedhardware.emilspec.com/MIL-PRF-1-484/page3.html> ; <https://electrontubesassociatedhardware.emilspec.com/MIL-PRF-1-1225/page4.html>
- type: documentation
- role: concrete per-type end-of-life limits expressed as change of transconductance
- local_copy: `theory/mil_prf_1_484_type6299_life_test.html` `theory/mil_prf_1_1225_type6688_life_test.html` (OCR text pages as served)
- status: downloaded
- added_on: 2026-11-17
- note: |
    Text renderings of table I (conformance inspection, part 3) of two detail sheets.
    6299 (planar microwave triode): life test 1,000 h at Eb = 200 V with plate current set
    to 10 mA by the cathode resistor; end points: transconductance decrease <= 25 %,
    noise-figure increase <= 1.0 dB. 6688 (receiving pentode, US number of the E180F):
    intermittent life end points at 500 h - change of transconductance of individual tubes
    <= 20 %, average change <= 15 %, a second transconductance condition "(2)" <= 15 %,
    total grid current, heater current 285-315 mA, heater-cathode leakage <= 30 µA,
    insulation >= 10 MΩ; at 1,000 h the individual change limit is 25 %. The OCR
    scrambles the table layout; check the original sheet before quoting single limits.

### The Life and Reliability of Valves (Philips Technical Review 18, 1956)
- url: <https://dalmura.com.au/static/The%20Life%20and%20Reliability%20of%20Valves-1956.pdf>
- type: theory
- role: manufacturer definitions of useful life and of gradual vs sudden failure
- local_copy: `theory/philips_tech_review_1956_life_reliability_of_valves.pdf`
- status: downloaded
- added_on: 2026-11-17
- note: |
    K. Rodenhuis, H. Santing, H. J. M. van Tol, Philips Tech. Rev. 18 (7), 181-192,
    Dec. 1956. Survival curve of a batch: early failures in the first 100-1000 h, a long
    near-exponential (random) stretch, then a steep fall after many thousands of hours
    caused by cathode processes (declining emission, falling insulation). "Useful life"
    ends when the failure rate starts to rise, and depends on the circuit as well as on
    the valve. Typical criterion: a valve is unserviceable when its mutual conductance
    has dropped to 70 % of the nominal value or its grid current has risen to 1 µA; other
    criteria for special equipment. Gradual failures can be caught beforehand by regular
    measurements under deliberately worsened conditions (e.g. lowered heater voltage in
    telephone repeaters); sudden failures (opens, shorts, cracked envelopes,
    heater-cathode insulation breakdown) give no warning. Mechanisms: loss of free barium
    (evaporation, gas poisoning), Ba2SiO4 interface layer (grows faster on a hot cathode
    at low current), heater-cathode electrolysis. Heater voltage should stay within ±5 %
    of nominal; with 1 % stabilisation, 5 % (sometimes 10 %) under-heating is
    permissible. Special Quality valves reached 0.5 % failures per 1000 h over a
    10,000 h useful life.

### Philips Electron Tubes Part 3 (1972): Special Quality tubes - application directions and end-of-life columns (excerpt)
- url: <https://worldradiohistory.com/Archive-Catalogs/Suppliers/Philips-Electron-tubes-part-3-1972.pdf>
- type: documentation
- role: manufacturer-published end-of-life limits per type, next to the initial spread
- local_copy: `theory/philips_sq_tubes_1972_life_end_of_life_excerpt.pdf` (25 of 534 pages: cover, general application directions, E82CC, E83CC, E88CC sheets)
- status: downloaded
- added_on: 2026-11-17
- note: |
    Philips Data Handbook, Electron tubes Part 3, March 1972 (sheets dated Dec. 1968).
    Each Special Quality sheet has three columns: I nominal, II "range values for
    equipment design: initial spread", III "range values for equipment design: end of
    life"; "production samples are tested to be within the end of life values (column
    III) during 10 000 hours". Examples at the published test points: E88CC (Vba 100 V,
    +Vbg 9 V, Rk 680 Ω): Ia 15 mA (initial 14.2-15.8, end of life min 13.5), S 12.5 mA/V
    (initial 10.5-15, end of life min 9); E82CC (Va 250 V, Rk 800 Ω): Ia 10.5 mA
    (8.7-12.3, min 7.0), S 2.2 mA/V (1.8-2.6, min 1.5); E83CC (Va 250 V, Rk 1.6 kΩ):
    Ia 1.25 mA (1.1-1.4, min 0.8), S 1.6 mA/V (1.3-1.95, min 1.05). End-of-life limits are
    absolute minimums (about 64-72 % of nominal, 90 % for Ia at the current-stabilised
    E88CC point), not a percentage of each tube's own initial value. General directions:
    heater variation beyond ±5 % of nominal shortens life; for long life operate at the
    quoted conditions, preferably with high cathode resistors and positive grid bias.

### Sylvania Application Notes (Engineering Data Service, 1960): life, heater voltage, interface (excerpt)
- url: <https://www.frank.yueksel.org/other/Sylvania/Sylvania_ElectronTubeApplicationNotes_1960.pdf>
- type: documentation
- role: failure rate vs heater voltage and rating level; life-related design checklist
- local_copy: `theory/sylvania_application_notes_1960_excerpt.pdf` (15 of 64 pages)
- status: downloaded
- added_on: 2026-11-17
- note: |
    Sylvania Electric Products, receiving-tube application notes, 1960. Field study of TV
    receivers: a 130 V instead of 117 V line accelerates receiving-tube failures about
    2.4x. ARINC K-factor charts: operation 10 % above maximum ratings roughly doubles the
    relative failure rate and 10 % below roughly halves it; the relative failure rate vs
    heater-voltage ratio reads about 0.55-0.6 at 0.90, 1.0 at 1.00 and ~1.85 at 1.10, with
    the caveat that where a slight loss of characteristics impairs the circuit the curve
    becomes U-shaped with its optimum at rated voltage. Cathode interface resistance grows
    faster at high cathode temperature, rises steeply after a temporary heater reduction,
    and forms much faster when little or no plate current flows. "During life, the plate
    resistance curve will shift toward zero bias. The effects noted for heater voltage
    variations will also be true for life." The designer checklist lists
    transconductance as a life-test end point, transconductance at reduced Ef, and delta
    characteristics with life and with heater voltage.

### Electron Tubes for the Transatlantic Cable System (Bell System Technical Journal 36, 1957)
- url: <https://archive.org/details/bstj36-1-163>
- type: theory
- role: multi-decade transconductance drift data and a trend-based life claim
- local_copy: `theory/bstj_1957_electron_tubes_transatlantic_cable.pdf` (archive.org text-layer edition)
- status: downloaded
- added_on: 2026-11-17
- note: |
    J. O. McNally, G. H. Metson, E. A. Veazie, M. F. Holmes, BSTJ 36 (1), 163-188,
    Jan. 1957. Bell 175HQ pentode (cathode current density ~0.7 mA/cm²): 16 tubes at a
    710 °C cathode lost on average 20 % of transconductance in 17 years (worst tube at 69 %
    of original), with no emission failures; a 12:1 change of current density made
    practically no difference over 120,000 h; a 725 °C lot lost ~5 % in ~5 years while
    the 670 °C (4.0 W) lot lost essentially none and the 615 °C (3.0 W) lot was unstable for
    lack of emission. The cable works with each tube down to 65 % of its original
    transconductance; extrapolation of the life tests supports "well over 20 years".
    Production measure of cathode activity: percent change of transconductance between
    normal heater current and a value 20 % lower (control-chart averages ~9-10 %).
    Post Office 6P12 section: transconductance decay from interface growth (silicon in
    the nickel core) and from gas poisoning; gas "generators" make transconductance
    failure most likely early in life, and platinum-cored cathodes recover after the gas
    attack passes.

### Deterioration of Oxide-Coated Cathodes under Low Duty-Factor Operation (Waymouth, J. Appl. Phys. 22, 80, 1951)
- url: <https://ftp.mirrorservice.org/sites/www.bitsavers.org/pdf/univac/1101/ERA-1101-f39-DeteriorationOxide.pdf> (DOI 10.1063/1.1699827)
- type: theory
- role: evidence that cathode life depends on how the tube is used, not only on hours
- local_copy: `theory/waymouth_1951_oxide_cathode_low_duty_factor_deterioration.pdf` (scanned reprint, OCR)
- status: downloaded
- added_on: 2026-11-17
- note: |
    J. F. Waymouth Jr., MIT Research Laboratory of Electronics; reprint kept among
    ERA 1101 computer papers. Oxide cathodes on active-nickel alloy "more often fail
    before a thousand hours life" at low duty factor because a high internal (interface)
    resistance develops, while similar tubes last thousands of hours with continuous
    emission current. Diode life test at 1100 K: emission of the full-duty and zero-duty
    panels did not differ, but interface resistance (40 to ~1000 Ω) appeared in nearly all
    zero-duty tubes and in only one full-duty tube within about 4,000 h; the layer is
    Ba2SiO4.

### TM 11-6660-204-25, para. 3-24 "Tube Testing Techniques" (US Army technical manual)
- url: <http://radiosets.tpub.com/TM-11-6660-204-25/TM-11-6660-204-250055.htm>
- type: documentation
- role: maintenance doctrine on tester limits and on time in use
- local_copy: `theory/tm_11_6660_204_25_tube_testing_techniques.html` (page as served)
- status: downloaded
- added_on: 2026-11-17
- note: |
    Page 3-19 (Change 3) of an Army maintenance manual; the equipment is not named on the
    page (neighbouring steps cover a control recorder and a rawin time-print). Replace a
    tube only for an obvious defect or when a tube tester or other equipment shows it
    defective. "Do not discard a tube because it tests on or near the minimum test limit
    of the tube tester. Some new tubes test near the low end of the acceptability range of
    the tube specifications. These tubes provide satisfactory service over a long period
    of time, even though they remain at or near this low limit value." "Do not discard a
    tube merely because it has been in use for a specific length of time. Satisfactory
    operation in a circuit is the final proof of tube quality."

### Hickok Model 539C dynamic mutual conductance tube tester: instruction manual
- url: <https://mail.stevenjohnson.com/hickok/data/hickok-539c-manual.pdf>
- type: documentation
- role: tester-maker convention for chart limits and the reduced-filament "life test"
- local_copy: `theory/hickok_539c_tube_tester_manual.pdf`
- status: downloaded
- added_on: 2026-11-17
- note: |
    Operating manual of a laboratory-grade transconductance tester (scan with a text
    layer). Chart micromho values are minimum values: "Good tubes will read above these
    values" - the chart gives a pass limit, not the reading of a new tube. "Life Test":
    the CATH. ACT. switch lowers the filament voltage by 10 % with everything else
    normal, and the mutual conductance "should not drop more than 20%". Explains used
    tubes that test good yet fail in a set with under-voltage heaters: a new tube still
    works there "because of its initial reserve capacity".

### Aiken — The Last Word On Biasing (matched tubes section)
- url: <https://www.aikenamps.com/the-last-word-on-biasing>
- type: theory
- local_copy: `theory/aiken_last_word_on_biasing.mht`
- status: downloaded
- added_on: 2026-08-02
- note: |
    Canonical treatment of PP matching semantics. Matching = same Ia at the
    same grid voltage AND same transconductance. DC balance: mismatched idle
    currents magnetize the gapless PP output transformer core (inductance
    drops, LF suffers). AC balance: gm matching — and gm must be compared AT
    THE IDLE POINT THE AMP USES ("may be matched at one grid voltage/plate
    current but not at another"). Individual bias pots or a bias+balance
    arrangement give perfect DC balance even with unmatched tubes — i.e. the
    matching requirement depends on the amp's bias topology. A shared cathode
    resistor HIDES per-tube mismatch entirely.

### Apex Tube Matching — A Technician's Explanation
- url: <https://www.apexmatching.com/why-should-i-match-my-tubes-technicians-explanation>
- type: theory
- local_copy: `theory/apex_why_match_technician.html` (text only, figures not stored)
- status: downloaded
- added_on: 2026-08-02
- note: |
    Commercial matcher methodology. Tubes are matched so they "can be biased
    TOGETHER" — the shared-bias assumption is explicit. gm varies along the
    transfer curve, so matching is point-specific. Worked example (Fender
    Blues Deluxe, fixed non-adjustable bias): a "cool" matched pair idles at
    9.2 W/tube, a "hot" matched pair at 14.8 W in the SAME amp — absolute
    current class matters, not only pair closeness ("matched to the amp").
    Unmatched hot+cool pair: 20 vs 39 mA — DC imbalance plus the hot tube
    wears out early.

### TubeSound — Tube Matching with a Tube Tester
- url: <https://tubesound.com/tube-matching-with-a-tube-tester/>
- type: theory
- local_copy: `theory/tubesound_matching_with_tester.html`
- status: downloaded
- added_on: 2026-08-02
- note: |
    Practical bench procedure: match by Ip AND Gm at the operating point the
    amp will use; gm divergence grows with drive (7 vs 5 mA/V partners reach
    245 vs 175 mA at zero grid), so gm mismatch shows up mostly at high
    drive as asymmetric clipping.

### Warm-up of a tube by its own dissipation: standards of testing
- url: <https://www.worldradiohistory.com/Archive-IRE/50s/IRE-1950-08.pdf>, <https://electrontubesassociatedhardware.emilspec.com/MIL-E-1-175/page5.html>
- type: documentation
- local_copy: `theory/ire_proceedings_1950_08_standards_on_electron_tubes_testing.pdf`, `theory/mil_e_1_175_type5902.html`
- status: downloaded
- added_on: 2026-12-27
- role: how makers and standards keep a tube at one temperature while its current is read
- note: |
    IRE Standards on Electron Tubes: Methods of Testing, 1950 (Proc. IRE, August 1950; the whole
    issue): characteristics are taken after the tube "has attained normal operating temperature".
    MIL-E-1/175 (type 5902): grid current after "a minimum of 5 minutes" of preheating at the
    conditions of the test, "within 3 seconds after preheating".

### Warm-up of a tube by its own dissipation: how testers deal with it
- url: <https://www.dos4ever.com/uTracer3/uTracer3_pag5.html>, <https://groups.google.com/g/utracer/c/6ILutTorLOQ>, <https://www.roehrentest.de/Beschreibung.html>, <https://buizenradioclub.nl/media/kunena/attachments/1089/AT1000_manual.pdf>, <https://jacmusic.com/Tube-testers/Digital1/Pulse-Testers-Article/index-pulse-testers.html>, <https://w140.com/tekwiki/images/3/31/Tek_Type_570_Preliminary_Brochure.pdf>
- type: documentation
- local_copy: `theory/roetest_description.html`, `theory/amplitrex_at1000_manual.pdf`, `theory/jacmusic_pulse_testers.html`, `theory/tektronix_570_technical_description.pdf` (the uTracer pages and the brochure of the 570 were read online)
- status: downloaded
- added_on: 2026-12-27
- role: pulsed against steady measurement of a power tube, and what the difference is
- note: |
    uTracer: a pulse, the currents are read after 1 ms; its users see weak tubes "climb in current
    after some minutes ... because they get warmer". RoeTest: "test tube with true load (not
    pulsed)". Amplitrex AT1000 manual: power tubes should "warm up fully in one to two minutes".
    Tektronix 570: the whole family is swept at mains rate, so all its curves are of one
    temperature. Jac van de Walle, on pulse testers: a 2A3 draws 56 mA with the heater alone warm
    and 60 mA after 5 minutes with the anode warmed up; the heat of the anode radiates back to the
    cathode and the grids.

### Nuclear radiation and electron tubes
- url: <https://www.osti.gov/biblio/4192956>, <https://www.osti.gov/biblio/4044654>, <https://www.rfcafe.com/references/electronics-world/radiation-effects-electronic-components-electronics-world-july-1963.htm>
- type: article
- local_copy: `theory/osti_4192956_radiation_effects_on_electronic_systems.html`, `theory/osti_4044654_reactor_radiation_resistors_and_tubes.html`, `theory/electronics_world_1963_radiation_and_components.html`
- status: downloaded
- added_on: 2026-12-27
- role: what radiation does to a tube, and so what a tube made to stand it has to differ in
- note: |
    Abstracts of two reports and a magazine article. Levine and Ekern (Electronics, April 1960): the damage
    is "caused largely by fracture of the metal-to-glass seal, particularly in tubes containing
    borosilicate glass". Ground Test Reactor, 100 hours at 1 MW (1961): "a small increase in the
    average plate current was noted for all tube types", the most for pentodes, about 6 %.
    Electronics World, July 1963: tubes hold up very well; "air entry is the most common cause of
    vacuum-tube failure and is due to the deterioration of the envelope seals". Nothing on cathodes.
