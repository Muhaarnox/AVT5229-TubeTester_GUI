# Configuration Reference

Unified reference for LM19 project configuration files.

---

## Config Files Map

| File | Scope |
|---|---|
| `config/app.json` | General application settings (serial, timeouts, UI, logging, amplifier UI) |
| `config/scan.json` | I-V scan parameters (`scan_*`) |
| `config/srk.json` | SRK measurement parameters (`srk_*`) |
| `config/health.json` | Tube Health parameters |
| `config/view.json` | Look of the line plots (`view_*`): the defaults of the View window; the tubes marked with a star in the tube reference — the one config file the program writes |
| `config/calibration.json` | Calibration coefficients (gain/offset per channel, meter accuracy) |
| `config/device.json` | Device hardware limits (ua_max, ig2_max, etc.) |
| `config/lamps.json` | Tube database (nominals, topology, ranges, limits) |
| `config/lamp_limits.json` | Where the limits of the cards are from: the same values, each with its data sheet and page |
| `config/tube_params.json` | Reference sets: model parameters (Koren, Reefman, Dempwolf) and interelectrode capacitances |
| `config/tube_catalog.json` | Tube reference: pinouts (basings), heater options, names in every script, datasheet modes, the tester entries each tube serves |
| `config/sockets.json` | The tester's socket panel: which signal reaches which pin of each socket, the external connector |

---

## What of a file is not in force

A file edited by hand may have a slip in it. The program starts all the same,
and says what it does without:

- **A file that cannot be read** (a lost comma, a list in the place of the
  object, another encoding) or is not there: its settings are those the program
  ships with. Of `app.json` these are also the language, the COM port and the
  folders of the data — the measurements then "disappear". A dialog at the
  start names the file, the reason and the folder the measurements are read
  from. The mark some editors put before a UTF-8 text is no fault.
- **A value of another kind** (`"fast"` for a number, `"false"` in quotes for a
  flag): the default stands, and the same dialog names the file, the key, what
  is written there and what is in force. A number in quotes is taken as the
  number; a value cut to its range or to a whole number is named as well; `null`
  is no value. A word that is none of the list of its key (`matching_*`,
  `emission_mode_default`) gives its place to the default in the same way.
- **A correction of `calibration.json` that cannot be one** (no number, or far
  outside of what a tester is off by): the channel goes uncorrected, and the
  dialog names it.
- **A folder of the data that cannot be reached** (`measurements_dir`,
  `health_measurements_dir`, `health_refs_dir` on a drive that is not there):
  named at the start, by the `Reload` buttons of Compare and Tube Health and in
  the tube reference. The records are back when the folder is; the program does
  not have to be restarted.
- **A slip in one card of `lamps.json`** costs that one tube: it is left out of
  the lists, and a dialog names the tube, the field and what stands there. Put
  it right and choose *Reload lamp config*: the tube is back, chosen again if it
  was. So does a figure that cannot be: a limit below zero, a heater beyond what
  the tester gives. The name of a field may be typed in any case (`pa_max` is
  `Pa_max`); one the program does not know is
  named behind the ⚠ sign, and the rest of the card is used. A card without
  `Pa_max`, or of a pentode without `Pig2_max`, leaves a run nothing to stop at:
  that is asked about before every one. The reload leaves
  the tube chosen and everything the user has set; of a card that has changed,
  the new figures go into the fields nobody has touched.

---

## `config/device.json` (Device Hardware Limits)

Hardware limits of the AVT5229 tester. Used for range clamping, safety checks, and calibration wizard.

| Key | Type | Default | Description |
|---|---|---:|---|
| `ua_max` | float | `300.0` | Maximum anode voltage, V |
| `ug2_max` | float | `300.0` | Maximum screen grid voltage, V |
| `ug1_max` | float | `24.0` | Maximum control grid voltage (absolute), V |
| `uh_max` | float | `15.0` | Maximum heater voltage, V |
| `ih_max` | float | `2.5` | Maximum heater current, A |
| `ia_max` | float | `200.0` | Maximum anode current, mA — the top of the instrument's 200 mA range, where the firmware's anode overcurrent trip sits. A scan and an S/R/K measurement keep the tube under this value times `ia_hw_margin_pct` |
| `ig2_max` | float | `40.0` | Maximum screen current, mA — the screen supply's rating; the firmware's OVERIG trip sits at the top of the same 40 mA scale. The scan's Ig2 break is this value times `ig2_hw_margin_pct` |

The `Default` column shows the value shipped in `config/device.json`.
Fallback: if the file is missing, built-in `DEFAULT_LIMITS` (`lm19/config.py`)
are used — identical to the shipped file.

---

## `config/app.json` (General)

| Key | Type | Default | Description |
|---|---|---:|---|
| `locale` | str | `"en"` | UI language — any code that has a `locales/<code>.json` file. Locales are auto-discovered, so adding a file is enough; `en` is the fallback for missing keys |
| `default_com_port` | str | `"COM5"` | Preselected COM port |
| `live_poll_ms` | int | `500` | Live parameter polling interval, ms. Range 50–60000 |
| `live_poll_during_test` | bool | `true` | Keep the live panel polling during scans / health tests. The port lock keeps every read atomic and `?Er;` does not clear the firmware flag, so this is safe — but a poll cycle costs ~140 ms of bus time at 9600 baud, so a measurement worker waits longer for the lock (roughly +25-30 % run time at a 500 ms period). Set to `false` to restore the pause-while-measuring behaviour: the live panels a run does not feed itself then say "(paused)" to its end |
| `manual_heater_tolerance_pct` | float | `10.0` | Heater deviation (%, both directions) tolerated by the Manual tab `Apply All` gate. Checked twice: the heater setpoint against the selected lamp's rated heater, and the live reading against that setpoint. Beyond it the action asks for confirmation and applies nothing if declined |
| `serial_timeout_s` | float | `0.3` | Serial read timeout. Range 0.02–1: an emergency stop waits for one read to end |
| `serial_write_timeout_s` | float | `0.3` | Serial write timeout |
| `read_param_timeout_s` | float | `1.0` | Device parameter read timeout |
| `read_lcd_timeout_s` | float | `2.0` | LCD data read timeout |
| `serial_set_param_delay_s` | float | `0.05` | Delay after `set_param` at protocol level |
| `plot_ia_max` | float | `100.0` | Upper Ia limit on plots (mA) |
| `ug1_after_stop` | float | `-24.0` | Ug1 after stop/reset. Below zero, and no deeper than the −24 V the tester gives; another value gives its place to the default. Also used as the **safe lock** starting point for the Tube Health OP-approach ramp (step — `health.json:op_ug1_ramp_step_v`) — tube is biased fully closed at this Ug1 before Ua/Ug2 are applied |
| `ug1_settle_s` | float | `0.5` | Settle after setting the blocking Ug1 during output reset (post-scan / emergency, `ResetWorker`). SRK settle is governed by `srk.json:settle_per_volt_s/settle_base_s` instead |
| `ug1_verify_tolerance` | float | `0.1` | Ug1 verify tolerance |
| `heater_zero_warn_uh_v` | float | `0.1` | Uh warning threshold at zero |
| `heater_zero_warn_ih_a` | float | `0.1` | Ih warning threshold at zero |
| `amp_sweep_amplitude_steps` | int | `40` | Number of swing steps of the "THD & Pout vs Amplitude" plot (Amplifier tab) |
| `amp_sweep_ra_min_factor` | float | `0.2` | Lower end of the "Distortion vs Ra" plot, as a share of the load on the panel |
| `amp_sweep_ra_max_factor` | float | `5.0` | Upper end of the "Distortion vs Ra" plot, as a share of the load on the panel |
| `amp_sweep_ra_min_abs_kohm` | float | `0.5` | Lower absolute bound of the "Distortion vs Ra" plot, kOhm (a load of the panel below it stretches the plot down to it) |
| `amp_sweep_ra_max_abs_kohm` | float | `100.0` | Upper absolute bound of the "Distortion vs Ra" plot, kOhm (a load of the panel above it stretches the plot up to it) |
| `amp_sweep_ra_steps` | int | `60` | Number of loads of the "Distortion vs Ra" plot (the load of the panel is added among them) |
| `amp_opt_ra_min_factor` | float | `0.1` | Lower Ra optimization factor |
| `amp_opt_ra_max_factor` | float | `10.0` | Upper Ra optimization factor (of the two factors, and of the two bounds below, either may hold the lower end) |
| `amp_opt_ra_min_abs_kohm` | float | `0.5` | Lower absolute Ra optimization bound, kOhm |
| `amp_opt_ra_max_abs_kohm` | float | `200.0` | Upper absolute Ra optimization bound, kOhm |
| `amp_opt_ra_steps` | int | `100` | Number of Ra optimization steps |
| `ra_dialog_max_factor` | float | `4.0` | Upper factor in Ra dialog |
| `ra_dialog_max_abs_kohm` | float | `20.0` | Upper absolute bound in Ra dialog |
| `ra_dialog_min_abs_kohm` | float | `0.5` | Lower absolute bound in Ra dialog |
| `ra_dialog_steps` | int | `80` | Number of steps in Ra dialog |
| `marker_lock_px` | int | `10` | Marker snap-to-curve radius, px |
| `ua_cluster_threshold` | float | `2.0` | Max Ua spread (V) merged into one grid column; increase if heatmap has gaps |
| `ug1_cluster_threshold` | float | `0.3` | Max Ug1 spread (V) drawn as one curve; increase if close setpoints split. Narrowed by itself for a scan stepped closer than that (0.2 V): two readings at one Ua are of two curves. Of drawing alone: how two tubes are compared does not depend on it |
| `ug2_cluster_threshold` | float | `2.0` | Max Ug2 spread (V) merged into one curve; increase if close setpoints split |
| `ig2_hw_margin_pct` | int | `80` | Ig2 hardware safety margin (% of device.json ig2_max). Clamped [10..90]. Pentode/track only |
| `ia_hw_margin_pct` | int | `90` | Share of the instrument's anode current range (% of device.json ia_max) a scan and an S/R/K measurement keep the tube under: past the top of the range the instrument trips and the run is over. A curve that reaches it ends there (`ia_break`) or is not started (`ia_first`). Clamped [10..95]. All modes |
| `ia_dead_threshold` | float | `0.30` | Minimum Ia (mA) for a measured point to enter model fitting (`ModelDialog` → `extract_arrays(ia_thr_mA=...)`). Points below are treated as dead/noise and dropped |
| `cal_measure_samples` | int | `10` | Default N for calibration wizard averaging |
| `cal_measure_interval_ms` | int | `200` | Interval between wizard samples, ms |
| `debug_params` | bool | `false` | Enable parameter debug logging |
| `debug_params_file` | str | `"logs/params_debug.log"` | Parameter debug log file |
| `log_file` | str | `"logs/lm19.log"` | Main log file |
| `log_level` | str | `"INFO"` | Console/main log level: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`, in any case. Another word gives its place to the default and is named in the window |
| `log_file_level` | str | `"DEBUG"` | File log level, the same words; `""` — that of the console |
| `measurements_dir` | str | `"measurements"` | Where I-V scan measurements are stored. Relative paths resolve against the application folder. Absolute paths used as-is. Auto-created with WARNING in log if missing; one that cannot be made is named in the window |
| `health_measurements_dir` | str | `"health_measurements"` | Where Tube Health measurements are stored. Same resolution rules as `measurements_dir` |
| `health_refs_dir` | str | `"config/health_refs"` | Root of the Tube Health reference set — holds both `type/<TubeType>/<ref_id>.json` (curated type references) and `personal/<TubeType>/<LampID>.json` (per-tube baselines). Same resolution rules as `measurements_dir`. Defaults under `config/` because type refs are curated instrument settings rather than captured data; point it elsewhere to keep the reference set on a shared drive or outside the install |
| `datasheets_dir` | str | `"external_sources/lamp_datasheets"` | Where the tube reference looks for the local PDF datasheets, named `<tube>_<publisher>.pdf`. Same resolution rules as `measurements_dir`, but the folder is only read: a missing one is not created — the Datasheets page of a tube names it, and the log has a WARNING. Point it at a folder shared by several projects |
| `compare_matching_algorithm` | str | `"optimal"` | Pair-matching strategy for Compare-tab curve matching (group_size=2 only). `"optimal"` = fewest tubes left over, then the smallest sum of distances (the default). `"greedy"` = tightest-first (same trade-off as Health `matching_algorithm`). Independent from Health setting. |
| `compare_matching_group_rule` | str | `"least_spread"` | How groups of three and more are made by a curve match: `"least_spread"` or `"best_first"`, see Health `matching_group_rule`. Independent from Health setting |
| `report_language` | str | `""` | PDF-report/certificate text language (a `locales/*.json` code) — the ONLY place it is set, there is no UI selector. `""` = English; an unknown code falls back to English with a log WARNING. Independent from the UI `locale` |
| `report_sections` | str | `""` | Default enabled PDF-report sections, CSV of ids from `REPORT_SECTIONS` (`app/report_sections.py`), e.g. `"nominal,srk,plot_curves"`. `""` = all sections. Unknown ids are dropped with a WARNING |
| `report_ask` | bool | `true` | Show the PDF-report options dialog before each export. `false` = export silently with the defaults above (availability-clipped) |
| `report_bw_print` | bool | `false` | Scan report: draw its plots for a black-and-white printer (tubes in greys, the Ug2 colour scale without its light end, a marker shape per tube, lines and markers not smaller than those of the print preset; the rest of the look stays as set in the View window). The starting state of the checkbox of the report dialog, and what a silent export does |
| `ltspice_verify_dir` | str | `""` | Working directory for LTspice verification runs. `""` = system temp (`%TEMP%\lm19_verify_*`); else a per-run `verify_<timestamp>` subdir is created under it. Relative paths resolve against the application folder. Netlist/`.log`/`.sub` are kept for manual re-runs; bulky `.raw` waveforms are deleted after parsing |
| `ltspice_exe` | str | `""` | LTspice executable override. `""` = standard install path (`C:\Program Files\ADI\LTspice\LTspice.exe`) |

---

## `config/view.json` (Look of the Line Plots)

The defaults of the **View…** window — how the 2D, Transfer and Curves
plots are drawn — and the tubes marked with a star in the tube reference.
This is the one config file the program writes: the **Save as defaults**
button of the window stores its choices here, a star is stored at once;
either leaves the other's keys alone. The
window opens with them and its **Reset to defaults** returns to them;
the choices made in the window live until the program is closed. A
missing file or key means the built-in default. A value outside its
list or range is not used — the built-in default stands in for it, with
a WARNING in the log. `config/app.json` is never written by the program.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `line_width` | float | `2.0` | Curve line width, px (0.5–5.0) |
| `overlay_style` | int | `0` | Line style of the first series shown from Compare — `0` solid, `1` dashed, `2` dotted, `3` dash-dot |
| `markers` | bool | `false` | A marker shape per tube |
| `marker_size` | int | `7` | Size of those markers, px (3–12) |
| `marker_every` | int | `1` | A marker at every N-th measured point (1–10) |
| `marker_hollow` | bool | `false` | The markers of the tubes drawn as outlines, the curve showing through |
| `labels` | bool | `true` | Curve labels shown |
| `label_detail` | str | `"number"` | What a curve label says — `number` (“−4”), `unit` (“−4 V”), `named` (“Ug1 −4 V”) |
| `label_levels` | bool | `true` | The top curve of a screen level names the level (2D plot, family mode) |
| `tube_palette` | str | `"standard"` | Colours of the tubes — `standard`, `color_blind`, `grey` |
| `colormap` | str | `"viridis"` | Colormap of the heat maps and of the screen voltages — `viridis`, `plasma`, `inferno`, `magma`, `cividis` |
| `scale_cut` | bool | `false` | Ug2 colour scale drawn without its light end |
| `grid` | str | `"normal"` | Grid of the line plots — `off`, `light`, `normal`, `strong` |
| `font_pt` | int | `9` | Text size of the line plots, pt (7–16) |
| `legend_corner` | str | `"top_left"` | Corner of the legend — `top_left`, `top_right`, `bottom_left`, `bottom_right` |
| `legend_names` | bool | `false` | The name of the measurement in every legend line |
| `favourite_tubes` | list of str | `[]` | The tubes with a star in the tube reference (a `lamps.json` type, or a catalogue tube for calculation only), in the order they got it |

---

## `config/scan.json`

| Key | Type | Default | Description |
|---|---|---:|---|
| `ua_settle_per_volt_s` | float | `0.0025` | Dynamic Ua settle, s/V |
| `ua_settle_base_s` | float | `0.4` | Base Ua settle, s. Floor: the Ia frame overlapping a Ua ramp carries the output-capacitor current (~7 mA) with a +0.2/+0.1/+0.05 mA tail over the next three frames of 93 ms (docs/SCAN_LOGIC.md, "Measured settling times") |
| `ua_tolerance` | float | `1.0` | Ua verify tolerance, V |
| `ua_retries` | int | `2` | Ua verify retries |
| `ug1_settle_per_volt_s` | float | `0.23` | Dynamic Ug1 settle, s/V. Toward 0 V the grid node discharges passively and slows down near 0 (0.11 s/V at −20 V, 0.72 s/V below −1 V); together with the base this covers every step measured over 0…−24 V with ≥ 20 % to spare, incl. the lock → −0.5 V jump (5 s needed, 6.1 s waited). Pinned to the measurements by `tests/test_scan_settle_constants.py` |
| `ug1_settle_base_s` | float | `0.7` | Base Ug1 settle, s (1 V steps near 0 V take 0.6–0.7 s; toward negative the pump needs <= 0.35 s) |
| `ug1_tolerance` | float | `0.1` | Ug1 verify tolerance, V |
| `ug1_retries` | int | `2` | Ug1 verify retries |
| `ug2_settle_per_volt_s` | float | `0.005` | Dynamic Ug2 settle, s/V (a 100 V screen step: Ia settled 0.75 s measured, 0.95 s waited — the range relay switches inside the step) |
| `ug2_settle_base_s` | float | `0.45` | Base Ug2 settle, s (the Ua floor plus the slower Ia response to a screen step) |
| `ug2_tolerance` | float | `1.0` | Ug2 verify tolerance, V |
| `ug2_retries` | int | `2` | Ug2 verify retries |
| `ia_samples` | int | `3` | Number of Ia/Ig2 reads per point (>=3 enables robust averaging) |
| `ia_outlier_ratio` | float | `1.1` | Ia outlier threshold: if max/min > ratio, re-read extra samples. 0 = disabled. Check is armed only when max(Ia) > 0.5 mA (`_IA_OUTLIER_FLOOR`) |
| `ia_outlier_reread_samples` | int | `3` | Extra Ia samples read after an outlier. `0` = warn and count only, no re-read. Pool size picks the averaging rule: 3–4 → median, ≥5 → trimmed mean |
| `pa_over_pct` | float | `20` | How far above the `Pa_max` of the card a scan may go, %. 0 = the card exactly (the protection stays on) |
| `pig2_over_pct` | float | `20` | How far above the `Pig2_max` of the card a scan may go, %. 0 = the card exactly |
| `refine_enabled` | bool | `false` | Enable adaptive refine pass |
| `refine_max_depth` | int | `2` | Maximum bisection depth |
| `refine_min_step_ua` | float | `3` | Minimum Ua step after refine, V |
| `refine_onset_ma` | float | `0.5` | Ia onset threshold, mA |
| `refine_curvature_thr` | float | `0.15` | Refine curvature threshold |
| `refine_gradient_ratio` | float | `3.0` | Gradient ratio threshold |
| `refine_ig2_delta_min` | float | `0.5` | Minimum Ig2 jump, mA |
| `refine_delta_ia_thr` | float | `0.25` | Ia jump threshold (relative) |
| `comm_retries` | int | `2` | Silent auto-retries on UART comm error before asking user |
| `down_max_step_v` | float | `25` | Max Ua step in pentode down-sweep, V. Larger steps are bisected. 0 = disabled |

---

## `config/srk.json`

| Key | Type | Default | Description |
|---|---|---:|---|
| `samples` | int | `5` | Number of reads per SRK point |
| `settle_s` | float | `0.7` | Fixed settle after each Ua / Ug2 step in SRK, s (δ-steps ≤ 50 V are in tolerance within 0.3 s; + three 93 ms frames for the capacitor-current tail in Ia) |
| `verify_retries` | int | `3` | Verify retries in SRK |
| `ua_tolerance` | float | `1.0` | Ua verify tolerance in SRK, V |
| `ug2_tolerance` | float | `1.0` | Ug2 verify tolerance in SRK, V |
| `settle_per_volt_s` | float | `0.23` | Dynamic settle for Ug1 (SRK), s/V — same envelope as `scan.json` |
| `settle_base_s` | float | `0.7` | Base settle for Ug1 (SRK), s |
| `ug1_step` | float | `0.04` | Ug1 step in SRK sweep mode, V |

---

## `config/health.json`

The Tube Health tooltips quote several of these values — the index
weights (`weight_*`), `renormalize_weights_if_metric_missing`, the
verdict thresholds (`verdict_*_min`), the emission-ratio thresholds
(`emission_ratio_good_min` / `emission_ratio_weak_min`), the sweep
budget (`emission_sweep_max_total_s`) and floor
(`emission_uh_sweep_abs_min_ratio`), and the default plan deltas
(`delta_pct`, `delta_ug2_pct`). They are built from the values in force,
so a change here shows up in the explanations after a restart.

| Key | Type | Default | Description |
|---|---|---:|---|
| `ua_tolerance_v` | float | `1.0` | Ua verify tolerance in Health, V |
| `ug1_tolerance_v` | float | `0.2` | Ug1 verify tolerance in Health, V |
| `ug2_tolerance_v` | float | `1.0` | Ug2 verify tolerance in Health, V |
| `ua_retries` | int | `2` | Ua verify retries |
| `ug1_retries` | int | `2` | Ug1 verify retries |
| `ug2_retries` | int | `2` | Ug2 verify retries |
| `ua_settle_per_volt_s` | float | `0.0025` | Dynamic Ua settle, s/V |
| `ua_settle_base_s` | float | `0.5` | Base Ua settle, s |
| `ug1_settle_per_volt_s` | float | `0.23` | Dynamic Ug1 settle, s/V (same figures as `scan.json`) |
| `ug1_settle_base_s` | float | `0.7` | Base Ug1 settle, s |
| `ug2_settle_per_volt_s` | float | `0.005` | Dynamic Ug2 settle, s/V (same figures as `scan.json`) |
| `ug2_settle_base_s` | float | `0.45` | Base Ug2 settle, s |
| `delta_pct` | int | `5` | Default δV as % of OP voltage for S/R (δUa of Ua, δUg1 of \|Ug1\|) — the steps a plan does not name, by one rule for the plan the window fills in, the test and the preview of its steps |
| `delta_ua_min_v` | float | `10.0` | Minimum δUa (V) — floor for Rp measurement SNR |
| `delta_ua_max_v` | float | `50.0` | Maximum δUa (V) — ceiling to limit non-linearity |
| `delta_ug1_min_v` | float | `0.5` | Minimum δUg1 (V) — safe floor per RCA standard |
| `delta_ug1_max_v` | float | `2.0` | Maximum δUg1 (V) — keeps gm measurement local |
| `delta_ug2_pct` | int | `5` | Default δVg2 as % of Ug2 for Sg2 (pentode mode) |
| `delta_ug2_min_v` | float | `5.0` | Minimum δUg2 (V) |
| `delta_ug2_max_v` | float | `50.0` | Maximum δUg2 (V) |
| `ia_samples` | int | `5` | Number of Ia reads per point |
| `ia_sample_delay_ms` | int | `50` | Delay between consecutive Ia reads within one point, ms |
| `emission_enabled_default` | bool | `true` | Emission step enabled by default |
| `preheat_required_ratio` | float | `0.95` | Share of its heater a tube is to stand at: below it a Tube Health test warms the tube up (or asks), and the S/R/K button and a scan without preheat ask. The tester holds a heater to half a per cent; at 85 % a fresh tube already scores a fifth less |
| `emission_uh_ratio` | float | `0.8` | Uh ratio for Ia80 |
| `emission_stable_warmup_ratio` | float | `0.5` | Fraction of warmup_s used for stabilization t_max |
| `emission_stable_min_s` | int | `35` | Least stabilization time: no current passes for settled before it |
| `emission_stable_max_s` | int | `120` | Maximum stabilization t_max |
| `emission_stable_slope_threshold_ma_per_s` | float | `0.01` | Stabilization threshold by dIa/dt; of a small current 0.2 % of itself in a second |
| `emission_stable_window_points` | int | `5` | Point window for stabilization estimation |
| `emission_sample_period_s` | float | `2.0` | Ia read period during stabilization |
| `weight_ia` | float | `0.35` | Weight of Ia% metric; with the bias servo the index scores Ia% at the plan bias (before the adjustment) |
| `weight_s` | float | `0.40` | Weight of S% metric |
| `weight_rh` | float | `0.10` | Weight of Rh metric |
| `weight_screen` | float | `0.0` | Weight of screen ratio (pentodes). Shipped as `0` — screen ratio is reported but does not move the index until you give it weight |
| `weight_emission` | float | `0.15` | Weight of emission ratio |
| `renormalize_weights_if_metric_missing` | bool | `true` | Renormalize weights when metrics are missing |
| `verdict_strong_min` | float | `90.0` | Lower bound for Strong |
| `verdict_good_min` | float | `75.0` | Lower bound for Good |
| `verdict_weak_min` | float | `55.0` | Lower bound for Weak |
| `emission_ratio_nominal` | float | `0.90` | Expected emission ratio for a healthy tube — scoring baseline for `emission_score`, used only as **fallback** when the active reference carries no `emission_ratio` |
| `emission_ratio_good_min` | float | `0.70` | Lower bound of the absolute `normal` emission verdict (`metrics.emission_verdict`). The scale is for a ratio told at 80 % of the heater: with `emission_uh_ratio` further than 0.03 from it the ratio has no rating |
| `emission_ratio_weak_min` | float | `0.50` | Lower bound of `weakened`; below it the verdict is `exhausted` |
| `emission_min_ik_ratio` | float | `0.30` | Below this fraction of `lamp.ia_max` the reduced-heater probe cannot see a depleted cathode (tube stays space-charge limited) — the result is flagged `emission_low_sensitivity` |
| `emission_mode_default` | str | `"single"` | Default emission mode: `single` (one reduced point) or `sweep` (walk Ia(Uh), locate the knee). Codes from `EMISSION_MODES` in `lm19/health_targets.py` |
| `emission_uh_sweep_steps` | int | `5` | Number of heater points in sweep mode (the configured `emission_uh_ratio` is always added on top) |
| `emission_uh_sweep_min_ratio` | float | `0.70` | Lowest heater ratio of the CONFIGURED grid; the adaptive Miram descent may continue below it (see `emission_uh_sweep_abs_min_ratio`) |
| `emission_uh_sweep_abs_min_ratio` | float | `0.50` | Absolute floor of the adaptive descent: past the grid the sweep keeps stepping down (same pace) until the falling branch holds two points, but never below this ratio — an underheated cathode loses its space-charge shield against ion bombardment, and Ia becomes too small to measure. The last step clamps TO the floor |
| `emission_knee_drop_pct` | float | `10.0` | Plateau-membership criterion of the two-line Miram fit: a swept point stays on the (possibly tilted) plateau line while it sits within half this percentage of the line's extrapolation; the first point that falls away starts the emission branch. The knee itself is the intersection of the two fitted lines, not a threshold crossing |
| `emission_sweep_max_total_s` | float | `600.0` | Wall-clock budget for the sweep; on overrun the curve is truncated, flagged and confidence drops |
| `bias_servo_enabled_default` | bool | `false` | Default state of the "Bias to reference Ia" plan checkbox |
| `bias_servo_tol_ma` | float | `0.5` | Ia tolerance for servo convergence; never more than 2 % of the reference current |
| `bias_servo_max_shift_v` | float | `6.0` | **Absolute ceiling** on the Ug1 excursion. The WORKING limit is per-tube: `bias_servo_shift_margin × |ref_ia − Ia| / lamp.s`, capped by this key (6 V covers a 6L6-class tetrode at ~50% wear; a 12AX7 auto-limits to ~0.5 V). Lamps without a usable `s` fall back to this ceiling with a log WARNING |
| `bias_servo_shift_margin` | float | `2.0` | Multiplier on the estimated shift `deficit/S` — covers a tube whose real S sagged below the datasheet value (×2 = honest down to ~50% of datasheet S). The applied limit is stored as `health.bias_servo.shift_limit_v` |
| `bias_servo_step_v` | float | `0.5` | Walk step toward the reference current. Overshoot is bounded by S·step (~6 mA on an EL84): in one jump over the whole excursion the anode came to twice its nominal current and tripped the protection |
| `bias_servo_max_iter` | int | `12` | Probe budget of the walk (≤ max_shift/step). The bisection inside the last step has as many more as it needs |
| `bias_servo_pa_ceiling_pct` | float | `90.0` | Walking up stops once Pa exceeds this % of the protection trip limit (`pa_max × pa_safety_pct`) — the trip stays a backstop, never the expected stop. Not applied walking down (Pa falls) |
| `bias_servo_ug1_floor_v` | float | `0.1` | Bisection stops when the bracket is below this width, or below the width the tolerance asks for (`tolerance / lamp.s`) where that is less — and never below 0.04 V, the least the grid can be told apart by. On a floor stop the servo **accepts the closest probe seen** (residual bounded by S×floor) instead of reporting a false unreachable |
| `op_ug1_ramp_step_v` | float | `1.0` | Ug1 ramp step (V) from safe lock (`app.json:ug1_after_stop`) to target. Smaller = safer + slower; ~17 steps at default for typical −7 V bias |
| `op_hold_enabled_default` | bool | `true` | Whether the tick "Hold at the point" of the plan is set at first: the tube stands at its operating point before the test reads it |
| `op_hold_s` | float | `180.0` | For how long, s. On the tester seven EL84 and an ECC82 were within 1 % of their settled current after three minutes, and up to 5 % off it at once |
| `op_hold_pa_pct` | float | `120.0` | Up to what share of its anode rating (`lamp.pa_max`), %, a tube is held so. Above it the hold ends and the test goes on. The plan has a field for it that begins here; what is set there is not written back. Never below 100, and over `pa_safety_pct` it does nothing: there the test itself is ended. The rating is what an anode bears all the time, and a strong sound EL84 stands at 110 % of it at its catalogue point |
| `op_hold_pig2_pct` | float | `110.0` | The same of the screen (`lamp.pig2_max`). It has no field in the plan: a screen bears an overload worse than an anode |
| `op_hold_drift_mark_pct` | float | `10.0` | A current that has changed by more than this, %, from the first seconds of the hold to its last is marked (column **Drift %**, the result, the certificate of a pair). Warming up, the current of the eight tubes held on the tester went by 5 % at the most; more is a tube waking up after a long storage, or a poor contact |
| `drift_mark_pct` | float | `3.0` | A current that has changed by more than this, %, from the first reading of the operating point to the last one of the same test is marked: the tube had not settled (column **Drift %**) |
| `pa_safety_pct` | float | `135.0` | Pa safety threshold as % of `lamp.pa_max`. Trips at `Pa > pa_max × pa_safety_pct/100` during OP ramp. Skipped when `lamp.pa_max=None` |
| `pa_plan_warn_pct` | float | `90.0` | A plan whose point, at the current of the reference, stands at this % of `lamp.pa_max` or above is warned of before the test: a tube that draws more than the reference would run above the rating for the whole test. Only told — no limit changes |
| `pig2_safety_pct` | float | `120.0` | Pg2 safety threshold as % of `lamp.pig2_max`. Skipped for triodes (Ug2=0) and when `lamp.pig2_max=None` |

**Tube Matching defaults:**

| Key | Type | Default | Description |
|---|---|---|---|
| `matching_weight_ia` | float | `0.5` | Weight of Ia in matching distance (pentode default) |
| `matching_weight_s` | float | `0.5` | Weight of S in matching distance (pentode default) |
| `matching_weight_r` | float | `0.0` | Weight of R in matching distance (pentode default; Rp irrelevant for pentodes) |
| `matching_max_delta` | float | `0.0` | Max allowed Δ (0 = no limit) |
| `matching_group_size` | int | `2` | Default group size (2=pairs, 4=quads), 2 to 8; a number out of that range is brought into it with a WARNING |
| `matching_use` | string | `"latest"` | Which measurement per lamp: `latest` or `best` |
| `matching_anode` | string | `"both"` | Which sections of a tube with two systems in one envelope stand for it in a match: `both` — each section is compared with the same section of the other tube, the distance of two tubes is the larger of the two; `first` / `second` — only that section; `mean` — the mean of the two (sections in parallel). A section is never paired with the other section of another tube. Tubes with one system are matched as usual in every mode but `second`. The former values are read as `each` → `both`, `combined` → `mean` |
| `matching_algorithm` | string | `"greedy"` | Pair-matching strategy (group_size=2 only). `"greedy"` = tightest-first (pick globally closest pair, lock, repeat — best for "select N best pairs from a box, return the rest"). `"optimal"` = fewest tubes left over, then the smallest sum of distances (best when every tube must end up in some pair within Max Δ) |
| `matching_group_rule` | string | `"least_spread"` | How groups of three and more are made. `"least_spread"` = all the tubes shared out at once: as many groups as Max Δ allows, and of such divisions the one with the smallest sum of Δ (no worse than sorting the tubes by current and counting them off). `"best_first"` = the closest group, then the closest of the rest, while a group is no worse than the worst one of the other rule — the weakest and the strongest tubes are left over. By neither do those two share a group while another can be made. An unknown word is logged as a WARNING and the default is used |
| `matching_protocol` | string | `"strict"` | What "matched" means for the target amplifier: `strict` — servo and fixed-bias runs never mix (exact conditions match); `shared_bias` — one bias adjustment for both tubes: Ia term uses the plan-point current, servo/fixed runs mix, δIq gate applies; `individual_bias` — per-tube bias adjustment: Ia weight zeroed, S/R decide, only servo runs qualify, adjustment-range gate applies. Pre-selects the Match-panel dropdown |
| `matching_max_iq_imbalance_pct` | float | `10.0` | `shared_bias` gate: max predicted quiescent-current imbalance δIq = \|ia_plan₁ − ia_plan₂\| as a percent of the pair's mean plan current. Violating pairs turn incomparable BEFORE selection. 0 = off |
| `matching_bias_adjust_range_pct` | float | `30.0` | `individual_bias` gate: the amplifier's bias-adjustment authority as a percent of the plan bias voltage — each tube's \|Δbias\| must fit it. Percent, not volts (scales from a −2 V triode to a −60 V transmitting tube). 0 = off |

These `matching_*` keys apply to the **Health** tab only. Compare-tab matching
settings (Mode, Class, Size, Max Δ, Min pts) are UI-only controls with no config
keys, except `app.json:compare_matching_algorithm` and
`app.json:compare_matching_group_rule`.

The three `matching_weight_*` keys are the weights of a match of pentodes, shown
by the panel whenever its tube mode is that.
Triode defaults (applied automatically when tube mode is triode/triode_connected):
Ia=0.4, S=0.3, R=0.3. R weight is higher for triodes because Rp determines µ.

**Health tab** delta quality thresholds (single-point Ia/S/R matching):
≤2% excellent, ≤5% good, ≤10% fair, >10% poor.

**Compare tab** delta quality thresholds depend on amp class (curve matching):
- Class A: ≤2% / ≤5% / ≤10%  (tight — knee not reached)
- Class AB: ≤5% / ≤10% / ≤20%  (balanced — knee contributes)
- Class B: ≤8% / ≤15% / ≤30%  (relaxed — full curve matters)

Emission stabilization limit formula:
`t_max_stable = max(emission_stable_min_s + emission_stable_window_points * emission_sample_period_s, min(emission_stable_warmup_ratio * warmup_s, emission_stable_max_s))`

---

## `config/calibration.json`

Version 2 schema. Auto-created with defaults if missing.

**Top-level fields:**

| Key | Type | Description |
|---|---|---|
| `version` | int | Schema version (currently `2`) |
| `meter_accuracy_pct` | dict | External meter accuracy ±% per channel |
| `channels` | dict | Per-channel calibration coefficients |

**`meter_accuracy_pct` defaults:**

| Channel | Default ±% |
|---|---|
| `ua`, `ug1`, `ug2`, `uh` | 0.5 |
| `ih`, `ia_low`, `ia_high`, `ig2` | 1.0 |

**`channels` entries** (13 total: 8 READ + 5 SET):

| Key | Type | Default | Description |
|---|---|---|---|
| `gain` | float | `1.0` | Linear correction gain |
| `offset` | float | `0.0` | Linear correction offset |
| `calibrated_at` | str\|null | `null` | ISO 8601 timestamp of last calibration |
| `quality` | dict\|null | `null` | Quality metadata from wizard (`low_point`/`high_point` with `ref`, `dev_mean`, `dev_sigma`, `n`; `point_spread`, `residual_low`, `residual_high`, `meter_accuracy_pct`; current channels also `load_resistor_ohm`, `load_resistor_w` and per point `reference` = `device` (tester's calibrated source reading) or `voltmeter`; `ia_high_read` after a range stitch also `stitch` = `dev_low_ma`/`dev_high_ma` (the same current read on the 20 mA / 200 mA range), `sigma_low`/`sigma_high`, `n`, `source_v`, `on_low_range_ma` (that reading through the 20 mA fit — the anchor of the offset) and `step_removed_ma` (what the two-point fit alone would have left at the switch-over)) |

READ channels: `ua_read`, `ug1_read`, `ug2_read`, `uh_read`, `ih_read`, `ia_low_read`, `ia_high_read`, `ig2_read`.
SET channels: `ua_set`, `ug1_set`, `ug2_set`, `uh_set`, `ih_set`.

`ia_low_read` / `ia_high_read` are applied by the range flag the firmware
reports with every Ia reading (`?Rg;`: 0 = 20 mA, 1 = 200 mA), never by
the value — inside the firmware's hysteresis band either range can be
active.

SET coefficients are auto-derived from READ by the calibration wizard
(`derive_set_two_point`) and applied as feedforward to every
working-point command; they are read-only in the Calibration tab manual
editor. Ug1 SET works in the
negative physical domain (clamp range −24…0 V).

Migration: v1 `ia_read` → `ia_low_read` + `ia_high_read` (automatic on load).

Load validation: any stored fit outside sanity bounds
(`fit_within_bounds`: gain 0.8–1.2, offset per `OFFSET_BOUNDS`) is
reset to default with a WARNING — with feedforward a bad coefficient
(corrupted or hand-edited file) would drive real commands.

---

## `config/lamps.json`

Contains an array of tubes with fields:
  - identification: `type`, `socket`, `topology`, `anodes`, `anode_default`.
    `anodes` is how many of the tester's anodes the card uses: 2 — the
    window shows the selector, `anode_default` is the one selected with the
    card (the second one for a card of the system wired to it: the pentode
    of an ECL82, `ECC832_2`); 1 — the first anode only. A one-anode card of
    a tube of two systems measures one of them where the tube reference
    names its section, else both with their anodes joined (`GU-29`), and
    its values are those of the pair. See *Tubes of two systems* in
    [TUBE_REFERENCE.md](TUBE_REFERENCE.md);
  - nominal values: `uh`, `ih`, `ug1`, `ua`, `ia`, `ug2`, `ig2`, `s`, `r`, `k`
    — those of the tube's data sheet at the voltages of the card. Where no
    sheet prints a point there (the −30 V of the 6N5S are beyond the tester),
    `s` is the printed one carried to the current of the card, S ∝ Ia^⅓. A
    zero in
    `s`, `r` or `k` (and in `ia`, `ig2`) means that no sheet gives the value:
    the window shows a dash and nothing is judged against it. A zero `ug1`
    is a bias like any other (the triode of the ECL82);
  - nominal values of a pentode in the triode connection — the
    optional block `triode_connected`: `ua`, `ug1`, `ia` and, where the
    data sheet gives them, `s`, `r`, `k`; `_source` — the data sheet,
    `_note` — the page and the wording the figures are taken from. `ia`
    is the current of the connection as a catalogue gives it: the anode
    and the screen together. A measurement taken triode-connected is
    compared with this block (`LampConfig.nominal_for`); without it such
    a measurement has no nominal and no verdict, and the documents say
    so. Figures go into the block from data sheets only;
  - warmup/UI: `warmup_s`;
  - scan ranges: `ranges.ua|ug1|ug2 (min/max/step)`, any of the three; one
    the card does not give is 50 V (Ua, Ug2) or 5 V (Ug1) to both sides of
    its point, as far as the instrument and the `ua_max` of the card reach —
    and a point beyond the reach (a 6L6G is specified at 350 V) leaves the
    top 50 V of it. Five cards give `ranges.ug2`: their sheets print a screen
    voltage below the default top. A range is what the fields are filled with
    when the tube is chosen; a scan set to take the anode above `ua_max`
    asks before it starts;
  - limits: `Pa_max`, `Pig2_max` (W), `ua_max` (V), `ia_max` (mA),
    `uh_max` (V), `ih_max` (mA), `ug2_max` (V) — printed by a data sheet of
    the tube and never above the highest its own sheets print; where a sheet
    has both, the design maximum, not the absolute one. Which sheet, and the
    few limits no sheet prints, are in `config/lamp_limits.json`. A card of
    both
    systems of a tube (`GU-29`) has the limits of the pair, any other those
    of one system. `ia_max` is the cathode current where the sheet limits
    that one (most do); a card without it has none, and the limit field of
    the window then stands at the range of the instrument. `uh_max` is the
    highest heater voltage the sheet prints, or the nominal one with 10 %;
    `ih_max` is the *nominal* heater current at the heater connection of
    the card (the loader converts it to A and adds 10 %). `uh_max`,
    `ih_max` and `ug2_max` are capped by the device limits and land in
    `LampConfig.limits`, clamping the heater inputs and the Ug2 scan spins
    when the lamp is selected; no card has an `ug2_max`: the dissipation of
    the screen is what protects it. `Ra` is the load the amplifier panel
    starts with, kΩ; it leaves the panel with the tube, unless it was changed
    there. A card without one leaves the load as it stands.

---

## `config/lamp_limits.json`

The limits of the cards of `lamps.json`, the same values again, each entry
with its `source`: the data sheet and the page, and what no sheet prints.
Reading material and a check on the cards (`tests/test_cards_follow_the_sheets.py`):
the program itself does not read the file.

---

## `config/tube_params.json`

The reference sets: what the simulator, the model dialog, the amplifier
panel and the SPICE export know of a tube that was not measured. Per set:
- `topology`, and the models — `koren` (`mu`, `ex`, `kg1`, `kp`, `kvb`, and
  `kg2` of a pentode), `reefman`, `dempwolf` where there is one;
- `reefman.type` — the variant, by the names of TubeLib.inc: `PenthodeD`,
  `PenthodeDE`, `PenthodeVD`, `PenthodeVDE`, `BTetrodeD`, `BTetrodeDE`. A set
  with another name is left out with a WARNING;
- `caps_pF` — interelectrode capacitances with the document they are from
  (`_source`). Triode: `ccg` grid to cathode, `cgp` grid to anode, `ccp`
  anode to cathode; pentode: `ccg1` grid 1 to all but the anode, `cpg1`
  anode to grid 1, `ccp` anode to all but grid 1 (0 — not printed);
- `caps_pF_triode_connected` — of a pentode whose sheet prints them, the
  capacitances with the screen on the anode, named as those of a triode;
  a file of three pins takes these;
- `rgi` (Ω) — the grid resistor of the SPICE model; `vct` (V) — the contact
  potential the source gives, which no equation of the program has;
- `source` — what the set is made of. How a Koren set is tied to the data
  sheet is in [SPICE_KOREN_MODELS.md](SPICE_KOREN_MODELS.md), *The
  program's reference sets*.

The names a set is found by are not here: the tube of
`config/tube_catalog.json` that names the set in its `model` gives them
all. A tube without a set of its own may name that of another tube; it is
then called borrowed wherever it is shown or written.

---

## `config/tube_catalog.json`

The tube reference: what a physical tube is. Read only by the program; a
malformed entry is skipped with a WARNING and counted in the window.

- `basings` — one per family of tubes wired alike: `base` (`noval`,
  `octal`, `b7g`, `rimlock`, `ux4`, `jumbo4`, `septar`), the electrode codes on every
  pin, the electrodes on the top terminal(s), the `source` document and
  page, an optional `cross_check` (a second maker's sheet), optional
  `layout` hints for the drawing.
- `tubes` — `kind`, `basing`, `heater` options (voltage and/or current
  between two terminals), `names` (equivalents and variants with their
  origin), `related` tubes, datasheet `modes` (class, circuit, connection —
  an ultra-linear one with the `tap` of its screen, one of a single system
  with its `section` — values, source),
  `tester` (the `lamps.json` entries the tube serves, with
  a section and a model of its own where an entry measures one system),
  `model` (a key of `tube_params.json`).
- `search` — the letter tables the search folds names with
  (transliteration, look-alike letters).

The full format, with an example, is in [TUBE_REFERENCE.md](TUBE_REFERENCE.md).

---

## `config/sockets.json`

The tester's socket panel (AVT1694): for each socket letter its `base`, the
tester signal on each pin (`A1`, `A2`, `G1`, `G2`, `K`, `SCR`, `H1`, `H2`),
the series resistors per signal (`series_ohm`) and the socket's place on
the front (`column`, `row`); `external` — the letter of the external
connector and the order of its terminals. Read only by the program.

---

## `config/templates/`

LTSpice template files used by `lm19/ltspice_asc.py` for test schematic generation:

| File | Description |
|------|-------------|
| `test_triode.asc` | Triode test schematic (V1 Ua sweep, V2 Ug1 step, `.dc` directive) |
| `test_pentode.asc` | Pentode test schematic (+V3 Ug2) |
| `triode.asy` | Triode symbol (3 pins: A, G, K with SpiceOrder 1, 2, 3) |
| `pentode.asy` | Pentode symbol (4 pins: A, G, K, G2 with SpiceOrder 1, 2, 3, 4) |

Templates use `{placeholder}` substitution: `{tube_name}`, `{sub_file}`,
`{ua_max}`, `{ua_step}`, `{ug1_start}`, `{ug1_stop}`, `{ug1_step}`, `{ug2}`.

---

## Notes

- Historical decisions/details for health config: `docs/TUBE_HEALTH_CONFIG.md`.
