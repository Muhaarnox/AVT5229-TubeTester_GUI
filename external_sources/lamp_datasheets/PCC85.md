# PCC85 — Datasheet Extract

Primary: `PCC85`  
Same tube: `9AQ8`  
Topology: dual triode for VHF front ends, µ 48, separate cathodes  
Base: noval, 9 pins, no top cap  
Heater: 9 V / 0.3 A between pins 4 and 5  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [PCC85_philips.pdf](PCC85_philips.pdf) | Philips PCC85 (1969) | 7 | <https://frank.pocnet.net/sheets/010/p/PCC85.pdf> |
| [PCC85_philips_handbook.pdf](PCC85_philips_handbook.pdf) | Philips PCC85 (1955-57) | 23 | <https://frank.pocnet.net/sheets/030/p/PCC85.pdf> |

## Operating points

| Ua, V | Ug1, V | Ia, mA | S, mA/V | µ | Sheet | Remark |
|---|---|---|---|---|---|---|
| 100 | −1.2 | 4.5 | 4.8 | 46 | [1] | each unit; characteristic point, no amplifier class given; grid current may flow, the sheet advises -1.5 V where it must not |
| 170 | −1.75 | 10 | 6.7 | 48 | [1] | each unit; characteristic point, no amplifier class given |
| 200 | −2.4 | 10 | 6 | 46 | [1] | each unit; characteristic point, no amplifier class given |
| 100 | −1.1 | 4.5 | 4.6 | 50 | [2] | each system; characteristic point, no amplifier class given; grid current may flow, the sheet advises at least -1.5 V where it must not; the 1957 edition (page 4) gives the same |
| 170 | −1.5 | 10 | 6.2 | 50 | [2] | each system; characteristic point, no amplifier class given; the 1957 edition (page 4) gives the same |
| 200 | −2.1 | 10 | 5.8 | 48 | [2] | each system; characteristic point, no amplifier class given; the 1957 edition (page 4) gives the same |

[1] Philips PCC85 (1969), p. 2  
[2] Philips PCC85 (1955-57), p. 3  

## Maximum ratings

| Limit | [1] | [2] |
|---|---|---|
| Ua, V | 250 (550 cold) | 250 (550 cold) |
| Pa, W | 2.5 (4.5 both systems) | 2.5 (4.5 both systems) |
| Ik, mA | 15 | 15 |
| Ih, mA (nominal) | 300 | 300 |

[1] Philips PCC85 (1969), p. 1, 3, design centre  
[2] Philips PCC85 (1955-57), p. 1, 5-6  

## Capacitances

- grid to all but the anode 3.1, grid to anode 1.5, anode to all but the grid 1.2 pF (Philips PCC85 (1969), p. 2)

## Pinout (noval, bottom view)

Philips PCC85 (1969), p. 1:

| Pin | Electrode |
|---|---|
| 1 | anode, first system |
| 2 | grid, first system |
| 3 | cathode, first system |
| 4 | heater |
| 5 | heater |
| 6 | anode, second system |
| 7 | grid, second system |
| 8 | cathode, second system |
| 9 | shield or metal shell (not grid 2) |

## Related tubes

- Same pins, other ratings or heater: `ECC85`

## Search log

- ✓ frank.pocnet.net/sheets/010/p/PCC85.pdf — Philips PCC85 (1969)
- ✓ frank.pocnet.net/sheets/030/p/PCC85.pdf — Philips PCC85 (1955-57)

## Notes

- The ECC85 with a 0.3 A series heater (9 V).
