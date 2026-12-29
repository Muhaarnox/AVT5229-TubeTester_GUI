# ECC85 — Datasheet Extract

Primary: `ECC85`  
Same tube: `6AQ8`, `B719`  
Topology: dual triode for VHF front ends, µ 57, separate cathodes  
Base: noval, 9 pins, no top cap  
Heater: 6.3 V / 0.435 A between pins 4 and 5  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [ECC85_philips.pdf](ECC85_philips.pdf) | Philips ECC85 (1969) | 7 | <https://frank.pocnet.net/sheets/010/e/ECC85.pdf> |
| [ECC85_philips_handbook.pdf](ECC85_philips_handbook.pdf) | Philips ECC85 (1954) | 11 | <https://frank.pocnet.net/sheets/030/e/ECC85.pdf> |

## Operating points

| Ua, V | Ug1, V | Rk, Ω | Ia, mA | S, mA/V | Ri, kΩ | µ | Sheet | Remark |
|---|---|---|---|---|---|---|---|---|
| 250 | −2.7 |  | 10 | 6.1 |  | 55 | [1] | each unit; characteristic point, no amplifier class given |
| 230 | −2.2 | 200 | 10.8 | 6.8 | 8.3 |  | [2] | each unit; as R.F. amplifier, anode fed from 250 V through 1.8 kohm |
| 250 | −2.3 |  | 10 | 5.9 |  | 57 | [3] | characteristic point, no amplifier class given |
| 230 | −2 | 200 | 10 | 6 | 9.7 |  | [3] | as R.F. amplifier in F.M./A.M. receivers, anode fed from 250 V through 1.8 kohm |

[1] Philips ECC85 (1969), p. 2  
[2] Philips ECC85 (1969), p. 3  
[3] Philips ECC85 (1954), p. 2  

## Maximum ratings

| Limit | [1] | [2] |
|---|---|---|
| Ua, V | 300 (550 cold) | 300 (550 cold) |
| Pa, W | 2.5 (4.5 both systems) | 2.5 (4.5 both systems) |
| Ik, mA | 15 | 15 |
| Ih, mA (nominal) | 435 | 435 |

[1] Philips ECC85 (1969), p. 1, 3, design centre  
[2] Philips ECC85 (1954), p. 1, 3  

## Capacitances

- grid to all but the anode 3.1, grid to anode 1.5, anode to all but the grid 1.2 pF (Philips ECC85 (1969), p. 2)

## Pinout (noval, bottom view)

Philips ECC85 (1969), p. 1; the same on Soviet handbook page 6N6P (eandc.ru reprint), p. 1:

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

- Similar data, other pins or heater: `12AT7`, `6N1P`

## Search log

- ✓ frank.pocnet.net/sheets/010/e/ECC85.pdf — Philips ECC85 (1969)
- ✓ frank.pocnet.net/sheets/030/e/ECC85.pdf — Philips ECC85 (1954)

## Notes

- Heater 6.3 V across pins 4 and 5, internal shield on pin 9: not the 12AX7 family.
- The Soviet 6N1P (6Н1П) uses the same pins; its µ is 35.
