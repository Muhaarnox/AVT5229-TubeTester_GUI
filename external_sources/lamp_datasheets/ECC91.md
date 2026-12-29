# ECC91 — Datasheet Extract

Primary: `ECC91`  
Same tube: `6J6`, `CV858`  
Variants: `6J6A`  
Topology: dual triode, common cathode, for VHF  
Base: miniature, 7 pins (B7G), no top cap  
Heater: 6.3 V / 0.45 A between pins 3 and 4  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [ECC91_philips.pdf](ECC91_philips.pdf) | Philips ECC91 (1954) | 3 | <https://frank.pocnet.net/sheets/030/e/ECC91.pdf> |
| [ECC91_tungsol.pdf](ECC91_tungsol.pdf) | Tung-Sol 6J6, 6J6A (1956) | 3 | <https://frank.pocnet.net/sheets/127/6/6J6.pdf> |

## Operating points

| Class | Ua, V | Rk, Ω | Ia, mA | S, mA/V | Ri, kΩ | µ | Sheet | Remark |
|---|---|---|---|---|---|---|---|---|
| A1 | 100 | 50 | 8.5 | 5.3 | 7.1 | 38 | [1] | 6J6 sheet; each section; one 50 ohm cathode resistor for both sections (common cathode), bias not printed; fixed bias not recommended |

[1] Tung-Sol 6J6, 6J6A (1956), p. 2  

## Maximum ratings

| Limit | [1] | [2] |
|---|---|---|
| Ua, V | 300 | 300 (550 cold) |
| Pa, W | 1.5 | 1.5 |
| Ik, mA |  | 25 |
| Ih, mA (nominal) | 450 | 450 |

[1] Tung-Sol 6J6, 6J6A (1956), p. 1, design centre; an anode current of 15 mA is printed for use as an oscillator only  
[2] Philips ECC91 (1954), p. 1-2  

## Capacitances

- grid to all but the anode 2, grid to anode 1.6, anode to all but the grid 0.4 pF (Philips ECC91 (1954), p. 1)

## Pinout (B7G, bottom view)

Tung-Sol 6J6, 6J6A (1956), p. 1; the same on Philips ECC91 (1954), p. 1:

| Pin | Electrode |
|---|---|
| 1 | anode, first system |
| 2 | anode, second system |
| 3 | heater |
| 4 | heater |
| 5 | grid, second system |
| 6 | grid, first system |
| 7 | cathode |

## Search log

- ✓ frank.pocnet.net/sheets/030/e/ECC91.pdf — Philips ECC91 (1954)
- ✓ frank.pocnet.net/sheets/127/6/6J6.pdf — Tung-Sol 6J6, 6J6A (1956)

## Notes

- Both systems share the cathode on pin 7. The operating point is printed with the cathode resistor: 50 ohm for both systems together (Tung-Sol), 100 ohm per system (Philips).
