# ECC99 — Datasheet Extract

Primary: `ECC99`  
Topology: dual power triode, µ 22, separate cathodes  
Base: noval, 9 pins, no top cap  
Heater: 6.3 V / 0.8 A between pins 9 and 4+5; or 12.6 V / 0.4 A between pins 4 and 5  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [ECC99_jj.pdf](ECC99_jj.pdf) | JJ Electronic ECC99 | 2 | <https://www.jj-electronic.com/images/stories/product/preamplifying_tubes/pdf/ecc99.pdf> |

## Operating points

| Ua, V | Ug1, V | Ia, mA | S, mA/V | Ri, kΩ | µ | Sheet | Remark |
|---|---|---|---|---|---|---|---|
| 150 | −4 | 18 | 9.5 | 2.3 | 22 | [1] | each system; typical characteristics |

[1] JJ Electronic ECC99, p. 1  

## Maximum ratings

| Limit | [1] |
|---|---|
| Ua, V | 400 |
| Pa, W | 3.5 |
| Ik, mA | 60 |
| Ih, mA (nominal) | 400 |

[1] JJ Electronic ECC99, p. 1  

## Capacitances

- grid to all but the anode 5.8, grid to anode 5.1, anode to all but the grid 0.9 pF (JJ Electronic ECC99 datasheet, jj-electronic.com/images/stories/product/preamplifying_tubes/pdf/ecc99.pdf)

## Pinout (noval, bottom view)

JJ Electronic ECC99, p. 1:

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
| 9 | heater centre tap |

## Related tubes

- Similar data, other pins or heater: `E182CC`, `6N6P`

## Search log

- ✓ jj-electronic.com/images/stories/product/preamplifying_tubes/pdf/ecc99.pdf — JJ Electronic ECC99

## Notes

- A design of JJ Electronic without an older original. The sheet names 5687, E182CC, 6840 and 6BL7 as substitutes and adds that some of them have another basing.
- Recommended uses printed on the sheet: "Driver of power triodes such as 300B, 2A3..., Output stage headphone amplifiers, preamplifiers, power stage little P-P triode amplifiers (10W-4xECC99) and parallel voltage power supplies."
