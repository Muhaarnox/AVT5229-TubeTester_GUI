# ECC40 — Datasheet Extract

Primary: `ECC40`  
Topology: dual triode, medium µ, separate cathodes  
Base: rimlock, 8 pins (B8A), no top cap  
Heater: 6.3 V / 0.6 A between pins 1 and 8  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [ECC40_philips_book.pdf](ECC40_philips_book.pdf) | Philips ECC40, valve book pages 320-333 (undated) | 14 | <https://frank.pocnet.net/sheets/046/e/ECC40.pdf> |
| [ECC40_philips_handbook.pdf](ECC40_philips_handbook.pdf) | Philips ECC40 (1953) | 8 | <https://frank.pocnet.net/sheets/030/e/ECC40.pdf> |

## Operating points

| Class | Circuit | Ua, V | Ug1, V | Rk, Ω | Ia, mA | S, mA/V | Ri, kΩ | µ | Ra, Ω | Pout, W | THD, % | Sheet | Remark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | single | 250 |  | 920 | 6 | 2.9 | 11 | 32 |  |  |  | [1] | each section; typical characteristics with cathode bias, bias not printed |
| A | single | 250 | −5.6 |  | 6 | 2.9 | 11 | 32 | 15000 | 0.28 | 8.5 | [2] | one system as output valve; the Philips valve book (pages 324-325) gives the same with Rk 920 ohm instead of the bias |
| A | push-pull | 250 |  | 560 | 5.2 |  |  |  | 30000 | 0.52 | 1 | [2] | both systems in push-pull, common cathode resistor; ia per system without signal (2 x 5.6 mA at full drive); the Philips valve book gives the same |

[1] Philips ECC40, valve book pages 320-333 (undated), p. 4  
[2] Philips ECC40 (1953), p. 2  

## Maximum ratings

| Limit | [1] | [2] |
|---|---|---|
| Ua, V | 300 (550 cold) | 300 (550 cold) |
| Pa, W | 1.5 | 1.5 |
| Ik, mA | 10 | 10 |
| Ih, mA (nominal) | 600 | 600 |

[1] Philips ECC40, valve book pages 320-333 (undated), p. 3-4  
[2] Philips ECC40 (1953), p. 1, 5  

## Capacitances

- grid to all but the anode 2.8, grid to anode 2.7, anode to all but the grid 1.1 pF (Philips ECC40 datasheet, frank.pocnet.net/sheets/046/e/ECC40.pdf)

## Pinout (rimlock, bottom view)

Philips ECC40, valve book pages 320-333 (undated), p. 3:

| Pin | Electrode |
|---|---|
| 1 | heater |
| 2 | anode, first system |
| 3 | grid, first system |
| 4 | cathode, first system |
| 5 | anode, second system |
| 6 | grid, second system |
| 7 | cathode, second system |
| 8 | heater |

## Related tubes

- Similar data, other pins or heater: `12AU7`, `12AT7`

## Search log

- ✓ frank.pocnet.net/sheets/046/e/ECC40.pdf — Philips ECC40, valve book pages 320-333 (undated)
- ✓ frank.pocnet.net/sheets/030/e/ECC40.pdf — Philips ECC40 (1953)

## Notes

- Rimlock base; no noval tube plugs into its socket.
