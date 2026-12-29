# ECL82 — Datasheet Extract

Primary: `ECL82`  
Same tube: `6BM8`  
Topology: triode and output pentode in one envelope  
Base: noval, 9 pins, no top cap  
Heater: 6.3 V / 0.78 A between pins 4 and 5  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [ECL82_philips.pdf](ECL82_philips.pdf) | Philips ECL82 (1969) | 6 | <https://frank.pocnet.net/sheets/010/e/ECL82.pdf> |
| [ECL82_philips_handbook.pdf](ECL82_philips_handbook.pdf) | Philips ECL82 (1956) | 32 | <https://frank.pocnet.net/sheets/030/e/ECL82.pdf> |
| [ECL82_tungsol.pdf](ECL82_tungsol.pdf) | Tung-Sol 6BM8 (1960, pages missing) | 3 | <https://frank.pocnet.net/sheets/127/6/6BM8.pdf> |

## Operating points

| Class | Circuit | Connection | Ua, V | Ug2, V | Ug1, V | Rk, Ω | Ia, mA | Ig2, mA | S, mA/V | Ri, kΩ | µ | Ra, Ω | Pout, W | THD, % | Sheet | Remark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | single | triode | 100 |  | 0 |  | 3.5 |  | 2.2 |  | 70 |  |  |  | [1] | triode system; characteristic point; the 1960 edition gives the same, the 1956 edition S 2.5 mA/V |
|  | single | tetrode / pentode | 170 | 170 | −11.5 |  | 41 | 9 | 7.5 | 16 | 9.5 |  |  |  | [1] | pentode system; characteristic point; mu is the g2-g1 factor; the 1960 edition gives the same, the 1956 edition Ig2 8 mA |
| A | single | tetrode / pentode | 200 | 200 |  | 330 | 35 | 7.8 |  |  |  | 4500 | 3.3 | 10 | [2] | pentode system; ua and ug2 are the supply voltage, screen through 470 ohm not decoupled; measured with Vk constant; ia, ig2 without signal; the 1960 edition gives the same |
| A | single | tetrode / pentode | 272 | 272 |  | 650 | 28 | 6.5 |  |  |  | 8000 | 3.5 | 10 | [2] | pentode system; ua and ug2 are the supply voltage, screen through 2200 ohm not decoupled; measured with Vk constant; ia, ig2 without signal; the 1960 edition gives the same |
| AB | push-pull | tetrode / pentode | 200 | 200 |  | 170 | 35 | 8 |  |  |  | 4500 | 9.3 | 6.3 | [2] | pentode systems of two tubes; supply voltages; common cathode resistor; ia, ig2 per tube without signal; the 1960 edition gives the same |
| AB | push-pull | tetrode / pentode | 250 | 200 |  | 220 | 28 | 5.8 |  |  |  | 10000 | 10.5 | 4.8 | [2] | pentode systems of two tubes; supply voltages; common cathode resistor; ia, ig2 per tube without signal; the 1960 edition gives the same |
| A | single | tetrode / pentode | 100 | 100 | −6 |  | 26 | 5 | 6.8 | 15 | 10 | 3900 | 1.05 | 10 | [3] | pentode system; 1956 edition, fixed bias; pout at 10 % distortion; mu is the g2-g1 factor |
| A | single | tetrode / pentode | 170 | 170 | −11.5 |  | 41 | 8 | 7.5 | 16 | 9.5 | 3900 | 3.3 | 10 | [3] | pentode system; 1956 edition, fixed bias; pout at 10 % distortion; mu is the g2-g1 factor |
| A | single | tetrode / pentode | 200 | 170 | −12.5 |  | 35 | 6.5 | 6.8 | 20.5 | 9.5 | 5600 | 3.4 | 10 | [3] | pentode system; 1956 edition, fixed bias; pout at 10 % distortion; mu is the g2-g1 factor |
| A | single | tetrode / pentode | 200 | 200 | −16 |  | 35 | 7 | 6.4 | 20 | 9.5 | 5600 | 3.5 | 10 | [3] | pentode system; 1956 edition, fixed bias; pout at 10 % distortion; mu is the g2-g1 factor |

[1] Philips ECL82 (1969), p. 2  
[2] Philips ECL82 (1969), p. 4  
[3] Philips ECL82 (1956), p. 3  

## Maximum ratings

Pentode:

| Limit | [1] | [2] |
|---|---|---|
| Ua, V | 300 (550 cold) | 300 (550 cold) |
| Ug2, V | 300 (550 cold) | 300 (550 cold) |
| Pa, W | 7 | 7 |
| Pg2, W | 2 (3.2 peak) | 1.8 (3.2 peak) |
| Ik, mA | 50 | 50 |
| Ih, mA (nominal) | 780 | 780 |

Triode:

| Limit | [3] | [4] |
|---|---|---|
| Ua, V | 300 (550 cold) | 300 (550 cold) |
| Pa, W | 1 | 1 |
| Ik, mA | 15 | 15 |
| Ih, mA (nominal) | 780 | 780 |

[1] Philips ECL82 (1969), p. 1, 5, design centre; in an audio stage; 5 W in a frame output stage  
[2] Philips ECL82 (1956), p. 1, 11; the 1960 edition of the sheet (p. 12) has 2 W for the screen  
[3] Philips ECL82 (1969), p. 1, 5, design centre  
[4] Philips ECL82 (1956), p. 11-12  

## Capacitances

- pentode: grid to all but the anode 9.3, grid to anode 0.3, anode to all but the grid 8 pF (Philips ECL82 (1969), p. 2, the grid to anode value an upper bound)
- triode: grid to all but the anode 2.7, grid to anode 4.4, anode to all but the grid 4.3 pF (Philips ECL82 (1969), p. 2)

## Pinout (noval, bottom view)

Philips ECL82 (1969), p. 1:

| Pin | Electrode |
|---|---|
| 1 | grid, triode |
| 2 | cathode, pentode + grid 3, pentode + shield or metal shell (not grid 2) |
| 3 | grid 1, pentode |
| 4 | heater |
| 5 | heater |
| 6 | anode, pentode |
| 7 | grid 2, pentode |
| 8 | cathode, triode |
| 9 | anode, triode |

## Related tubes

- Similar data, other pins or heater: `ECL86`, `PCL86`

## Search log

- ✓ frank.pocnet.net/sheets/010/e/ECL82.pdf — Philips ECL82 (1969)
- ✓ frank.pocnet.net/sheets/030/e/ECL82.pdf — Philips ECL82 (1956)
- ✓ frank.pocnet.net/sheets/127/6/6BM8.pdf — Tung-Sol 6BM8 (1960, pages missing)

## Notes

- Two systems with separate cathodes; the pentode cathode also carries g3 and the screen.
- `ECL82_tungsol.pdf` has only some pages of the sheet; it says so on top of the first one.
