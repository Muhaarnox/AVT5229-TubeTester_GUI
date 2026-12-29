# ECL86 — Datasheet Extract

Primary: `ECL86`  
Same tube: `6GW8`  
Topology: triode and output pentode in one envelope  
Base: noval, 9 pins, no top cap  
Heater: 6.3 V / 0.66 A between pins 4 and 5  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [ECL86_philips.pdf](ECL86_philips.pdf) | Philips ECL86 (1970) | 11 | <https://frank.pocnet.net/sheets/010/e/ECL86.pdf> |
| [ECL86_philips_handbook.pdf](ECL86_philips_handbook.pdf) | Philips ECL86 (1961, tentative) | 14 | <https://frank.pocnet.net/sheets/030/e/ECL86.pdf> |

## Operating points

| Class | Circuit | Connection | Ua, V | Ug2, V | Ug1, V | Rk, Ω | Ia, mA | Ig2, mA | S, mA/V | Ri, kΩ | µ | Ra, Ω | Pout, W | THD, % | Sheet | Remark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | single | triode | 250 |  | −1.9 |  | 1.2 |  | 1.6 |  | 100 |  |  |  | [1] | triode system; characteristic point; the 1962 tentative sheet gives the same |
|  | single | tetrode / pentode | 250 | 250 | −7 |  | 36 | 6 | 10 | 48 | 21 |  |  |  | [1] | pentode system; characteristic point; mu is the g2-g1 factor; the 1962 tentative sheet gives the same |
| A | single | tetrode / pentode | 250 | 250 |  | 170 | 36 | 6 |  |  |  | 7000 | 4 | 10 | [2] | pentode system; measured with Vk constant; ia, ig2 without signal; the 1961 tentative sheet gives the same |
| A | single | tetrode / pentode | 250 | 250 |  | 270 | 26 | 4.4 |  |  |  | 10000 | 2.8 | 10 | [2] | pentode system; measured with Vk constant; ia, ig2 without signal; the 1961 tentative sheet gives the same |
| AB | push-pull | tetrode / pentode | 250 | 250 |  | 90 | 32.5 | 5.6 |  |  |  | 8200 | 10 | 5 | [2] | pentode systems of two tubes; ua and ug2 are the one supply voltage printed; common cathode resistor; ia, ig2 per tube without signal |
| AB | push-pull | tetrode / pentode | 300 | 300 |  | 130 | 31 | 5.5 |  |  |  | 9100 | 13.6 | 4 | [2] | pentode systems of two tubes; ua and ug2 are the one supply voltage printed; common cathode resistor; ia, ig2 per tube without signal |
| AB | push-pull | tetrode / pentode | 250 | 250 |  | 84 | 35 | 5.6 |  |  |  | 8200 | 10 | 4.5 | [3] | pentode systems of two tubes; tentative data, superseded by the 1970 sheet; ua and ug2 are the one supply voltage printed; common cathode resistor; ia, ig2 per tube without signal |
| AB | push-pull | tetrode / pentode | 300 | 300 |  | 132 | 31 | 5 |  |  |  | 9100 | 14.3 | 5 | [3] | pentode systems of two tubes; tentative data, superseded by the 1970 sheet; ua and ug2 are the one supply voltage printed; common cathode resistor; ia, ig2 per tube without signal |

[1] Philips ECL86 (1970), p. 2  
[2] Philips ECL86 (1970), p. 4  
[3] Philips ECL86 (1961, tentative), p. 4  

## Maximum ratings

Pentode:

| Limit | [1] | [2] |
|---|---|---|
| Ua, V | 300 (550 cold) | 300 (550 cold) |
| Ug2, V | 300 (550 cold) | 300 (550 cold) |
| Pa, W | 9 | 9 |
| Pg2, W | 1.8 (3.25 peak) | 1.8 (3.25 peak) |
| Ik, mA | 55 | 55 |
| Ih, mA (nominal) | 660 | 700 |

Triode:

| Limit | [3] | [4] |
|---|---|---|
| Ua, V | 300 (550 cold) | 300 (550 cold) |
| Pa, W | 0.5 | 0.5 |
| Ik, mA | 4 | 4 |
| Ih, mA (nominal) | 660 | 700 |

[1] Philips ECL86 (1970), p. 1, 5, design centre  
[2] Philips ECL86 (1961, tentative), p. 1, 4  
[3] Philips ECL86 (1970), p. 1, 5, design centre  
[4] Philips ECL86 (1961, tentative), p. 1, 4  

## Capacitances

- pentode: grid to all but the anode 10, grid to anode 0.4 pF (Philips ECL86 (1970), p. 2, the grid to anode value an upper bound; that of the anode to the rest is not printed)
- triode: grid to all but the anode 2.3, grid to anode 1.4, anode to all but the grid 2.5 pF (Philips ECL86 (1970), p. 2)

## Pinout (noval, bottom view)

Philips ECL86 (1970), p. 1:

| Pin | Electrode |
|---|---|
| 1 | grid, triode |
| 2 | cathode, triode |
| 3 | grid 2, pentode |
| 4 | heater |
| 5 | heater |
| 6 | anode, pentode |
| 7 | cathode, pentode + grid 3, pentode + shield or metal shell (not grid 2) |
| 8 | grid 1, pentode |
| 9 | anode, triode |

## Related tubes

- Same pins, other ratings or heater: `PCL86`
- Similar data, other pins or heater: `ECL82`

## Search log

- ✓ frank.pocnet.net/sheets/010/e/ECL86.pdf — Philips ECL86 (1970)
- ✓ frank.pocnet.net/sheets/030/e/ECL86.pdf — Philips ECL86 (1961, tentative)

## Notes

- Two systems with separate cathodes; the pentode cathode also carries g3 and the screen.
- The PCL86 is the same tube with a 0.3 A series heater.
