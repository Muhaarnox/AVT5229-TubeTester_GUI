# PCL86 — Datasheet Extract

Primary: `PCL86`  
Same tube: `14GW8`  
Topology: triode and output pentode in one envelope  
Base: noval, 9 pins, no top cap  
Heater: 13.3 V / 0.3 A between pins 4 and 5  
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Document | Pages | Source |
|---|---|---|---|
| [PCL86_philips.pdf](PCL86_philips.pdf) | Philips PCL86 (1968-69) | 11 | <https://frank.pocnet.net/sheets/010/p/PCL86.pdf> |
| [PCL86_philips_handbook.pdf](PCL86_philips_handbook.pdf) | Philips PCL86 (1961, tentative) | 14 | <https://frank.pocnet.net/sheets/030/p/PCL86.pdf> |

## Operating points

| Class | Connection | Ua, V | Ug2, V | Ug1, V | Rk, Ω | Ia, mA | Ig2, mA | S, mA/V | Ri, kΩ | µ | Ra, Ω | Pout, W | THD, % | Sheet | Remark |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|  | triode | 230 |  | −1.7 |  | 1.2 |  | 1.6 |  | 100 |  |  |  | [1] | triode system; characteristic point; the 1961 tentative sheet gives the same |
|  | tetrode / pentode | 230 | 230 | −5.7 |  | 39 | 6.5 | 10.5 | 45 | 21 |  |  |  | [1] | pentode system; characteristic point; mu is the g2-g1 factor; Ig2 is misprinted as 6.5 nA (the 1961 sheet prints mA) |
| A | tetrode / pentode | 200 | 200 | −4.7 | 115 | 35 | 6 |  |  |  | 5600 | 3.1 | 10 | [2] | pentode system; measured with Vk constant; grid voltage printed in brackets; ia, ig2 without signal |
| A | tetrode / pentode | 230 | 230 | −5.7 | 125 | 39 | 6.5 |  |  |  | 5100 | 4.1 | 10 | [2] | pentode system; measured with Vk constant; grid voltage printed in brackets; ia, ig2 without signal |
| A | tetrode / pentode | 230 | 230 |  | 115 | 40 | 6.7 |  |  |  | 5100 | 4 | 10 | [3] | pentode system; tentative data, superseded by the 1968 sheet; ua and ug2 are the supply voltage; measured with Vk constant; ia, ig2 without signal |
| A | tetrode / pentode | 200 | 200 |  | 65 | 46 | 7.6 |  |  |  | 4700 | 2 | 4 | [3] | pentode system; tentative data, superseded by the 1968 sheet; ua and ug2 are the supply voltage; measured with Vk constant; ia, ig2 without signal |

[1] Philips PCL86 (1968-69), p. 2  
[2] Philips PCL86 (1968-69), p. 4  
[3] Philips PCL86 (1961, tentative), p. 5  

## Maximum ratings

Pentode:

| Limit | [1] | [2] |
|---|---|---|
| Ua, V | 300 (550 cold) | 250 (550 cold) |
| Ug2, V | 300 (550 cold) | 250 (550 cold) |
| Pa, W | 9 | 9 |
| Pg2, W | 1.8 (3.25 peak) | 1.8 (3.25 peak) |
| Ik, mA | 55 | 55 |
| Ih, mA (nominal) | 300 | 300 |

Triode:

| Limit | [3] | [4] |
|---|---|---|
| Ua, V | 300 (550 cold) | 250 (550 cold) |
| Pa, W | 0.5 | 0.5 |
| Ik, mA | 4 | 4 |
| Ih, mA (nominal) | 300 | 300 |

[1] Philips PCL86 (1968-69), p. 1, 5, design centre  
[2] Philips PCL86 (1961, tentative), p. 1, 6  
[3] Philips PCL86 (1968-69), p. 1, 5, design centre  
[4] Philips PCL86 (1961, tentative), p. 1, 6  

## Capacitances

- pentode: grid to all but the anode 10, grid to anode 0.4 pF (Philips PCL86 (1968-69), p. 2, the grid to anode value an upper bound; that of the anode to the rest is not printed)
- triode: grid to all but the anode 2.3, grid to anode 1.4, anode to all but the grid 2.5 pF (Philips PCL86 (1968-69), p. 2)

## Pinout (noval, bottom view)

Philips PCL86 (1968-69), p. 1:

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

- Same pins, other ratings or heater: `ECL86`
- Similar data, other pins or heater: `ECL82`

## Search log

- ✓ frank.pocnet.net/sheets/010/p/PCL86.pdf — Philips PCL86 (1968-69)
- ✓ frank.pocnet.net/sheets/030/p/PCL86.pdf — Philips PCL86 (1961, tentative)

## Notes

- The ECL86 with a 0.3 A series heater. Philips prints 13.3 V for it.
- Two systems with separate cathodes; the pentode cathode also carries g3 and the screen.
