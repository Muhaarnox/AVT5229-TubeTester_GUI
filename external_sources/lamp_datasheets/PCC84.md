# PCC84 — Datasheet Extract

Primary: `PCC84`
Aliases: `7AN7`
Topology: dual triode for a VHF cascode: one grounded-cathode system (a, g, two cathode leads), one grounded-grid system (a′, g′, k′)
Base/Construction: noval 9-pin, all-glass, no top cap
Compiled: 2026-05-12, rewritten from the sheets 2026-12-13

## Local copies

| File | Source | Manufacturer | Notes |
|---|---|---|---|
| PCC84_philips.pdf | <https://frank.pocnet.net/sheets/030/p/PCC84.pdf> | Philips, editions of 11.11.1954, 6.6.1955 and 8.8.1957, 16 pages | scan |
| PCC84_radiotechnique.pdf | <https://frank.pocnet.net/sheets/050/p/PCC84.pdf> | La Radiotechnique, 10-56, 4 pages | scan |

## Typical operating point

Each system; Philips p. 3–4 and La Radiotechnique p. 1 agree:

| Parameter | Value | Unit |
|---|---|---|
| Ua | 90 | V |
| Ug1 | −1.5 | V |
| Ia | 12 | mA |
| S | 6 | mA/V |
| μ | 24 | — |
| Ri | 4 (La Radiotechnique only) | kΩ |

Heater: 0.3 A in a series string, 7 V (both sheets).

## Maximum ratings

Each system; Philips p. 6 (1955) and p. 7 (1957), La Radiotechnique p. 2:

| Parameter | Value | Unit |
|---|---|---|
| Va max | **180** | V |
| Va, cold (Vb0) | 550 (Philips) | V |
| Wa max | 2 | W |
| Ik max | 22 | mA |
| −Vg max | 50 (Philips) | V |
| Vk′f, cathode positive | 250, its DC part 180 | V |
| Vk′f, cathode negative; Vkf | 100 | V |

## Capacitances (pF, no external shield)

Philips p. 1 (La Radiotechnique p. 1: Cg 2.1, the rest the same):

| Grounded-cathode system | | Grounded-grid system | |
|---|---|---|---|
| Cag | 1.2 | Ca′g′ | 2.3 |
| Cg | 2.3 | Ca′k′ | 0.16 |
| Ca | 0.45 | Ck′(g′+f) | 4.7 |
| Cgf | < 0.25 | Ca′(g′+f) | 2.5 |
| | | Ck′f | 2.7 |

## Pinout (noval, bottom view)

Philips p. 1 and La Radiotechnique p. 2 agree. **Not the ECC8x order**: in
a socket wired for an ECC81, ECC82 or ECC83 the anode supply of one system
lands on a cathode and that of the other on a grid.

| Pin | Function |
|---|---|
| 1 | k′ |
| 2 | g′ and the internal shield |
| 3 | a′ |
| 4, 5 | heater |
| 6 | g |
| 7 | k (input lead, ki) |
| 8 | k (chassis lead, ko) |
| 9 | a |

## Search log

- ✓ frank.pocnet.net 030/p (Philips), 050/p (La Radiotechnique)

## Notes

- An earlier version of this extract gave a 9 V heater, Ua max 250 V, a
  point at 100 V and 15 mA and the pinout of the ECC8x family. None of it
  is in either sheet.
- Both PDFs are image-only scans.
