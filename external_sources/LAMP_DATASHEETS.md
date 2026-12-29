# Lamp Datasheets

Data sheets of vacuum tubes: the PDFs, one note per tube with what was read in them, and this index.

## Layout

Each tube has its own note `<Tube>.md` in `lamp_datasheets/`: the local copies with their addresses, the operating points,
the maximum ratings and the pinout, each with the document and the page it was read on, the capacitances where they were read on a
sheet of the tube, the related tubes, the search log and remarks. A page number counts from the first page of the PDF.

The PDFs stand beside the notes as `<Tube>_<publisher>.pdf`:

- `<Tube>` is the name of the note, in Latin letters (`6Zh4`, not `6Ж4`), usually the western name of the tube.
- `<publisher>` is the one **printed on the first page**, not the site or the collection the file comes from. The Soviet
  handbook pages name none: they carry the site they were taken from (`_eandc`, `_frank`).
- `_philips` are the sheets of 1968–70, `_philips_handbook` the older trilingual ones of the Electronic Tube Handbook where a tube has both.
- A third part tells two documents of one publisher apart (`ECC35_mullard_1147.pdf`) or names the tube the document is about
  (`6S2S_tungsol_6J5.pdf`).
- `duplicates/` holds second copies and other scans of documents that are in the folder; nothing refers to them but the notes.

When two or three searches find no data sheet, the note is still written, with the search log saying so.

Text copied from a site that has data in tables but no PDF: `<Tube>_<site>_extract.md`.

## Index

### Triodes (single)
- [6S2S](lamp_datasheets/6S2S.md) — 6J5GT; µ 20

### Triodes (dual)
- [12AX7](lamp_datasheets/12AX7.md) — ECC83; µ 100
- [12AT7](lamp_datasheets/12AT7.md) — ECC81; µ 60
- [12AU7](lamp_datasheets/12AU7.md) — ECC82; µ 17–20
- [6DJ8](lamp_datasheets/6DJ8.md) — ECC88, 6922; µ 33, wired as the ECC85
- [6SN7](lamp_datasheets/6SN7.md) — 6N8S (`6Н8С`); octal, µ 20
- [6SL7](lamp_datasheets/6SL7.md) — 6N9S (`6Н9С`); octal, µ 70
- [6SC7](lamp_datasheets/6SC7.md) — octal, µ 70, **common cathode on pin 6**
- [6AS7](lamp_datasheets/6AS7.md) — 6N13S (`6Н13С`); low-µ power triode
- [6N3P](lamp_datasheets/6N3P.md) — 2C51, 5670; **heater on pins 1 and 9**
- [6N6P](lamp_datasheets/6N6P.md) — `6Н6П`; power triode, µ 20
- [6N30P](lamp_datasheets/6N30P.md) — `6Н30П`; high slope and current
- [6N7S](lamp_datasheets/6N7S.md) — 6N7; µ 35, common cathode
- [ECC85](lamp_datasheets/ECC85.md) — 6AQ8; for VHF front ends, µ 57
- [ECC91](lamp_datasheets/ECC91.md) — 6J6; B7G, common cathode
- [ECC99](lamp_datasheets/ECC99.md) — JJ; power triode, µ 22
- [ECC40](lamp_datasheets/ECC40.md) — rimlock base
- [E180CC](lamp_datasheets/E180CC.md) — 7062; for computer circuits
- [E182CC](lamp_datasheets/E182CC.md) — 7119; for computer circuits, **heater tap on pin 8**
- [PCC84](lamp_datasheets/PCC84.md) — 7AN7; VHF cascode pair, 0.3 A / 7 V heater, **pinout not the ECC8x one**
- [PCC85](lamp_datasheets/PCC85.md) — 9AQ8; the ECC85 with a 0.3 A / 9 V heater
- [6S19P](lamp_datasheets/6S19P.md) — `6С19П`; single power triode for regulators
- [6N1P](lamp_datasheets/6N1P.md) — `6Н1П`; µ 35, pin 9 internal shield
- [6N2P](lamp_datasheets/6N2P.md) — `6Н2П`; µ 97.5, pin 9 internal shield
- [6N5S](lamp_datasheets/6N5S.md) — `6Н5С`; low-µ power triode, octal
- [ECC35](lamp_datasheets/ECC35.md) — CV569; octal, µ 68
- [ECC832](lamp_datasheets/ECC832.md) — 12DW7, 7247; an ECC83-type and an ECC82-type system
- [PCC88](lamp_datasheets/PCC88.md) — 7DJ8; the ECC88 with a 0.3 A heater

### Triodes (directly heated)
- [300B](lamp_datasheets/300B.md) — 5 V coated filament; 40 W (1939), 36 W (1950)
- [2A3](lamp_datasheets/2A3.md) — 2.5 V coated filament; 15 W
- [845](lamp_datasheets/845.md) — 10 V thoriated-tungsten filament; 100 W, jumbo base, no top cap
- [211](lamp_datasheets/211.md) — VT-4C; 10 V thoriated-tungsten filament; 75 W, jumbo base, no top cap

### Pentodes and beam tetrodes (small)
- [6AC7](lamp_datasheets/6AC7.md) — 1852, 6Zh4 (`6Ж4`); sharp cut-off, octal, no top cap
- [6SJ7](lamp_datasheets/6SJ7.md) — 6Zh8 (`6Ж8`); sharp cut-off, octal, no top cap
- [6F6](lamp_datasheets/6F6.md) — 6F6S (`6Ф6С`); 11 W
- [6V6](lamp_datasheets/6V6.md) — 6P6S (`6П6С`); 12 W (design centre), 14 W (design maximum)
- [6P1P](lamp_datasheets/6P1P.md) — `6П1П`; noval, 12 W
- [EF86](lamp_datasheets/EF86.md) — 6267; low-noise audio pentode
- [EL90](lamp_datasheets/EL90.md) — 6AQ5; B7G, 12 W
- [EL95](lamp_datasheets/EL95.md) — 6DL5; B7G, 6 W
- [EL82](lamp_datasheets/EL82.md) — 6DY5; noval, 9 W
- [EL86](lamp_datasheets/EL86.md) — 6CW5; noval, 12 W, for low supply voltages
- [6P18P](lamp_datasheets/6P18P.md) — `6П18П`; noval, 12 W
- [EL84](lamp_datasheets/EL84.md) — 6BQ5, 6P14P (`6П14П`); noval, 12 W

### Pentodes and beam tetrodes (large)
- [EL34](lamp_datasheets/EL34.md) — 6CA7, E34L; 25 W
- [6L6](lamp_datasheets/6L6.md) — 6L6GC: 30 W; the sheets of the 6L6 and 6L6G are not here
- [KT66](lamp_datasheets/KT66.md) — GEC, JJ; 25 W
- [KT77](lamp_datasheets/KT77.md) — GEC, JJ; 25 W
- [7027](lamp_datasheets/7027.md) — 7027-A; g2 also on pin 1, g1 also on pin 6
- [KT88](lamp_datasheets/KT88.md) — 35 W design maximum, 42 W absolute
- [6550](lamp_datasheets/6550.md) — 35 W design centre, 42 W design maximum
- [KT120](lamp_datasheets/KT120.md) — 60 W

### Dual beam tetrodes (RF)
- [GU-29](lamp_datasheets/GU-29.md) — `ГУ-29`, 829B; anodes on two top leads

### Triode-pentodes
- [ECL82](lamp_datasheets/ECL82.md) — 6BM8
- [ECL86](lamp_datasheets/ECL86.md) — 6GW8
- [PCL86](lamp_datasheets/PCL86.md) — 14GW8; the ECL86 with a 0.3 A / 13.3 V heater

## Inventory

- **Notes**: 56 tubes, and 8 text extracts
- **PDFs**: 130, and 4 in `duplicates/`; every one is listed in a note

| Local documents of a tube | Tubes |
|---|---|
| 1 | 12: 211, 6DJ8, 6N30P, 6N5S, 6N6P, 6P1P, 6S19P, 845, ECC99, EL90, EL95, KT120 |
| 2 | 27: 2A3, 6AS7, 6N1P, 6N2P, 6P18P, 6SC7, 6SL7, 6SN7, 6V6, 7027, E180CC, E182CC, ECC35, ECC40, ECC832, ECC85, ECC91, ECL86, EF86, EL82, EL86, KT66, KT77, PCC84, PCC85, PCC88, PCL86 |
| 3 | 9: 12AX7, 6550, 6F6, 6L6, 6N3P, 6N7S, 6S2S, 6SJ7, ECL82 |
| 4 | 3: 12AT7, 12AU7, 6AC7 |
| 5 | 5: 300B, EL34, EL84, GU-29, KT88 |

Most PDFs are scans without a text layer, or with one that has errors: read the page image. Typeset documents whose text can be
extracted: `12AT7_jj.pdf`, `12AU7_jj.pdf`, `300B_jj.pdf`, `300B_we2016.pdf`, `6550_jj.pdf`, `6L6_jj.pdf`, `6N1P_svetlana.pdf`, `ECC832_jj.pdf`, `ECC99_jj.pdf`, `EL34_jj.pdf`, `EL34_jjII.pdf`, `EL84_jj.pdf`, `EL84_psvane.pdf`, `KT66_jj.pdf`, `KT77_jj.pdf`, `KT88_gec_1974.pdf`, `KT88_genalex.pdf`, `KT88_jj.pdf`.

Not in the folder: sheets of the 6L6 and 6L6G (the RCA manual RC-30, `theory/rca_receiving_tube_manual_rc30.pdf`, has the 6L6
next to the 6L6GC), of the 6SN7GTA and GTB, of the 6F6S and 6V6S under their own names.

## Former file names

Until 2026-12-13 many files carried the name of another publisher — the series 127 of the host site was taken for RCA (it is Tung-Sol),
030 for Mullard (Philips), 049 for General Electric (RCA) — and two pairs stood under each other's names (ECC85 and ECC88, EF86 and
6AQ5). The table helps to find a document cited by its former name.

| Former name | Name now | Document |
|---|---|---|
| 12AT7_mullard | 12AT7_philips_handbook | Philips ECC81, handbook sheets (1955) |
| 12AT7_rca | 12AT7_tungsol | Tung-Sol 12AT7 (1951) |
| 12AU7_mullard | 12AU7_philips_handbook | Philips ECC82, handbook sheets (1954) |
| 12AU7_rca | 12AU7_tungsol | Tung-Sol 12AU7 (1962) |
| 12AX7_mullard | 12AX7_philips_handbook | Philips ECC83, handbook sheets (1954) |
| 12AX7_rca | 12AX7_tungsol | Tung-Sol 12AX7 (1947) |
| 211_ge | 211_rca | RCA 211 (1950) |
| 2A3_rca | 2A3_tungsol | Tung-Sol 2A3 (1945) |
| 2A3_ge | 2A3_rca | RCA 2A3 (1947) |
| 2A3_hb3 | duplicates/2A3_rca_hb3 | RCA 2A3 (1947), another scan |
| 2A3_tubezone | duplicates/2A3_rca_tubezone | RCA 2A3 (1947), another scan |
| 300B_we1950 | 300B_we1939 | Western Electric 300A/300B (1939) |
| 300B_frank | 300B_we1950 | Western Electric 300B, Bell System Practices AB46.300B (1950) |
| 300B_eh | 300B_we2016 | Western Electric 300B (2016) |
| 6550_rca | 6550_tungsol | Tung-Sol 6550 (1963) |
| 6550_ge | 6550_rca | RCA 6550 (1962) |
| 6AC7_rca | 6AC7_tungsol | Tung-Sol 6AC7/1852 (1947) |
| 6AC7_rtellason | 6AC7_rca | RCA 6AC7/1852 (1941) |
| 6AS7_rca | 6AS7_tungsol | Tung-Sol 6AS7G (1961) |
| 6DJ8_mullard | ECC85_philips_handbook | Philips ECC85 (1954) |
| ECC85_mullard | 6DJ8_philips_handbook | Philips ECC88 (1958) |
| 6F6_rca | 6F6_tungsol | Tung-Sol 6F6, 6F6GT/G (1943) |
| 6F6_tdsl | 6F6_rca | RCA 6F6 (1956) |
| 6F6_alt | 6F6_rca_cunningham | RCA Cunningham Radiotron RCA-6F6 (undated, tentative data) |
| 6L6_brimar | 6L6_ge | General Electric 6L6-GC ET-T1515A (1959) |
| 6L6_rca | duplicates/6L6_tungsol_copy | the same file as 6L6_tungsol.pdf |
| 6N3P_2C51 | 6N3P_tungsol_2C51 | Tung-Sol 2C51 (1962) |
| 6N3P_5670 | 6N3P_tungsol_5670 | Tung-Sol 5670 (1962) |
| 6SC7_brimar | 6SC7_ge | General Electric ET-T1370 6SC7/12SC7 (1956) |
| 6SC7_rca | 6SC7_tungsol | Tung-Sol 6SC7 (1943) |
| 6SJ7_brimar | 6SJ7_ge | General Electric 6SJ7/12SJ7 ET-T1400 (1956) |
| 6SJ7_rca | 6SJ7_tungsol | Tung-Sol 6SJ7, 6SJ7GT (1944) |
| 6SJ7_tdsl | 6SJ7_rca | RCA 6SJ7, 6SJ7-GT (1948) |
| 6SL7_rca | 6SL7_tungsol | Tung-Sol 6SL7GT (1959) |
| 6SN7_rca | 6SN7_tungsol | Tung-Sol 6SN7GT (1945) |
| 6V6_brimar | 6V6_ge | General Electric 6V6-GT/5V6-GT ET-T914 (1955) |
| 6V6_rca | 6V6_tungsol | Tung-Sol 6V6, 6V6GT/G (1941) |
| 845_rca | duplicates/2A3_rca_copy | the same file as 2A3_rca.pdf (a 2A3 sheet, not an 845 one) |
| 845_ge | 845_rca | RCA 845 (1940) |
| E180CC_mullard | E180CC_philips_handbook | Philips E180CC, handbook sheets (1958) |
| E182CC_mullard | E182CC_philips_handbook | Philips E182CC, handbook sheets (1958, tentative) |
| ECC40_mullard | ECC40_philips_handbook | Philips ECC40 (1953) |
| ECC40_philips | ECC40_philips_book | Philips ECC40, valve book pages 320-333 (undated) |
| ECC91_mullard | ECC91_tungsol | Tung-Sol 6J6, 6J6A (1956) |
| ECL82_mullard | ECL82_philips_handbook | Philips ECL82 (1956) |
| ECL82_rca | ECL82_tungsol | Tung-Sol 6BM8 (1960, pages missing) |
| ECL86_mullard | ECL86_philips_handbook | Philips ECL86 (1961, tentative) |
| EF86_philips | EL90_tungsol | Tung-Sol 6AQ5/6AQ5A (1959) |
| EL90_rca | EF86_philips | Philips EF86 (1970) |
| EF86_mullard | EF86_philips_handbook | Philips EF86 (1956) |
| EL34_mullard | EL34_philips_handbook | Philips EL34 (1959) |
| EL34_6CA7 | EL34_tungsol | Tung-Sol 6CA7 (1960) |
| EL84_mullard | EL84_philips_handbook | Philips EL84, handbook sheets (1955) |
| EL84_rca | EL84_tungsol | Tung-Sol 6BQ5 (1960) |
| EL95_mullard | EL95_philips | Philips EL95 (1957) |
| KT66_brimar | KT66_gec | GEC (M-O Valve Co.) KT66 issue 5 (1977) |
| KT88_alt | KT88_genalex_1974 | Genalex (M-O Valve Co.) KT88 issue 5 (1974) |
| KT88_keithsnook | KT88_gec_1974 | GEC (M-O Valve Co.) KT88 issue 5 (1974) |
| PCC84_philips | PCC84_radiotechnique | La Radiotechnique PCC84 (1956) |
| PCC84_mullard | PCC84_philips | Philips PCC84 (1954-57) |
| PCC85_mullard | PCC85_philips_handbook | Philips PCC85 (1955-57) |
| PCL86_mullard | PCL86_philips_handbook | Philips PCL86 (1961, tentative) |
