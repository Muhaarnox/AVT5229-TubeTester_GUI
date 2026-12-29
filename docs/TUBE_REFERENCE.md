# Tube Reference

The tube reference answers "what is this tube and how does it go into the
tester": its other names in any script, its kind, base and heater, the
pinout drawn the way datasheets draw it, how the tester's socket panel or
the external connector reaches each pin, the typical modes of the tester
card and of the datasheets with S, Ri and μ, the reference models, the
user's own records of the type and the local datasheets.

It is one widget shown in two kinds of place:

- the **picker window** opens instead of a drop-down list of tube types
  (a click on the list, or typing while it has focus, opens it with the
  typed text in the search); the row chosen becomes the list's item and
  everything that follows the list follows the choice as before. It
  serves the lists of the Measure and Tube health tabs, the simulator
  window (only the tubes with a reference model, each under its own name)
  and the model dialog's reference parameters (only the tubes with a
  reference model of the type chosen; the list gets the model's key, so
  ECC83 or 6Н2П find 12AX7);
- the **Reference tab**, the last tab of the main window, with actions
  that set the tube on Measure or Tube health and open the user's scans
  of the type in Compare.

## Rows

One row per tester entry (`config/lamps.json`), then one per catalogue
tube no tester entry serves. The latter are **for calculation only**:
they can be looked up and modelled, not measured, and are shown in violet
italics; the picker does not let them be chosen for a measurement.

A row joins the tester card, the catalogue tube and section behind it,
the reference model it uses (`config/tube_params.json`) and how many
scans and Tube health records the user has of the type — counted from
the file names in the stores, read only. A tester entry the catalogue
does not describe yet still has a row, with the one name it has and the
kind its card gives.

A model that belongs to another catalogue tube is **borrowed** and said so
("model of 12AX7"). The catalogue is the one list of names in the program:
the simulator, the model dialog and the SPICE export find the reference set
of a tube by it too.

## Search

The query and every name are folded the same way: compatibility
normalisation (full-width characters become ordinary ones), case folding,
and only letters and digits kept (spaces, dashes and dots do not matter).
Each name yields up to three keys: as written, transliterated, and with
letters of another script replaced by the Latin letters they look like;
the two letter tables are catalogue data. A query matches a name when one
of its keys is part of one of the name's keys.

Rows found by their own type come before rows found by another name;
within each, an exact match comes before a match at the start, before a
match anywhere. When some rows were found by another name, the table
shows a "Found by" column naming it.

## Filters and the table

Kind buttons (all, triodes, dual triodes, pentodes and tetrodes,
triode-pentodes), socket (a panel letter, the external connector, or no
socket), base, heater class (6.3 V, 12.6 V, series string by current,
other), "I have measurements", "the tester can test it" (a tester entry,
or a tube for calculation only whose heater and some datasheet mode are
within the reach of the tester: the voltages of the anode and the screen,
the anode current and the bias, which the tester takes down to −24 V only;
where a sheet gives a cathode resistor in place of the bias, the bias is
what the resistor makes of the current. The card names what is out of
reach), and the values the table shows: the tester card's
mode or, for a pentode, its triode-connected mode where the card gives
one.

Columns: a tick for the comparison of types, type, found by, kind,
socket, Ua, Ug2, Ug1, Ia, Ig2 (the typical mode the tester measures at,
tinted blue), S, Ri, μ (tinted green) and Pa max. Value columns sort as
numbers; a missing value is a dash and sorts last (a zero grid bias is a
value). "Only marked" keeps the ticked rows.

**Favourites.** The ☆ in the head of the card gives the tube a star; the
star shows in the table next to the tick, and the ★ box of the filter bar
keeps only the rows that have one. The list is stored at once in
`config/view.json` (`favourite_tubes`) and is the same in the tab and in
every picker. What could not be stored is said, and the star is taken back.

## Comparing types

Two to four rows ticked in the first column are compared side by side;
the first one ticked is the **base** and the others are read against it.
The ticks stay through any search and filter, so tubes found one by one
can be compared. "Mark analogs of the selected" ticks the selected row
and its analogs — other entries of the same tube, the tubes the
catalogue links to it, then the nearest by values — up to four, the
selected one the base. The area under the table switches between the
card and the comparison; it looks the same in the picker window and on
the tab. The comparison has four pages:

- **Parameters** — kind, base and socket, heater, the tester card's mode
  and its S, Ri and μ, the limits (Ua, Pa, Pg2 and Ik max), the reference
  models and the user's records. A value apart from the base's by 5 % or
  more is tinted, with the difference in per cent; every value names its
  source in its tooltip. A tube whose card measures two systems at once
  is named under the table: its current, S and limits are the pair's.
- **Pinouts** — the drawings side by side and, for each tube, what its
  pinout means against the base's, pin by pin: the same pinout (it goes
  into the base's socket the same way), another one (which pins differ,
  and what the base's socket would drive into them), another base, or a
  pinout the reference does not have. A pin wired to nothing outside
  (connected inside or free) is alike on both; beam plates count as the
  suppressor they replace. Each sheet numbers the systems of a tube as it
  likes, so the systems are matched whichever one a sheet calls first (a
  tie keeps the sheets' own numbering, and a match found only so says
  that the sheets number them the other way round). The heater of each
  tube against the base's: by its power, where the two take other voltages.
- **Modes** — the tester card's mode, then the datasheet modes grouped by
  kind (class family A, AB or B, or a characteristic point; circuit;
  connection: pentode, ultra-linear, with the screen on the anode, triode),
  the first of each kind with its source. The own connection of a tube is
  one kind for triodes and pentodes alike, so the two meet in one row; in
  the rows of another connection (ultra-linear, the screen on the anode) a
  triode reads "not in its datasheet", like a pentode whose sheet gives
  none. A card of one system shows the modes of that system only; a value derived,
  not printed, carries a star, and the datasheet's notes on the modes of a
  cell are in its tooltip.
- **Curves** — the reference model of each tube on common grid levels (a
  round step spanning the tubes' biases, zero bias among them where a tube
  stands there) and the screen voltage of the
  first tube with a screen that gives one (by its card, else by any of
  its datasheet modes): tubes by line style, levels by colour, each
  tube's Pa max in grey in its line, the tester modes rated at that
  screen voltage as points (of a tube for calculation only, its datasheet
  mode). The scale of the current is what the tubes carry within their Pa
  max: a power triode would leave the rest of them on the zero line; what
  goes past it is named under the plot. A model two tubes share is drawn
  once; a tube without a model,
  a tube with a screen when no tube gives a screen voltage, and a model
  that did not load are named under the plot.

## The card

- **Header**: the type, its other names, kind, base and heater, and
  badges — the panel socket or the external terminals, whether the tester
  can test it, the reference models (and whose, when borrowed), the
  user's records. At its right the local datasheets and the star.
- **Modes and SRK**: the tester card's mode, its triode-connected mode,
  then every datasheet mode with its source and page. Where a datasheet
  mode is taken at the card's own point, values the card states
  otherwise are highlighted. A value not printed in the datasheet but
  computed carries a star and a note. An ultra-linear mode names the tap of
  the output transformer its screen is on, in per cent of the anode
  winding's turns. Beside: limiting values (for a tube
  of two systems it is said whether they are of one or of both; *Ik max* is
  the cathode current — the limit a sheet prints, where it prints one),
  capacitances (a dash for one no sheet prints; those of a borrowed set are
  called so) and the card's socket and warm-up. A tube whose limits are
  printed for forced air (GU-29) says what it stands without it.
- **Pinout and wiring**: the drawing (below), the legend of electrodes,
  the heater pins of the heater option the card uses, the source of the
  pinout and how far it can be trusted: checked against the wiring of
  the panel socket, two datasheets agree, one datasheet only, or not
  entered. Then the panel with the tube's socket highlighted, the pins
  the tester's anodes and heater reach and the pins connected inside the
  tube. For the external connector: which terminal goes to which pin,
  derived from the pinout, and the series resistors of the panel. A card
  measuring one system of a two-system tube has that system on the anode
  the card measures with (anode 2 where the card names it) and the other
  system on the other anode — the cards of the two systems share one
  adapter; the check against a panel socket asks the same of the socket.
  A card that measures both systems at once has the anodes of both on the
  first terminal. A shield brought out together with a grid (pin 2 of the
  PCC84) goes with the grid, not to the ground terminal. Where the systems
  share their screen grid and the card measures one of them, the page
  warns of the other (see *Tubes of two systems* below).
- **Analogs**: other names of the same tube (values "="), related tubes
  (same socket, or similar) and the nearest tubes by S, Pa max and Ri
  (μ where a row has no Ri), with values differing from the tube
  selected highlighted.
- **Models**: the parameters of the Koren, Reefman and Dempwolf reference
  models in the notation of their papers, and their Ia(Ua) curves around
  the tester's mode with the Pa max hyperbola and the tester's point (a
  tube for calculation only: around its datasheet mode, named so; a mode
  without Ia still places the curves, with no point). On
  its second side, **My scans**: the user's scans of the type, up to four
  of which can be laid over the model. The first one ticked sets the
  regime — its mode (with the screen on the anode the model is read on
  that line) and its screen voltage, or the distance its screen kept from
  the anode; a scan taken otherwise cannot join, and says why. With the
  screen on the anode the current — of the card, of the model and of the
  scans — is that of both electrodes, as a data sheet gives it. The line under the
  table of parameters says what the curves are drawn at: the tester's mode, or that
  of the ticked scans. The model is drawn on the grid levels of all the scans
  ticked in solid lines, the scans as points with a marker each, a colour
  per level (the readings of one setpoint in two scans, a few hundredths
  of a volt apart, are one level); a level the protection cut down to one
  point is not drawn. A
  table gives S, Ri and μ as each scan file records them against the
  card (μ of a pentode scan is S·Ri and is not compared with the card's
  μ of grid 1 to grid 2) and Ia read off the scan's curves at the card's
  point against the model there. A reference model is not the card, and
  a scan apart from it is no verdict on the tube: that is what Tube
  health is for. The scan files are only read. On the Reference tab
  **Open in Compare →** shows the ticked scans in the Compare tab: its table
  narrowed to the type with the other filters cleared, these scans ticked,
  drawn and in sight (the picker window, which opens over the place it was
  called from, has no such button). Back on the Reference tab they are still
  ticked, until another row is chosen.
- **My measurements**: the user's scan files of the type, newest first, with the
  lamp ID, the time and the name as each file says them.
- **Datasheets**: the local copies of the tube's datasheets, opened in the
  system's viewer; no copy — no link to a web site. A copy is named
  `<tube>_<publisher>.pdf` after the document inside it — the publisher on
  its first page, with one more word where one publisher has several — and
  the window shows that name. The folder is `datasheets_dir` of
  `config/app.json`; when it is not there, the page says so and names it.

## The pinout drawing

The base is seen from below (the pin side), the pins numbered clockwise
from the gap or key, and turned so that the heater pins sit at the
bottom; a view from above mirrors it. Inside the outline stands an
upright symbol: anode at the top, heater at the bottom. Electrodes are
bold — the anode a bar, grids rows of dashes, the cathode a bracket, the
heater a small chevron under the cathode, a directly heated filament a
chevron in the cathode's place, beam plates upright beside the grids, an
internal shield a dashed line. A two-system tube shows its systems side
by side, each next to its own pins; an electrode common to both spans
them. Thin leads leave an electrode sideways, each in its own channel,
and run straight to the edge of their pin; a lead crossing another
interrupts the one under it. Electrodes joined inside the tube (a
suppressor or beam plates tied to the cathode) meet the lead of the
electrode they are tied to at a dot. Pins connected inside the tube or
left free get no lead.

A pin's label stands just outside it: centred above and below the base,
leaning away from it at the sides, so that a long label (the cathode,
suppressor and shield of a triode-pentode on one pin) never covers its
pin, nor any other pin, top terminal or label; the base is drawn smaller
rather than let a label run past the edge. Top terminals with a pin of the
base right between them (pin 4 of a septar) stand further out on the side
of their systems, their leads slanting, so that the label of that pin
keeps its place above it.
The mark of the base is drawn too: the gap of a miniature base, the key
of an octal spigot, the pip of a rimlock skirt, the bayonet pin of a
jumbo four-pin base (whose four pins are all of one size, unlike the two
heavy filament pins of a UX4 base). A septar (seven pins sealed into the
glass, as on the 829B and GU-29) has no mark: its heavy cathode pin 4,
drawn larger, is the reference, and its pin positions follow the
dimensioned bottom view of the RCA 829B sheet.

The geometry is computed without the user interface (`lm19/pinout_layout.py`),
so every rule is checked without pixels: one lead per electrode and pin,
ending on its pin; none to a pin with nothing to wire; heater pins at the
bottom; the view from above a mirror; each system next to its pins.

## `config/tube_catalog.json`

```json
{
  "_schema_version": 1,
  "search": {"transliteration": {"<letter>": "<latin>"},
             "lookalike": {"<letter>": "<latin>"}},
  "basings": {
    "9A": {"base": "noval",
           "pins": {"1": ["a:1"], "2": ["g1:1"], "3": ["k:1"], "4": ["h"], "5": ["h"],
                    "6": ["a:2"], "7": ["g1:2"], "8": ["k:2"], "9": ["hct"]},
           "top_cap": [],
           "source": {"url": "https://...", "page": 1, "doc": "Maker TUBE (year)"},
           "cross_check": {"url": "https://...", "page": 1, "doc": "..."},
           "layout": {"turn": 18, "sections": ["2", "1"]}}
  },
  "tubes": {
    "12AU7": {"kind": "dual_triode", "basing": "9A",
              "heater": [{"uh": 6.3, "ih": 0.3, "between": [[9], [4, 5]]},
                         {"uh": 12.6, "ih": 0.15, "between": [[4], [5]]}],
              "names": [{"name": "ECC82", "relation": "equivalent", "origin": "EU"}],
              "related": [{"tube": "...", "relation": "pin_compatible"}],
              "modes": [{"class": "A1", "circuit": "single", "connection": "triode",
                         "ua": 250, "ug1": -8.5, "ia": 10.5, "s": 2.2, "ri": 7.7, "mu": 17,
                         "computed": [], "source": {"url": "...", "page": 2, "doc": "..."},
                         "note": "each unit"}],
              "tester": {"ECC82": null},
              "model": "12AU7"}
  }
}
```

- **Basing** — one per family of tubes wired alike. `base`: `noval`,
  `octal`, `b7g`, `rimlock`, `ux4`, `jumbo4`, `septar`. Every pin of the base is
  described by a list of electrode codes: `h`, `hct` (heater centre tap),
  `f`, `fct` (filament of a directly heated tube and its tap), `k`, `g1`,
  `g2`, `g3`, `bp` (beam plates), `a`, `s` (internal shield), `ic`
  (connected inside, must not be wired), `nc` (free). A code of a
  multi-system tube carries its section: `1`, `2`, or `t`/`p` for the
  triode and pentode of a triode-pentode (`a:1`); a code without section
  in such a tube is common to both. Section 1 is the unit the datasheet
  calls first, otherwise the one whose anode is on the lower pin number.
  `top_cap` lists the electrodes on the one top terminal of the bulb; a
  bulb with several (two anodes brought out at the top) gives `top_caps`,
  a list of electrodes per terminal, instead. A top terminal is drawn
  above the system it serves (further out on its side when a pin of the
  base sits between the terminals), and the external connector's lead of
  its electrode goes to it. `layout` (optional)
  overrides the drawing where the automatic one comes out cramped: `turn`
  in degrees clockwise, `sections` from left to right.
- **Source** — every basing and every mode cites the original document
  (url, page, and what the document is); the local copy of a datasheet
  is found by its file name, not stored here.
- **Heater** — one option per way of heating: a voltage and/or a current
  between two terminals, each a group of pins joined together. The tester
  card picks the option by voltage (or by current for a card heated by
  current).
- **Names** — other names of the same tube, in any script, with
  `relation` `equivalent` or `variant` and `origin` (`US`, `EU`, `GB`,
  `SU`, `CN`, `JP`). **Related** — other catalogue tubes:
  `pin_compatible` (same socket, other values) or `similar`. A link holds
  both ways: entered on one tube, it is shown on both.
- **Modes** — `class` (`A`, `A1`, `A2`, `AB`, `AB1`, `AB2`, `B`, or `null`
  for a static characteristic point), `circuit` (`single`, `push_pull`),
  `connection` (`triode`, `pentode`, `triode_connected`, `ultralinear`), and
  optionally the `section` the mode is of, where the systems of a tube have
  modes of their own (ECC832; of a triode-pentode the connection tells), and
  any of `ua`, `ug2`, `ug1` (V), `rk` (Ω), `ia`, `ig2` (mA per tube), `s`
  (mA/V), `ri` (kΩ), `mu`, `ra` (Ω, plate to plate in push-pull), `pout` (W,
  the whole stage), `thd` (%), `tap` (% of the turns of the anode winding
  between the supply and the screen's tap: given with `ultralinear` and only
  with it); `computed` names the values not printed but derived. The voltages
  of a mode are those of the tube, from its cathode: where a sheet prints them
  from the ground over a cathode resistor, they are computed.
- **Tester** — the `lamps.json` entries the tube serves: `null` for the
  whole tube, a section for an entry measuring one system, or
  `{"section": "p", "model": "<key>"}` for a system with a model of its
  own. What an entry of the whole tube measures follows from its card:
  with two anodes the systems in turn, with one anode both at once.
- **Model** — a key of `config/tube_params.json`.
- **Still air** (optional, `still_air`) — for a tube whose limits are printed
  for forced air: `pa`, the dissipation of all its anodes together without
  it (W), and its `source`.

A malformed entry is skipped with a WARNING, and the window says how many
entries could not be read.

## Tubes of two systems

The tester has two anode terminals, of which a relay feeds one at a time,
and one terminal each for grid 1, grid 2 and the cathode. A card says how
the tube is measured with them:

- **in turn** — two anodes, the user selects which (an ECC83);
- **one system** — the entry names its section and the card the anode it
  is on (the two halves of an ECC832, the pentode of an ECL82);
- **both at once** — one anode and no section: the anodes of the tube are
  joined on the first terminal, and the current, S and the limits of the
  card are those of the pair. Only a socket of the user's own can be wired
  so; the panel sockets keep the anodes apart.

The systems of a GU-29 (and of the 829B) have **one screen grid between
them**. Measured in turn, the system whose anode is not fed still has its
grid bias and the screen voltage, and the screen collects its cathode
current: the 829B sheet shows about 13 mA of screen current per unit at
200 V on the plate and about 46 mA at 0 V (Ug2 200 V, Ug1 −10 V). The
screen current then read is not that of the system measured, and the screen
may be overloaded. So the tube has two cards:

- `GU-29` — both at once, the ordinary way;
- `GU-29_half` — one half, with its own limits (half the dissipation of the
  anodes and of the screen), for choosing a tube with well-matched halves
  for push-pull. The other half needs an **external supply**: the same Ua
  on its anode, taken off the tester's terminal, or a negative voltage on
  its grid 1, taken off G1 (the GU-29 sheet measures one half with the
  other at −100 V). Without it the screen current trips the Pg2 protection
  at half the tube's rating.

Measured on both anodes under one lamp ID, the two halves are compared by
the history of Tube health and by the Compare tab (the column of the
spread of the sections): the smaller, the better the tube suits a
push-pull stage.

The card also tells the anode to the tester: a scan, a Tube health test
and an S/R/K measurement each set the tester's anode selector before any
voltage, and "From lamp" of the Manual tab loads the anode with the
voltages.

## `config/sockets.json`

The tester's socket panel: for each socket letter its base, which tester
signal reaches which pin (`A1`, `A2` — the tester's anodes, `G1`, `G2`,
`K`, `SCR`, `H1`, `H2`), the series resistors on the panel per signal,
and the socket's place on the front (column and row). The external
connector has its letter and the order of its terminals.

## What the data is checked against

The tests check the shipped catalogue against its own rules and against
the panel: codes only from the registries, pins within the base, a source
for every basing and mode; every tester entry served by exactly one
catalogue tube and every reference model used by one; for each entry on a
panel socket, every wired pin of the socket lands on an electrode it may
drive (anode, grid, screen, cathode, heater) — for a triode card, whose
screen supply stays off, the screen pin of the socket only on an
electrode that may sit near ground — and the card's heater matches a
heater option on the socket's heater pins; a name belongs to one tube
only; modes physically plausible. A pinout that contradicts the panel
socket it is measured in fails the tests before it can reach the window,
unless it is a known finding about the tester card itself: the window
then shows the misfit with its reasons.

The cards are checked against the catalogue as well: the reference model
found by the name of an entry is the one the catalogue names for it; the
wiring told for the external connector gives every electrode the card
needs exactly one feed; a card measuring both systems at once stands on
the external connector, and is two of the cards of one system (twice the
current, S and limits, half the load); a system a sheet describes as that
of another type (ECC832) has the values and limits of that type's card.

The values of the cards are checked against the sheets
(`tests/test_cards_follow_the_sheets.py`). A card that stands at a static
point of one of its sheets carries the current, the screen current and the S
printed there; the S, Ri and μ of a triode fit together (S·Ri = μ); the
point of a card lies within its limits (but for the 6P18P: 180 V and 73 mA
are 13 W of a tube rated at 12). Every limit is one of those the
tube's sheets print (`tests/test_data/sheet_limits.json` — 120 rows, each
with its sheet and page) or has a written reason, and none stands above the
highest its own sheets print. The reference models are checked against the
static points: see *The Program's Reference Sets* in
[SPICE_KOREN_MODELS.md](SPICE_KOREN_MODELS.md).

## Sources

### AVT5229 — "Miernik lamp elektronowych" (Elektronika Praktyczna 4/2010)
- url: <https://serwis.avt.pl/manuals/AVT5229.pdf>
- type: hardware description
- local copy: `external_sources/AVT5229_article_EP_5-2010.pdf`
- role in this document: how the anode terminals are fed (*Tubes of two
  systems*)
- note: Figure 4, relay REL2 switches the anode supply to A1 or A2: the
  terminal not selected is an open contact, not a ground. Diode D13 keeps
  an outside voltage from flowing back into the anode supply.

### 829B — RCA data sheet (7-63)
- url: <https://frank.pocnet.net/sheets/049/8/829B.pdf>
- type: datasheet
- local copy: `external_sources/lamp_datasheets/829B_rca.pdf`
- role in this document: the screen current of a unit whose plate is not fed
- note: page 12, grid-No.2 current of each unit against the plate voltage
  at Ug2 200 V; page 1, transconductance 8500 µmhos and grid-2-to-grid-1
  mu 9 for each unit at 60 mA.

### AVT1694 — "Tester lamp elektronowych" (Elektronika Praktyczna 8/2012)
- url: <https://serwis.avt.pl/manuals/AVT1694.pdf>
- type: hardware description
- local copy: `AVT1694.pdf` in the repository root
- role in this document: the wiring of the socket panel (`config/sockets.json`)
- note: Figure 1 gives the socket panel: which tester signal reaches which
  pin of sockets A–I, the series resistors, and the external terminals.
