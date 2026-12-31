# Research: 005 Blue Grism, Centre Slit and 2×2 Binning

## §0 Upstream check (constitution II), read 2026-12-31, before the plan

| Topic | PypeIt 3.0.1 | pyKOSMOS (last release v0.3.1, 2023-11-18; installed 0.3.8.1) |
|---|---|---|
| KOSMOS | not mentioned in the release notes 2.0.0 → 3.0.1 | arc templates per arm and slit (`<lamp><arm><slit>.spec`), matched by dynamic time warping |
| One lamp per frame | frames of different lamps are combined with `clip=False`, `subtract_continuum=True`; for the NGPS u channel each frame is blanked outside the band its lamp lights (3.0.0) | user combines them |
| Binned arcs | matching tolerance of Palomar/NGPS derived from the spectral binning (3.0.1); nothing on `full_template` | nothing |
| Quality of the arc fit | `rmstol`, default 0.1 px | none |
| Arc to science shift | one constant pixel shift from the sky spectrum; `excessive_shift`: `use_median` (default), `set_to_zero`, `continue`, `crash`. A fit linear in wavelength is a separate script, "unlikely to work well" bluewards of 6000 Å, where sky lines are sparse | none |

Sources: [release notes](https://pypeit.readthedocs.io/en/stable/whatsnew.html),
[wavelength calibration](https://pypeit.readthedocs.io/en/stable/calibrations/wave_calib.html),
[flexure](https://pypeit.readthedocs.io/en/stable/calibrations/flexure.html), [pyKOSMOS](https://github.com/jradavenport/pykosmos).

**Taken from upstream**: template per arm and slit; tolerance that follows the binning; a constant shift when sky lines are sparse, and an
unchanged solution when there are none. **Different**: (1) one line list per lamp frame instead of one combined frame, so a neon line can
never be taken for argon (stronger than blanking, and nothing is lost where bands overlap); (2) with 8 or more sky lines over 1500 Å the
correction stays a quadratic, as in v0.1; (3) without sky lines the spectrum is marked `WAVEREF = 'arc only'`, not silently kept.

## §1 Reference material (constitution VI)

- `resources/pykosmos_reference/arctemplates`: the six templates used (`Blue0.86-high`, `Red1.18-ctr`, three lamps each).
- `resources/pykosmos_reference/linelists`: `henear.dat` for cross-checks; `argon.dat` and `krypton.dat` list only lines above 10 800 Å.
- `massey_ccd_reductions.pdf`: gain and read noise from pairs of flats and biases, used in §3.
- [KOSMOS guide](https://www.apo.nmsu.edu/mainpage/kosmos/kosmosguide/): coverage of each grism and slit position; order-blocking filters.
- Lamp lines: [NIST ASD](https://physics.nist.gov/asd), air wavelengths.

## §2 Decisions

| # | Decision | Reason | Rejected |
|---|---|---|---|
| D1 | Lengths are written in detector pixels everywhere and converted by `conventions.binned` | one place, and unbinned results cannot change | separate settings per binning |
| D2 | Lamps are matched per frame, then fitted together | see §0 | sum of the frames |
| D3 | An arc set is Ne+Ar+Kr in one frame, or one frame of each lamp in a row with no other lamp repeated and no gap above 10 min | sets of these nights take 2–4 min; the next is an hour away | nearest frame of each lamp, which mixes flexure states |
| D4 | The nearest **complete** set is used; the distance in time is logged | one night ends with a lone neon frame | fitting neon alone: no line bluewards of 5037 Å |
| D5 | Lines added for the new set-ups are a separate list (`MORE_LINES`), not used for red low | FR-002: red low spectra must not change | one list |
| D6 | Truss lamps are not used | internal and truss lamps agree within 0.2 Å; helium has no template | — |
| D7 | Threshold for accepting a template: correlation ≥ 0.4 and 0.15 above the best at any other shift | right templates 0.86–0.94 against 0.13–0.31 | correlation alone |

## §3 To be measured before use

Gain, read noise and saturation at 2×2 (FR-007): flats and biases of 2026-01-20. Result → report.md.

## §4 Nights

2026-01-20 (2×2) is used for tuning, 2026-01-18 (1×1) is held out and searched once (SC-006; proposed in the spec, no objection).
The spec asks for one held-out night per grism. The red centre slit has a single night on sky, so it cannot have one; its limits are
the red low limits, unchanged.
