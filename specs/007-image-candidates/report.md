# Report: 007 Candidates From the Image

Dates are UT, 2026-12-31. No target names; the fields are private.

## 1. Real frames (SC-002)

- Pair 15 columns (3.9 arcsec) apart, four exposures: the faint neighbour is listed in all four, within 2 columns of the same place.
- Another field, three frames: the neighbour is predicted within 1 column of the observer's blind mark.
- Two frames without missing neighbours: all spectra are identical with and without the feature.
- One slip: the observer clicked 8 columns from the listed neighbour. It was taken as a third object and extracted, median S/N per pixel
  -0.07, so no light. The page now asks (T009).

## 2. Pairs added to a real frame (SC-001, SC-003, SC-004)

    python scripts/pair_recovery.py REDUCED/reduced_2d/science.0025_skysub.fits --fwhm 2.0

Four places without candidates, companion 0.4 times as bright, placement wrong by up to 5 columns. Seed fixed. S/N_opt is that of the
companion alone over the whole frame. Fluxes are recovered / added, median and half range of the four places.

| Distance (columns) | S/N_opt | Listed, FWHM 1.5″ | Listed, 2.0″ | Listed, 2.7″ | Companion flux, 2.0″ | Bright object, 2.0″ |
|---|---|---|---|---|---|---|
| 12 | 10 | 4/4 | 4/4 | **0/4** | 0.84 ± 0.45 | 1.09 ± 0.17 |
| 12 | 15 | 4/4 | 4/4 | **0/4** | 0.81 ± 0.33 | 1.05 ± 0.13 |
| 12 | 20 | 4/4 | 4/4 | **0/4** | 0.84 ± 0.30 | 1.04 ± 0.09 |
| 12 | 30 | 4/4 | 4/4 | **0/4** | 0.95 ± 0.19 | 1.00 ± 0.07 |
| 12 | 60 | 4/4 | 4/4 | **0/4** | 0.94 ± 0.12 | 1.01 ± 0.03 |
| 16 | 10 | 4/4 | 4/4 | 3/4 | 0.69 ± 0.54 | 0.99 ± 0.10 |
| 16 | 15 | 4/4 | 4/4 | 4/4 | 0.85 ± 0.46 | 1.00 ± 0.07 |
| 16 | 20 | 4/4 | 4/4 | 4/4 | 0.76 ± 0.38 | 0.97 ± 0.06 |
| 16 | 30 | 4/4 | 4/4 | 4/4 | 0.90 ± 0.24 | 0.99 ± 0.05 |
| 16 | 60 | 4/4 | 4/4 | 4/4 | 0.96 ± 0.11 | 1.00 ± 0.02 |
| 20 | 10 | 3/4 | 3/4 | 2/4 | 1.01 ± 0.27 | 0.94 ± 0.08 |
| 20 | 15 | 3/4 | 3/4 | 4/4 | 0.84 ± 0.08 | 0.93 ± 0.10 |
| 20 | 20 | 4/4 | 4/4 | 4/4 | 0.79 ± 0.17 | 0.99 ± 0.09 |
| 20 | 30 | 4/4 | 4/4 | 4/4 | 0.95 ± 0.14 | 0.99 ± 0.02 |
| 20 | 60 | 4/4 | 4/4 | 4/4 | 0.89 ± 0.06 | 0.98 ± 0.04 |

**What holds**: if the image separates the two, the companion is listed in 58 of 60 cases (FWHM 2.0″), 1 column or less from its place
in the median except at S/N_opt 10 (up to 1.7). The bright object is right within 10%.

**What does not hold**

- At 2.7″ FWHM and 12 columns the image has one peak, and the companion is never listed. It has to be clicked.
- SC-001 (flux within 10%) is met on synthetic frames. On the real frame the companion comes out 4-11% too low at S/N_opt 60, and
  mostly 15-30% too low at 10-20, where single cases scatter by up to 50%. **Do not use fluxes of faint companions without this correction in mind.**
- An object that the image shows but that sends no light is listed in 8 of 12 cases, median z -3.1 to -1.2. This is intended (US1.3):
  the low z says so, and nothing is extracted unasked. If the observer marks it real, the spectrum contains no signal.
