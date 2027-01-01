# Feature Specification: One Sheet per Object

**Feature**: `008-object-sheets` · **Created**: 2026-12-31 · **Status**: requested by the observer 2026-12-31, target v0.6 ·
**Constitution**: v1.2.1 · **Builds on**: 003 (slit on the image), 004 (marks), 005 (set-ups)
**Input (user)**: "separate each field of view (i.e. each target observed) with separate pdfs" / "add an rgb cutout in the inset alongside the
slit in each 1d spec figure, so folks know which object we are looking at with confidence" / "add r-z magnitudes and colors in the inset in
latex font, as well as synthetic r-z from the spectra if they can be extracted (otherwise g-r, or r-i)" / "wherever DESI spectra are
available [...] show as a subplot" / "the rgb images are all wrong" (stacks)

## Why
A 1D spectrum alone does not say which object it is. The observer also found sky images that do not show the object. Measured before
this spec: on one blue field the brightest trace was placed on an object 5 mag too faint. The true place was 14 arcsec outside the
range in which the slit was searched, and the placement still counted as secure.

## User Stories
### US1 - A wrong place on the sky is found, or not shown (P1)
1. **Given** a pointing up to 75 arcsec from the middle of the slit, **Then** the slit is still placed.
2. **Given** a spectrum with more light than the image has at its place, **Then** the page says so, and no identity is claimed.

### US2 - A PDF per target (P1)
1. **Given** a reduction, **Then** `kosmos-reduce sheets` writes one PDF per target, one page per object.
2. **Given** an object in several frames, **Then** its frames are on the same page, each with its own spectrum.
3. **Given** a placed object, **Then** the page shows an RGB cutout with the slit, the whole slit, magnitudes and colours.
4. **Given** marks of the observer, **Then** objects marked not real do not appear, and unreviewed ones say so.

### US3 - Colours from the spectrum (P2)
1. **Given** a spectrum that covers two bands, **Then** the colour from the spectrum is printed beside that of the image, with its error.

### US4 - DESI spectra (P2)
1. **Given** a public DESI spectrum of the same object, **Then** it is drawn below on the same wavelength axis, in another colour, with
   its redshift and the lines at that redshift.
2. **Given** no network or no spectrum, **Then** the sheet is made without it and says why.

## Requirements
- **FR-001** The slit is searched up to 300 columns from the middle; a place beyond 80 columns needs a correlation better by 0.08.
- **FR-002** Light check: image magnitude minus instrumental magnitude, compared with the value of the grism. More than 2 mag too
  bright for the brightest object (S/N 3 or more): the placement is refused.
- **FR-003** Only positions are sent to other servers, only if `image_source: legacy` is chosen; answers are kept on disk.
- **FR-004** Single DESI spectra are read by byte range; whole coadd files (up to 1 GB) are never downloaded.
- **FR-005** DESI wavelengths are converted from vacuum to air. DESI fluxes are not used to calibrate APO spectra.
- **FR-006** Colours from spectra use one constant per set-up and colour, measured on objects with known colours, and state its scatter.
- **FR-007** Uncertain placements are labelled on every page they affect.

## Success Criteria
- **SC-001** Placements that were right before stay within 0.5 arcsec; the known wrong one passes the light check.
- **SC-002** Colours from spectra with S/N 5 or more: within 0.15 mag (g-r, r-i) and 0.3 mag (r-z) of the image, for objects not used
  for the constant.
- **SC-003** Redshifts of DESI and of our own line identifications agree within 0.002 where both exist.
- **SC-004** No network in the test suite.

## Out of scope
Stacked 2D frames stay experimental until v1.0 (observer, 2026-12-31). Flux calibration. Redshift fits.
