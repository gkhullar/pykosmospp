# Feature Specification: Candidates From the Image

**Feature**: `007-image-candidates` · **Created**: 2026-12-31 · **Status**: requested by the observer
and implemented 2026-12-31; report.md ·
**Constitution**: v1.2.1 · **Builds on**: 003, 004
**Input (user)**: "make sure [it] is the central red galaxy, and the arc next to it is extracted as well! that is critical - and has to be
automatically detected at least as a candidate" / "you can ask the viewer to rgb image click on those candidates and see if you can match
ra dec on the slit"

## Why
Both searches look for separate peaks. A faint object 3-5 arcsec from a brighter one is merged with it and never listed. The image shows
that there are two objects and how far apart they are.

Measured before this spec: in four separate exposures a fit with two objects, started from the image, puts the second one within 2.3
columns of the same place. In three frames of another field the image predicts the known faint neighbour within 1 column of the mark.

## User Stories
### US1 - Objects the image shows on the slit are candidates (P1)
1. **Given** a placed slit, **Then** every object in the image that should be visible is in the list, blended or not.
2. **Given** an object already found by a search, **Then** no second entry appears; the entry says that the image shows it too.
3. **Given** an image object without light in the spectrum, **Then** it is listed with its low measured z. It is never extracted unasked.
4. **Given** no image or no placement of the slit, **Then** nothing changes.

### US2 - Close neighbours are extracted together (P1)
1. **Given** two objects closer than the aperture, one of them from the image, **Then** both are fitted at every row, so neither spectrum
   contains the other's light.

### US3 - Click objects on the image (P2)
1. **Given** a click, **Then** the page shows sky position, detector column and distance from the slit centre.
2. **Given** a click on a listed candidate, **Then** that candidate is marked. **Given** a new place on the slit, **Then** it is extracted there
   after `kosmos-reduce apply`. **Given** a place off the slit, **Then** the page says so and nothing is saved.
3. Each click is labelled primary or secondary; the label is kept in the decisions, the table and the spectrum.

## Requirements
- **FR-001** Predicted columns are shifted by the offset between image objects and found candidates; candidates on defects do not count.
- **FR-002** Listed if the expected z is at least `min_expected_z`; the scale comes from objects seen in both image and spectrum.
  A companion within 40 px of a detected object, at least `companion_share` as bright in the image, is always listed.
- **FR-003** Entries beside the joint of the two amplifiers carry a flag: bumps occur there without sky light.
- **FR-004** The slit placement used is stored with the candidates, and the page draws exactly that one.
- **FR-005** Without an image, spectra and the list of candidates are unchanged.
- **FR-006** A click 6 to 12 columns from a candidate means that candidate, unless the observer chooses "separate object" on the page.
- **FR-007** After a reduction, the folder holds only the spectra of that reduction for the frame.

## Success Criteria
- **SC-001** Synthetic pair, 16 columns apart, faint one 0.4 of the bright one: listed; each flux within 10% (mean of the frame).
- **SC-002** The known neighbours in three real frames and the pair in four others are listed.
- **SC-003** Pairs in a real frame that the image separates, S/N_opt 15 or more: at least 90% listed. (Added with the test, 2026-12-31.)
- **SC-004** An image object without light is never extracted unasked.
