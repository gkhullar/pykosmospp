# Research: 007 Candidates From the Image

**Order of work, for the record**: the observer asked for this feature during a review. The code (commit `c035414`) was written with a
short spec and unit tests, but **before** the upstream check, the plan and the injections on a real frame. The constitution asks for the
opposite order. The missing parts were added the same day; nothing found in them required a change of the design.

## §0 Upstream check (constitution II), read 2026-12-31

| Package | Version | How it treats objects that the search does not find |
|---|---|---|
| PypeIt | 3.0.1 | With slit masks, `SlitMaskPar.extract_missing_objs` (default False) forces "extraction of undetected objects at the location expected from the slitmask design". Detected objects are matched within `obj_toler` (1 arcsec), and `assign_obj` copies RA, Dec and name to them. `missing_objs_fwhm` defaults to the median width of the detected objects. 3.0.0 adds `force_center_obj` for echelle data |
| PypeIt, long slits | 3.0.1 | No mask design, so none of this applies; the way is a `manual` entry per object. Nothing on images or on blended pairs in the release notes |
| pyKOSMOS | 0.3.8.1 (last commit 2025-08-01) | One trace at a time, `trace` with a start position; no deblending |
| specreduce | 1.4.1 installed | No joint extraction of overlapping objects |

Sources: PypeIt [parameters](https://pypeit.readthedocs.io/en/stable/pypeit_par.html) and
[release notes](https://pypeit.readthedocs.io/en/stable/whatsnew.html).

**Taken from upstream**: positions expected from outside knowledge, matched to detections within a tolerance; forced extraction of the
rest. **Different**: the positions come from an image instead of a mask design, and the objects are listed, not extracted, until the
observer says so (004). **Extension**: joint fit of blended neighbours. Name of the setting section: `image_candidates`.

## §1 Reference material (constitution VI)

- `apo05workflow.ipynb` and `massey_astrospectra.pdf` extract one object at a time and do not treat blends.
- Horne (1986): optimal weights. The joint fit is its extension to several profiles at once (003, `src/extraction/deblend.py`).

## §2 Decisions

| # | Decision | Reason | Rejected |
|---|---|---|---|
| D1 | The image gives number and distances of objects, the spectrum gives position and light | a pair at 1 FWHM has no second peak in the spectrum | a lower threshold in the searches: does not split a blend |
| D2 | The predicted columns move together by up to 15 columns | pointing errors shift all objects equally | free shift per object: would wander to defects |
| D3 | A companion of a detected object is always listed if at least 0.25 as bright | its own expected z says little inside a blend; one exposure missed a known pair without this rule | a limit on expected z alone |
| D4 | Peaks in the glare of saturated stars are not listed | they are not objects | - |
| D5 | A click within 12 columns of a candidate means that candidate, unless the observer says it is a separate object | on a real page, a click 8 columns from a listed blend became a third object without light | 6 columns, as for matching decisions: blends shift positions by more |
| D6 | A reduction deletes older spectra of the same frame | after a second run, the folder held two versions of one object under different columns | - |

## §3 Known limits

- Two objects must be separate **peaks in the image**. At 2.7 arcsec FWHM and 3.1 arcsec distance they are not (report §2).
- The slit has to be placed. For faint fields the placement rests on the header angle and on the candidates found.
