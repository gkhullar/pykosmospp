# Research: 004 Flag First, Then the Observer Decides

## §0 Upstream check (constitution II)

Read 2026-12-31, before the plan. Nothing found that changes the design.

| Package | Version | How it treats the topics of this feature |
|---|---|---|
| PypeIt | 3.0.1 | **User choices**: the `manual` entry (`det:spat:spec:FWHM`) is edited in the PypeIt file and `run_pypeit` is run again. **Bad columns**: masks per instrument (3.0.0 adds one for LDSS3 measured from bias frames). **Crowded slits**: the documentation warns that `maxnumber_sci` below the number of detectable objects harms the sky model. **Close pairs, bright stars**: nothing in the release notes or in `FindObjPar` |
| pyKOSMOS | 0.3.8.1 (last commit 2025-08-01) | A search of the package found no bad-pixel mask, saturation check or deblending |
| specreduce | 1.9.0; 1.4.1 installed | No new release since the check for 003 |
| photutils | 2.0.2 installed | Source segmentation and deblending for images |

Sources: PypeIt [release notes](https://pypeit.readthedocs.io/en/stable/whatsnew.html),
[manual extraction](https://pypeit.readthedocs.io/en/stable/manual.html),
[parameters](https://pypeit.readthedocs.io/en/stable/pypeit_par.html);
Legacy Surveys [bitmasks](https://www.legacysurvey.org/dr10/bitmasks/).

**Taken from upstream**: "edit, then run again", as in PypeIt. **Extension**: the evidence flags, and one command for the second step.

Legacy Surveys publishes `SATUR_G/R/I/Z` and `BRIGHT` bits, but the cutout file used here does not contain them.

## §1 Reference material (constitution VI)

- `massey_astrospectra.pdf`: bad columns belong in a bad-pixel mask and may be interpolated over. Not done here: interpolation could
  hide a real source. The correction itself is 003/T020.
- `apo05workflow.ipynb`: a pyKOSMOS reduction of one target. No step for defects, saturation or several objects was found.

## §2 Decisions

| # | Decision | Reason | Rejected |
|---|---|---|---|
| D1 | `apply` saves the marks and reduces the marked frames again | reuses the tested path; results are deterministic; same idea as PypeIt | storing the calibrated frame for extraction alone: faster, but a second path to keep correct |
| D2 | `apply` takes input folder and settings from the provenance file of the last run | the user types only the output folder, and settings cannot differ by accident | asking for all options again |
| D3 | One page per frame plus one index page per night | a page holds about 17 candidates with images; a whole night in one file would be too large | a single page; a local server (web frameworks are forbidden) |
| D4 | The saved file is named by frame **and** observing time, and the time is checked against the frame | the same frame number can occur on several nights | frame name only |
| D5 | Defects: narrow dips of the flat response, measured in blocks of rows; a candidate is flagged by the share of its track near a dip | sources drift, defects do not | distance at mid-frame |
| D6 | Overlap: share of rows where two tracks are closer than their mean FWHM | 1306 is 13 px from 1293 at mid-frame but overlaps it over 54% of the rows | distance at mid-frame |
| D7 | Saturation: header level or non-finite core on the image's **own** pixels, before regridding; otherwise the flat core | regridding interpolates and hides saturation | the maximum of the image |

## §3 Known before the start

- Overlaps on the marked frames: 1306/1293 0.54, 989/985 1.00, 748/734 0.24, 488/507 0.11. All other pairs are below 0.05.
- The limits in contracts/config.yaml come from these two frames. They are starting values, to be tested on held-out nights.
- **Risk R1**: a flat core in a survey coadd has been seen for one star, by eye. T015 tests it first. If it fails SC-004, the
  option left is the survey's own mask, which needs a further download, and FR-008 forbids that. Then ask the observer.
- **Risk R2**: the pipeline has only been run with `DISPERSR = red`, `SLIT = 2.0-low` and 1×1 binning, and does not check the
  header. Another set-up could give wrong wavelengths without an error. T003 and T004 come before any new night is reduced.
