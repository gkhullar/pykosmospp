# Plan: 004 Flag First, Then the Observer Decides

**Spec**: spec.md, approved 2026-12-31 · **Target**: v0.4 · No code written yet.

## Constitution Check (v1.2.1)

| Gate | Status |
|---|---|
| I. Approved packages only | numpy, scipy, astropy, matplotlib; photutils if the star finder needs it (allowed). No new dependency |
| II. Upstream check | research.md §0, 2026-12-31 |
| II. Parameter names | no PypeIt equivalent found for the flags; listed as extensions in contracts/config.yaml |
| III. Provenance | review state, `same` target, flags and limits in headers, candidate table and provenance file |
| IV. Detector conventions | rows spectral, columns spatial (`data[row, col]`), wavelength decreases with row (red disperser); slit measured from the flat |
| IV. Modules | new `extraction/evidence.py`, `quality/bright_stars.py`, `io/inventory.py`; changes in `extraction/review.py`, `quality/review_page.py`, `quality/field_image.py`, `pipeline.py`, `cli.py` |
| V. Injection-recovery | US1 to US3: synthetic and real frames, S/N_opt. US4 uses synthetic skies, because it detects no spectra |
| V. Human-marked truth | `tests/fixtures/truth/`; held-out nights marked by the observer (T025) |
| VI. References consulted | research.md §1 |
| Web frameworks forbidden | static files, no server |
| VII. No skipped tests | tests are written first and must fail; they are committed together with the code that makes them pass, so `main` gains no failures |

**Deviation**: the constitution asks for injection in single-frame and A/B mode. The pipeline reduces single frames only, so A/B is not
covered, as in 003.

## Data flow

    reduce NIGHT -> calibrate -> search (002 + 003) -> flags -> extract CONFIRMED -> frame pages, review/index.html
                                                                                              |
                                                                       the observer marks and saves
                                                                                              |
    apply OUT -> check each file against its frame -> store marks -> reduce the marked frames again

## What the reducer sees

At the end of a run:

    2 frames reduced, 2 need your review:
      science.0025   18 candidates, 18 undecided, 5 extracted (not reviewed)
      science.0028   17 candidates, 17 undecided, 5 extracted (not reviewed)
    1. Open     OUT/review/index.html
    2. Mark every candidate, then press "Save decisions" on each page
    3. Run      kosmos-reduce apply OUT --decisions ~/Downloads

The page shows the same command with a copy button. `apply` ends with the same table, now "reviewed" or "partly reviewed, N left".

## Design

**US1, steps.** `REVSTAT` is `none`, `partial` or `complete` per frame, in every product. `unsure` counts as decided. Candidates that
are undecided and not extracted come first on the page, by joint z, each saying "not extracted, please check". `apply` accepts files
or a folder. It uses only files that match a frame of this output folder (name and `DATE-OBS`), takes the newest of several copies,
and says which files it ignored and why. File format: contracts/review-files.md.

**US2, defects.** For each block of 512 rows: median flat response per column, divided by its running median over 31 columns. A dip
deeper than `defect_depth` in at least half of the blocks is a defect. Saturated flat rows are left out. If fewer than two blocks are
left, the result is "not checked".

**US3, overlap.** Tracks are compared row by row. The weaker one gets the flag (by joint z where both have it). The page then offers
"same as" with the stronger one selected first. In extraction `same` acts like `not_real`. The target must exist and be neither
`not_real` nor `same`. If the target is not extracted, a warning says so.

**US4, bright stars.** Saturation is read on the image's own pixels (header `SATURATE`, or a non-finite core). Where that is lost, as
in survey coadds, a flat core with sharp edges and the shape of the PSF around it is required. The result is a position and a number
of saturated pixels. A candidate within `star_radius` gets the flag. T015 decides whether this is good enough to go on.

## Tests per criterion

| Criterion | Test | Where |
|---|---|---|
| SC-001 | six sources injected, perfect marks, all extracted | `tests/integration/test_review_steps.py`; full grid by command |
| SC-002 | marks from `tests/fixtures/truth/` applied | `tests/integration/test_truth_marks.py` |
| SC-003 | commands taken from the printed text and run as printed | `tests/integration/test_review_steps.py`; one real night by the observer |
| SC-004 | stars, saturated stars and galaxies in every image source | `tests/unit/test_bright_stars.py` |
| SC-005 | held-out nights | `scripts/evaluate_review.py`, report.md |
| SC-006 | list before and after, sources on defects and beside stars | `tests/unit/test_evidence.py`; full grid by command |
| SC-007 | share of injected sources flagged | `scripts/evaluate_review.py`, report.md |
| SC-008 | time added per frame | `scripts/evaluate_review.py`, report.md |

**Change from the spec**: the US1 test uses the real calibration frames, with sources added to a raw science frame, instead of a fully
synthetic night. No generator for complete raw nights exists, and real frames are the harder case.

## New nights

1. **Inventory first** (T003): date, disperser, slit, binning, lamps and exposure times, from headers only. No reduction.
2. **Split before looking** (T005): whole nights are set aside as held-out. The list is committed (dates only, no target names)
   before any limit is changed.
3. **Tune** on the other nights, then freeze the limits in one commit.
4. **Test once** on the held-out nights. If a limit is changed afterwards, they no longer count as held-out.
5. Set-ups the pipeline does not know (blue disperser, other slits, binning) stop with a clear message (T004). Supporting them needs
   its own spec, 005.

## Complexity Tracking

| Choice | Why needed | Simpler option rejected |
|---|---|---|
| Own finder for flat cores | the survey cutouts carry no saturation mask | brightest pixel: misses the star at 745. Magnitude limit: not what the observer asked for |
| Index page as well as frame pages | many nights with many frames | frame pages only: nobody sees what is left |
