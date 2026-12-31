# Tasks: 004 Flag First, Then the Observer Decides

**Input**: spec.md, plan.md, research.md, contracts/. IDs are local (cite as 004/T###). In each story the tests come first and must
fail before the code is written.

## Gates

- [x] T001 Upstream check and reference material → research.md §0, §1
- [x] T002 Constitution check → plan.md

## New nights

- [x] T003 `src/io/inventory.py`, `kosmos-reduce inventory FOLDER`: set-up per night from headers; test first, on written headers
- [x] T004 Stop with a clear message for a set-up without tested support (disperser, slit, binning); test first
- [x] T005 Commit the list of held-out nights (dates only) before any limit is changed. Needs the new data
- [x] T006 Version 0.4.0.dev0 with the first code change

## US1: the steps are clear (P1)

- [x] T007 Tests: `tests/integration/test_review_steps.py` (SC-001, SC-003), `test_truth_marks.py` (SC-002), file rules of the contract
- [x] T008 Decisions file: `same`, `same_as`, `date_obs`; old files stay valid
- [x] T009 `kosmos-reduce apply`
- [x] T010 `REVSTAT` in all products; closing summary of every run
- [x] T011 `review/index.html`; order, count and command on the frame page; option to hide flags and z for blind marking

**Checkpoint**: T007 passes, and the observer completes one real night using only what is printed (SC-003).

## US2 and US3: defects and overlap

- [x] T012 Tests: `tests/unit/test_evidence.py` (dips of known depth; pairs at 1, 1.5, 2 and 3 FWHM; nothing lost, SC-006)
- [x] T013 `src/extraction/evidence.py`; flags in table and page, with "not checked"
- [x] T014 "Same as" choice on the page

## US4: bright stars (P2)

- [x] T015 Trial of the flat-core finder on the local survey image and synthetic skies. **Stop and ask the observer if SC-004 fails**
- [x] T016 Tests: `tests/unit/test_bright_stars.py` through every image source; no further download (FR-008)
- [x] T017 `src/quality/bright_stars.py`; saturation kept by `field_image.py`; flag on the page

## Evidence

- [x] T018 `scripts/dither_check.py` (instead of `evaluate_review.py`) and the tests of T007, T012, T016: every number of the spec by command (FR-012); SC-006 to SC-008 → report.md
- [x] T019 Explain the 30 candidates with joint z ≥ 13 in crowded frames (spec, second table)
- [x] T020 Tune on the nights that are not held out, freeze the limits in one commit
- [x] T021 Held-out nights, once (SC-005) → report.md §4, §5; closes 003/T018

## Documentation

- [x] T022 Tutorial of the four steps, with screenshots that show no real target (`docs/source/tutorials/review.rst`, `scripts/practice_night.py`); configuration page
- [x] T023 CHANGELOG, KNOWN_ISSUES, README

## Observer

- [x] T024 [USER] Provide the new nights
- [x] T025 [USER] Mark frames of the held-out nights with flags and z hidden → `tests/fixtures/truth/held_out/`, report.md §5

## Order

T006 to T014 do not need the new data and can start now. T003 and T004 come before any new night is reduced, T005 before any limit is
changed, T015 before T016.
