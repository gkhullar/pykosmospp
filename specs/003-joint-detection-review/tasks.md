# Tasks: 003 Joint Search and Review

**Input**: spec.md, plan.md, research.md, contracts/. **Constitution**: v1.2.1. IDs are local (cite as 003/T###).

*Deviation*: the search was prototyped on real frames before the spec, because the user asked to test the idea first. The tests in
T006, T010 and T013 were written after the code, not before.

## Gates
- [x] T001 Upstream check → research.md §0; learning-resources-catalog.md updated
- [x] T002 Constitution check → plan.md; Complexity Tracking

## US1 — Joint search
- [x] T003 `src/extraction/joint_search.py`
- [x] T004 Config section `joint`
- [x] T005 Candidate union, never CONFIRMED (`review.build_candidates`)
- [x] T006 Fast injection tier with a column pattern: `tests/unit/test_joint_search.py` (SC-003, FR-010)
- [x] T007 Real-frame injections: `scripts/compare_pykosmos.py run … --only detection` → report.md (SC-001, SC-002, SC-004)

## US2 — Review (implements 002/T043–T046)
- [x] T008 `src/extraction/review.py`, `src/quality/review_page.py`, `kosmos-reduce review`
- [x] T009 Pipeline wiring; `REVIEW` header keyword; rejected spectra removed
- [x] T010 `tests/unit/test_review.py`; end to end on a real frame: `tests/integration/test_review_pipeline.py`

## US3 — Image sources
- [x] T011 `src/quality/field_image.py`, config section `identify`, CLI options
- [x] T012 `identify_frame` accepts any `FieldImage`
- [x] T013 `tests/unit/test_field_image.py` (same placement from every source; no network unless `legacy`)

## US4 — Comparison
- [x] T014 `scripts/compare_pykosmos.py`, `scripts/compare_pykosmos_plots.py`
- [x] T015 `docs/source/comparison.rst`

## Cross-cutting
- [x] T016 Provenance: `provenance_<time>.yaml`, `PIPEVER` (constitution III)
- [x] T017 [USER] Mark every candidate of `science.0025` and `science.0028` on the review page → `tests/fixtures/truth/`, report.md §6. 002/T012 stays open for columns at rows 500 and 3500, FWHM and an A/B dataset
- [x] T018 Repeat T007 on a frame from another night → 004 report.md §4
- [ ] T019 Sky-line residuals: compare the global sky model with local windows (research F3)
- [ ] T020 Check the flat-field correction at the defective columns (research §1)
