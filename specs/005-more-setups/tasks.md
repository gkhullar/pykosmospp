# Tasks: 005 Blue Grism, Centre Slit and 2×2 Binning

**Input**: spec.md, research.md, plan.md. IDs are local (cite as 005/T###).

## Gates
- [x] T001 Upstream check, reference material → research.md §0, §1
- [x] T002 Constitution check → plan.md
- [x] T003 Tests first: `tests/unit/test_setups.py`

## Set-ups and nights (US1, US4)
- [ ] T004 One name per slit position; supported list; template per set-up
- [ ] T005 Arc sets from single-lamp frames; `sort_night` links them
- [ ] T006 Target from the position; long frames called flat are science

## Wavelengths (US1, US3)
- [ ] T007 Added lines; match per lamp; binned template; refusal of a wrong template
- [ ] T008 Constant or no sky correction; `WAVEREF`
- [ ] T009 Warning for light of the second order

## 2×2 (US2)
- [ ] T010 Gain, read noise, saturation by photon transfer: `scripts/photon_transfer.py`
- [ ] T011 Lengths: geometry, tilt, searches, evidence, extraction
- [ ] T012 Lengths: slit match, image candidates, review page, dither check, pipeline tolerances

## Evidence
- [ ] T013 `scripts/arc_check.py`: left-out error at 5 places (SC-001)
- [ ] T014 Added sources on 2026-01-20 and red centre (SC-003)
- [ ] T015 Red low unchanged (SC-005)
- [ ] T016 Held-out 2026-01-18, once (SC-006)
- [ ] T017 All 20 frames reduced, with pages (SC-002, SC-004)
- [ ] T018 report.md, user guide, CHANGELOG, KNOWN_ISSUES
- [ ] T019 [USER] Mark the pages of the new nights
