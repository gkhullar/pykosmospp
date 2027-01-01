# Tasks: 006 Stack First, Then Search and Review

**Input**: spec.md, research.md, plan.md. IDs are local (cite as 006/T###).

## Gates
- [x] T001 Upstream check, reference material → research.md
- [x] T002 Constitution check → plan.md
- [x] T003 Tests first: `tests/unit/test_stack.py`

## US1: groups
- [x] T004 Offsets along and across the slit from headers; strips; `groups.csv` that the observer can edit
- [x] T005 Shifts from common traces, slit placements, header; disagreement reported

## US2: search and page
- [x] T006 Stacks: sky, detector, positions, A−B; weights; variance
- [x] T007 Search, flags, candidates of the single frames and their marks
- [x] T008 Page: labelled strips, z per position, notes

## US3: spectrum
- [x] T009 Extraction from each frame at its own column; combined spectrum

## Evidence
- [x] T010 `scripts/stack_recovery.py` (SC-001, SC-002, SC-003)
- [x] T011 Real groups: offset across the slit recognised (SC-004); pages for the observer
- [x] T012 report.md, user guide, CHANGELOG, KNOWN_ISSUES
- [ ] T013 [USER] Mark one stack without help (SC-005). **Looked at 2026-12-31, not accepted**: wrong sky images, no detections, tracks make no sense. Moved to v1.0
- [ ] T016 v1.0: redo the real stacks after the placement fix (008/T004); compare each with its single frames; find why the tracks fail
- [ ] T014 Added sources on a held-out group and on a blue group
- [ ] T015 Errors of faint spectra: add the scatter along the columns that is measured beside the object (report §2)
