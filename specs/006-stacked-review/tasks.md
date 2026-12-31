# Tasks: 006 Stack First, Then Search and Review

**Input**: spec.md, research.md, plan.md. IDs are local (cite as 006/T###).

## Gates
- [x] T001 Upstream check, reference material → research.md
- [x] T002 Constitution check → plan.md
- [ ] T003 Tests first: `tests/unit/test_stack.py`

## US1: groups
- [ ] T004 Offsets along and across the slit from headers; strips; `groups.csv` that the observer can edit
- [ ] T005 Shifts from common traces, slit placements, header; disagreement reported

## US2: search and page
- [ ] T006 Stacks: sky, detector, positions, A−B; weights; variance
- [ ] T007 Search, flags, candidates of the single frames and their marks
- [ ] T008 Page: labelled strips, z per position, notes

## US3: spectrum
- [ ] T009 Extraction from each frame at its own column; combined spectrum

## Evidence
- [ ] T010 `scripts/stack_recovery.py` (SC-001, SC-002, SC-003)
- [ ] T011 Real groups: offset across the slit recognised (SC-004); pages for the observer
- [ ] T012 report.md, user guide, CHANGELOG, KNOWN_ISSUES
- [ ] T013 [USER] Mark one stack without help (SC-005)
