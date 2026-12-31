# Tasks: 007 Candidates From the Image

**Input**: spec.md, plan.md, research.md. IDs are local (cite as 007/T###).

## Gates
- [x] T001 Upstream check and reference material → research.md §0, §1 (late, after the code)
- [x] T002 Constitution check → plan.md (late)

## US1, US2: list and extract
- [x] T003 `tests/unit/test_image_candidates.py`
- [x] T004 `src/extraction/image_candidates.py`, config section `image_candidates`
- [x] T005 Flags `in_image`, `blended`, `amplifier_joint`; `z_image` in the table
- [x] T006 Joint extraction of close neighbours in the pipeline; `JOINTFIT`
- [x] T007 Remove spectra of an earlier reduction of the same frame; test first

## US3: clicks
- [x] T008 Click panel; `target`, `ra`, `dec` in the decisions; `TARGET`
- [x] T009 Click near a candidate: same or separate, chosen on the page. Checked in a browser (headless Chrome), not in the suite

## Evidence and documentation
- [x] T010 `scripts/pair_recovery.py` on a real frame → report.md §2
- [x] T011 User guide, CHANGELOG, KNOWN_ISSUES
- [ ] T012 Pairs added to raw frames, with a real survey image of a blended pair
- [ ] T013 [USER] A blind check: pages of a field with a known close pair, marked without knowing which one it is
- [ ] T014 [USER] New exposures of the critical pair with the target at least 10 arcsec from the amplifier joint
