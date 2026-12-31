# Feature Specification: Stack First, Then Search and Review

**Feature**: `006-stacked-review` · **Created**: 2026-12-31 · **Status**: Implemented 2026-12-31 (report.md); SC-005 waits for the observer · **Target**: v0.6 ·
**Constitution**: v1.2.1 · **Builds on**: 003, 004
**Input (user)**: "each individual frame is too faint, therefore we need to stack. if dithering is happening, then the stacking has to
be ABBA pattern, etc. how do we run this detection algorithm/manual real/unreal check AFTER stacking as well?" / "some white
(underdensities) are right next to overdensities ... because of localized background subtraction from the previous frame"

## What was measured before this spec

Four real 1800 s frames of one target: two at A, two at B, 44 columns (11.4″) apart along the slit. Eight sources per trial, six
trials, added after sky subtraction, so losses in the sky fit are not included. Scratch script; FR-011 turns it into a command.
Entries: sources listed of sources added. S/N_opt is per single frame.

| Search on | S/N 10 | S/N 15 | S/N 20 | S/N 30 | Negative peaks per search |
|---|---|---|---|---|---|
| one frame (A or B) | 1/24 | 4/24 | 11/24 | 24/24 | 9–19 |
| two frames, one position (A+A or B+B) | 1/24 | 5/24 | 15/24 | 24/24 | 8–17 |
| two frames, two positions (A+B, aligned on the sky) | 2/24 | 8/24 | 16/24 | 24/24 | 12–15 |
| four frames, two positions (aligned on the sky) | 0/12 | 6/12 | 12/12 | 12/12 | 14–17 |
| the same with A−B subtraction (ABBA) | 1/12 | 8/12 | 10/12 | 12/12 | **5–8** |

- **ABBA is not required.** Aligning on the sky finds about as much. Any known offsets along the slit work, in any order.
- **ABBA gives a cleaner list**: about half of the false negative peaks. It costs photon noise and puts a negative copy of every
  source at ± the offset. The two are complementary.
- **More frames help most.** At equal exposure a second position finds only slightly more (26 of 72 against 21 of 72 for S/N 10–20, not
  significant). Its main use is to tell sources from defects, which move differently (004, dither test).
- S/N 10 per frame stays out of reach with four frames. Small numbers, one target.

**White beside black.** No frame is subtracted from another in a normal run. Around added sources of S/N 15–20 the sky fit leaves a dark
band of about 6% of the peak (median of 32). Strong dark bands therefore come from detector columns, slit edges, sky-line residuals, or
the page, which subtracts the median of each strip. With ABBA they are expected: −50% on each side, at exactly the offset.

**Not every offset is along the slit.** The slit lies at header `OBJANGLE` + 90° (checked on three targets). In one data set the offset
of 12″ was across the slit: images through the slit match a strip of the field 45–48 px away, 46 predicted. Such frames show another
part of the sky and must not be stacked with the others. The same images show a drift of up to 45 columns along the slit.

## User Stories

### US1 — Which frames belong together (P1)
As the observer I want the pipeline to say which exposures show the same strip of sky, and how far they are shifted.

**Independent Test**: synthetic nights with offsets along, across and both, and a drift that the headers do not show.

1. **Given** frames of one target, **Then** they are grouped by strip: same position across the slit within half a slit width.
2. **Given** an offset across the slit, **Then** the page says so in plain words, with the distance.
3. **Given** a bright trace in common, **Then** the shift is measured from it and compared with the headers. **Given** none, **Then** slit
   images, then headers are used, and the source of the shift is stated.
4. **Given** measured and header shifts that disagree by more than 1″, **Then** the observer decides.

### US2 — Search and review the stack (P1)
As the observer I want one page per stack, marked exactly like the page of a frame.

**Independent Test**: sources too faint for one frame (S/N_opt 15–20) added to every raw frame at their shifted columns.

1. **Given** a group, **Then** each frame is reduced on its own first; sky-subtracted frames are aligned and averaged with weights.
2. **Given** a stack, **Then** the joint search and the flags of 004 run on it, and its page opens like any other.
3. **Given** a candidate on the stack, **Then** the card shows the strips of the sky stack, of each position, and of the detector stack
   (nothing shifted), side by side: a source is in every position, a defect only in the detector stack.
4. **Given** two or more positions, **Then** the card also gives the z of each position and of the A−B stack.
5. **Given** ABBA images, **Then** the expected negative copies are drawn, so that they are not taken for defects.

### US3 — From the marks to one spectrum (P1)
1. **Given** a candidate marked real on the stack, **When** `apply` runs, **Then** it is extracted from each frame at its own column, with
   that frame's wavelengths, and the spectra are combined with weights.
2. **Given** the combined spectrum, **Then** the header lists frames, shifts, weights and the review state.
3. **Given** marks on single frames, **Then** they are shown on the stack page. The mark on the stack wins, and any conflict is listed.

## Requirements

- **FR-001** Stacking MUST be a separate command after the frames are reduced. The products of single frames MUST NOT change.
- **FR-002** Frames of different strips MUST NOT be stacked. The observer can regroup frames in a small file.
- **FR-003** Variances MUST be propagated, and weights MUST NOT depend on a pixel's own noise.
- **FR-004** Cosmic rays and bad pixels MUST be left out before averaging.
- **FR-005** A stack at one position MUST carry "one position: defects are not separated".
- **FR-006** Shifts along the slit MUST include the change of trace shape with column, or its size MUST be reported.
- **FR-007** Frames that make the stack worse (short, clouds, drift during the exposure) MUST be named. The observer can leave them out.
- **FR-008** The stack MUST NOT remove or confirm a candidate on its own.
- **FR-009** The blind mode of 004 MUST work for stacks.
- **FR-010** Limits in the config file, results deterministic.
- **FR-011** Every number in this spec MUST be reproducible by a command in the repository.

## Success Criteria

- **SC-001** Sources of S/N_opt 20 per frame, four frames at two positions: at least 85% listed, sky subtraction included.
- **SC-002** Fewer candidates that only come from detector columns than in the single frames.
- **SC-003** The combined spectrum of an added source has the added flux within 5%, and at least 85% of the ideal S/N.
- **SC-004** Offsets across the slit are recognised in all synthetic cases, and in the real data set described above.
- **SC-005** The observer marks one real stack without help.

## Open questions for the observer

1. For the target with the offset across the slit: are both strips wanted, and was the slit meant to lie at `OBJANGLE` + 90°?
   Unknown to the observer for now (2026-12-31). Not blocking: strips are stacked separately (FR-002) from the header positions.
2. Is one page per strip acceptable, instead of one page per target?

## Gates before the plan (constitution)

- [x] Observer approves this spec (2026-12-31)
- [x] Upstream check: PypeIt 2D coaddition (`pypeit_coadd_2dspec`) and `pypeit_coadd_1dspec`; pyKOSMOS
- [x] Reference notebooks and `resources/` consulted
- [x] A failing test for each Success Criterion before the code
- [x] 004/T025 finished (2026-12-31), because the target that needs stacking belongs to a held-out night

## Out of scope

Stacking different nights or set-ups; flux calibration.
