# Feature Specification: Joint Faint-Source Search and Human Review

**Feature**: `003-joint-detection-review` · **Created**: 2026-12-30 · **Status**: Implemented, see tasks.md · **Constitution**: v1.2.1
**Input (user)**: "complete but not pure set of detections. the viewer and reducer should have the opportunity to visually
inspect the slit detection and then observe which is real or not" / "decals download capacity vs their own frames ... or any
other custom frames they want to direct towards in a directory" / "page with examples/tests ... specific improvements over pykosmos"

## Clarifications (2026-12-30)

- Q: Complete or pure? → A: **Complete.** Faint candidates are listed with what is known against them; a person decides.
- Q: Does the new search replace 002? → A: No. It runs beside it. Nothing 002 finds may be lost (FR-002).
- Q: Where is the image source set? → A: In the config file (`identify`), with command-line overrides.
- Q: Default image source? → A: `none`. Downloading sends the target position to another server, so the user must ask for it.

## User Stories

### US1 — Find fainter traces (P1)
As an observer of faint galaxies I want sources hidden by the detector's column structure to be listed.

**Independent Test (constitution V)**: injection-recovery in (a) synthetic frames with a column pattern and (b) both real
frames at empty positions, single-frame mode, S/N_opt 15–60, shapes and spectra not equal to the search templates. A/B mode is
not covered: the difference removes the pattern, and 002 is used unchanged.

1. **Given** a frame with column structure, **When** a source drifting like the brightest trace is present at S/N_opt 30,
   **Then** it is listed.
2. **Given** the same frame, **When** nothing is injected, **Then** every listed peak carries the number of equally strong
   *negative* peaks, which cannot be real.

### US2 — Decide which are real (P1)
As the reducer I want to see each candidate on the 2D frame and on the sky, mark it real or not real, and have the pipeline obey.
Implements 002/US5 as a static page plus a decisions file.

**Independent Test**: on a synthetic night, mark a sub-threshold candidate real and a confirmed one not real, reduce again, and
check that the first is extracted, the second is not, and both decisions are in the products.

### US3 — Use any image (P2)
As an observer I want to match the slit to a Legacy Surveys download, to one of my frames, or to a directory of frames.

**Independent Test**: one synthetic sky rendered as (i) north-up cube, (ii) rotated and rescaled frame with WCS, (iii) directory
of single-band frames, (iv) frame without WCS gives the same slit position angle, up to the unknown rotation in (iv).

### US4 — Show what is better than pyKOSMOS (P2)
A documentation page where every claim comes from a script that can be rerun, including where pyKOSMOS does as well.

## Requirements

- **FR-001** The joint search MUST treat the column pattern as correlated noise estimated from the frame, and MUST search curves
  `x(y) = x0 + a C(y) + b u²`, where C is the brightest direct trace, or a straight drift if there is none.
- **FR-002** The candidate list MUST be the union of the 002 list and the joint list. Joint-only candidates MUST NOT be CONFIRMED.
- **FR-003** Each candidate MUST record both significances, the number of negative peaks at least as strong, and flags.
- **FR-004** Without a decision, the extracted set MUST be the same as before this feature.
- **FR-005** Decisions MUST live in a plain CSV that survives re-reduction, and MUST be written to the product headers.
- **FR-006** The review page MUST be one self-contained static file (no web framework, no network access).
- **FR-007** `identify.image_source` MUST accept `none`, `legacy`, `file`, `directory`. No position may be sent unless `legacy` is chosen.
- **FR-008** An image without WCS MUST be usable for matching, and MUST NOT yield sky coordinates.
- **FR-009** A failed image step MUST NOT stop the reduction.
- **FR-010** Results MUST be deterministic.

## Success Criteria (S/N_opt, curved sources, single exposure)

- **SC-001** Real frames: listed ≥ 90% at S/N_opt 30 and ≥ 60% at 20.
- **SC-002** No loss: every injected source listed by 002 is still listed.
- **SC-003** Synthetic frames with a column pattern: ≥ 90% at S/N_opt 30 (fast tier).
- **SC-004** Negative peaks at z > 5 on real frames: reported per frame. No pass level is set, because purity is left to review.
- **SC-005** Added run time ≤ 30 s per frame.

## Out of scope
Fitting sky, pattern and sources in one likelihood; A/B mode; automatic real/not-real classification; plate-solving images.
