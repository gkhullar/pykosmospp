# Feature Specification: Evidence For and Against Each Candidate

**Feature**: `004-candidate-evidence` · **Created**: 2026-12-30 · **Status**: Draft, waiting for the observer's review. No code
before approval. · **Constitution**: v1.2.1 · **Builds on**: 002, 003
**Input (user)**: "spatial direction artifacts that could potentially be used 'defective columns' to weed out impure
detections/false positives" / "a bright/saturated star could be used from imaging as a possible lowering of likelihood that its a
real trace" / "looks like it is grabbing the curved trace of a different object"

## What was measured before this spec

Human truth: `tests/fixtures/truth/` (10 real, 22 not real, 1 same light, 2 unsure).

| Evidence | Real | Not real |
|---|---|---|
| z, main search | 18–92 | 5–22 |
| z, joint search | 26–120 | 1.5–13 |
| Within 8 px of a column where the flat response dips by more than 3% | 0 of 10 | 11 of 22 |
| Within about 11″ of the brightest star near the slit | 0 of 10 | 7 of 22 |
| Either of the last two | 0 of 10 | 13 of 22 |

The windows around defective columns cover about 17% of the slit, so a real source falls in one about once in six.

**CONFIRMED is unstable.** Six sources were injected in each real frame (4 frames per level, S/N_opt as in the constitution).
Counts are sources that would be CONFIRMED under each rule. "Real objects" are the five of each frame.

| Rule | Injected, S/N 60 | S/N 125 | S/N 250 | Real objects, nothing injected | Real objects, six injected | Other, nothing injected | Other, six injected |
|---|---|---|---|---|---|---|---|
| Now (002) | 0/24 | 4/24 | 22/24 | 10/10 | **26/60** | **3** | 0 |
| Now, and joint z ≥ 5 | 0/24 | 4/24 | 22/24 | 10/10 | 26/60 | 1 | 0 |
| Now, and no negative peak as strong | 0/24 | 4/24 | 19/24 | 10/10 | 26/60 | 0 | 0 |
| Joint z ≥ 13 alone | 19/24 | 24/24 | 24/24 | 10/10 | 60/60 | 0 | 30 |

- "Other" is any CONFIRMED candidate more than 12 px from an injected source or a known object. On the untouched frames all three
  were rejected by the observer.
- Main-search z of the same object falls when other sources share the slit (917 in `science.0025`: 92 → 28–40), while joint z
  hardly changes (120 → 94–106). Likely cause: `z_renormalize` divides by a scatter that contains the other sources. Not proven.
- 13 was read off the marks, so its zero on the untouched frames is not a test. The 30 others need an explanation first.
- Small numbers, two frames, one pointing. Made with a scratch script; 004 must turn it into a command (FR-012).

## Clarifications

- Q: May a flag remove a candidate? → A: **No.** Complete, not pure (003). Flags inform; a person decides.
- Q: Is 1306 in `science.0025` a separate object? → A: No, it is the light of 1293 (observer, 2026-12-30).
- Q: 1172 / 1171? → A: Unsure in both frames.

### Open, for the observer

- **Q-OPEN-1**: May the joint search confirm a source on its own? 003/FR-002 forbids it. *Recommended*: yes, if SC-003 and SC-004
  hold, because only this repairs the loss of real objects in a crowded slit. Otherwise the joint search can only veto.
- **Q-OPEN-2**: Which second night, ideally with another pointing? SC-005 cannot be met without it.
- **Q-OPEN-3**: What counts as a bright star: a magnitude limit, or saturation in the image? *Recommended*: a magnitude limit in
  the config, because custom images saturate at different levels.

## User Stories

### US1 — CONFIRMED means the same in every slit (P1)
As the reducer I want CONFIRMED, which decides what is extracted without review, to be supported by both what we know of the noise
and the source itself, not by how many other sources share the slit.

**Independent Test (constitution V)**: injection-recovery, single-frame mode, in (a) synthetic frames with a column pattern and
(b) real frames at empty positions, with 0, 2 and 6 added sources. A/B mode: the joint search does not run there, so the test is
that results are unchanged.

1. **Given** the two marked frames, **When** they are reduced without decisions, **Then** every real object is CONFIRMED and no
   candidate marked not real is.
2. **Given** the same frames with other sources injected, **When** they are searched, **Then** the real objects stay CONFIRMED.
3. **Given** a candidate that loses CONFIRMED, **Then** it is still listed, with the reason.

### US2 — Defective columns (P1)
As the reducer I want to see that a candidate sits on a detector defect.

**Independent Test**: synthetic flat with dips of known column and depth; sources injected on and off them.

1. **Given** a narrow dip in the flat response, **When** a candidate's track runs along it, **Then** the candidate carries
   `defective_column` with the column and depth.
2. **Given** a real source on a defect, **Then** it is flagged *and* listed, with the same z as without the flag.

### US3 — One object, one entry (P2)
As the reducer I want to be told when two candidates share light, and to be able to say "same as 1293".

**Independent Test**: one curved source and one close pair (separation 1, 1.5, 2 and 3 FWHM), in synthetic and real frames.

1. **Given** a track that overlaps a stronger one, **Then** it carries `shares_light` with the stronger one's column.
2. **Given** a decision `same`, **When** the frame is reduced again, **Then** only the other object is extracted, and the decision
   is in the products.
3. **Given** a real close pair, **Then** both stay listed. Nothing is merged automatically: a faint neighbour of a bright galaxy
   is a science target.

### US4 — Bright star nearby (P2)
As the reducer I want to know that scattered or halo light from a star may explain a candidate.

**Independent Test**: one synthetic sky with stars at known distances from the slit, read through each image source of 003/US3.

1. **Given** an image with WCS or a matched slit, **When** a bright star lies near a candidate's position, **Then** the candidate
   carries `bright_star` with the distance and magnitude.
2. **Given** `image_source: none`, or an ambiguous slit match, **Then** the page says "not checked", never "no bright star".

## Edge Cases

- No flat, or a flat saturated at the column: defect check "not checked".
- A real source on a defect and beside a star: two flags, still listed, never lowered in rank.
- The only sources in the slit are faint: CONFIRMED must not need a bright trace.
- A straight source (no drift) looks like a column defect. The joint search is weak there (5 of 8 listed at S/N_opt 20).
- `same` points to a candidate that is itself rejected, missing, or marked `same`: stop with a clear message.

## Requirements

- **FR-001** CONFIRMED in single-frame mode MUST use evidence that does not depend on the other sources in the slit. The rule is
  chosen in plan.md by comparing at least the four rules above against the Success Criteria.
- **FR-002** Every candidate listed before this feature MUST still be listed.
- **FR-003** Flags MUST NOT change z, status, rank or extraction.
- **FR-004** Defective columns MUST be measured from the frame's own flat, not from a stored list of columns.
- **FR-005** The defect and star checks MUST record "not checked" when their input is missing.
- **FR-006** Decisions MUST accept `same` with the other object's column. Existing decision files MUST stay valid.
- **FR-007** Overlap MUST be measured along the whole track, not only at mid-frame. (1306 is 13 px from 1293 at mid-frame, but
  closer than one FWHM over 54% of the rows.)
- **FR-008** The star check MUST use the image already chosen in `identify`, and MUST NOT cause any further download.
- **FR-009** Each flag MUST appear on the review page in plain words with its number, and in the candidate table.
- **FR-010** All limits MUST be in the config file and in the provenance file.
- **FR-011** Results MUST be deterministic.
- **FR-012** Every number in this spec MUST be reproducible by a command in the repository.

## Success Criteria

- **SC-001** Truth: all 10 real candidates CONFIRMED, none of the 22 rejected ones. `unsure` and `same` rows are not scored.
- **SC-002** Crowding: real objects CONFIRMED in ≥ 95% of the cases with six injected sources (now 26 of 60).
- **SC-003** Completeness of CONFIRMED: ≥ 90% at S/N_opt 125 on real frames (now 4 of 24), and at no level lower than now. 002's
  fast tier still passes.
- **SC-004** False CONFIRMED: ≤ 0.1 per frame on synthetic frames with a column pattern and nothing injected (as 002/SC-004), and
  every one on real frames with injections explained in the report.
- **SC-005** Held-out frames: SC-001 repeated on a night not used to set any limit, marked by the observer *before* they see
  flags or z. Until then the feature is labelled "tuned on one pointing".
- **SC-006** No loss: 100% of injected sources listed before are still listed, including those on defects and beside stars.
- **SC-007** Flags on real sources: share of injected sources carrying `defective_column` reported (expected about 17%). No pass
  level is set.
- **SC-008** Added run time ≤ 10 s per frame.

## Gates before the plan (constitution)

- [ ] Observer approves this spec and answers Q-OPEN-1 to 3
- [ ] Upstream check: how PypeIt and pyKOSMOS treat bad columns, bright-star masks and close pairs → research.md §0
- [ ] Reference notebooks and `resources/` consulted
- [ ] A test for each Success Criterion written and failing before the code (003 did this the wrong way round)

## Out of scope

Deciding real or not real automatically; correcting the flat at defects (003/T020); sky-line residuals (003/T019); coadding frames
to settle 1172; A/B mode; line-only candidates.
