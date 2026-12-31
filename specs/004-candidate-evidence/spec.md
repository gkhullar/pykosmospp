# Feature Specification: Flag First, Then the Observer Decides

**Feature**: `004-candidate-evidence` · **Created**: 2026-12-30 · **Status**: Approved by the observer
2026-12-31. No code yet, see plan.md. · **Target**: v0.4 · **Constitution**: v1.2.1 · **Builds on**: 002, 003
**Input (user)**: "spatial direction artifacts that could potentially be used 'defective columns' to weed out impure
detections/false positives" / "a bright/saturated star could be used from imaging as a possible lowering of likelihood that its a
real trace" / "looks like it is grabbing the curved trace of a different object" / "in case of crowded slits,
just ask the user ... with an interactive viewer" / "no need to automatically extract every real thing, just flagging candidates first is a huge bonus. but the process and steps need to be clear to the user" /
"anything that looks like a PSF, and has multiple saturated pixels is a bright star"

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
- **The list is not affected**: in the same trials all 72 injected sources and all 60 real objects were listed, with 13–17 other
  candidates per frame (12.5 with nothing injected). So asking the observer loses nothing that these trials contain.
- 13 was read off the marks, so its zero on the untouched frames is not a test. The 30 others need an explanation first.
- Small numbers, two frames, one pointing. Made with a scratch script; 004 must turn it into a command (FR-012).

## Clarifications

- Q: May a flag remove a candidate? → A: **No.** Complete, not pure (003). Flags inform; a person decides.
- Q: Is 1306 in `science.0025` a separate object? → A: No, it is the light of 1293 (observer, 2026-12-30).
- Q: 1172 / 1171? → A: Unsure in both frames.
- Q: What to do in a crowded slit? → A: **Ask the observer** on the review page. CONFIRMED is not redefined, and the joint search
  still does not confirm a source on its own (003/FR-002 stands).
- Q: Must every real source be extracted automatically? → A: No. List and flag first; extract what the observer marks.
- Q: What is a bright star? → A: Anything shaped like the PSF with several saturated pixels, judged in the image. No magnitude limit.
- Q: Which other nights? → A: The observer provides data from many nights. Work from here on is v0.4.

### Decided here, accepted by the observer 2026-12-31

- The pipeline asks for review in **every** frame with undecided candidates. It does not try to detect "crowded", because such a
  test could itself fail.
- Before review, CONFIRMED objects are still extracted, as now, but labelled "not reviewed".

## User Stories

### US1 — The steps are clear (P1)
As a reducer new to the pipeline I want to know what to do next at every point, without reading the documentation.

| Step | The reducer | The pipeline |
|---|---|---|
| 1. Reduce | runs one command on a night | lists and flags candidates; extracts CONFIRMED ones, labelled "not reviewed" |
| 2. Open | opens the one page named at the end of the run | shows every frame with the number of undecided candidates |
| 3. Mark | marks each candidate real, not real, same as another, or unsure; saves | shows how many are left |
| 4. Apply | runs the one command shown on the page | extracts what was marked real, removes what was not, labels the frame "reviewed" |

The run never stops to wait for an answer, so many nights can be reduced in one go and reviewed later.

**Independent Test**: a synthetic night with two frames, one crowded (injection-recovery, sources from S/N_opt 30 to 250). Follow
only the instructions printed by the pipeline and the page, from step 1 to 4, and compare the spectra with the injected sources.

1. **Given** undecided candidates, **When** a run ends, **Then** its last lines give the number per frame, the page to open and
   the next command.
2. **Given** a strong candidate that was not extracted, **Then** it is at the top of the page, marked "not extracted, please check".
3. **Given** a frame without review, **Then** its spectra say so in the header.
4. **Given** saved marks, **When** the command of step 4 is run, **Then** nothing else needs to be run by hand.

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

A bright star is a source that (i) has the shape of the PSF outside its core and (ii) has several connected saturated pixels in the
core. Survey coadds do not keep saturated pixels at the highest value: the star beside candidate 745 has a flat core at 9–12 with
sharp edges, while the same image reaches 62 elsewhere. So the check must recognise the flat core, or use a saturation mask or
header level if the image has one. Comparing pixels with the image maximum would miss this star.

1. **Given** an image with WCS or a matched slit, **When** a bright star lies near a candidate's position, **Then** the candidate
   carries `bright_star` with the distance and the number of saturated pixels.
2. **Given** a bright galaxy, or a star that is not saturated, **Then** no candidate is flagged because of it.
3. **Given** `image_source: none`, or an ambiguous slit match, **Then** the page says "not checked", never "no bright star".

## Edge Cases

- No flat, or a flat saturated at the column: defect check "not checked".
- A real source on a defect and beside a star: two flags, still listed, never moved down the page.
- A frame with no candidates, or with nothing CONFIRMED: the page and the last lines still say what happened.
- Marks saved for one frame of a night, or for only some of its candidates: apply those, and say what is left.
- A straight source (no drift) looks like a column defect. The joint search is weak there (5 of 8 listed at S/N_opt 20).
- `same` points to a candidate that is itself rejected, missing, or marked `same`: stop with a clear message.

## Requirements

- **FR-001** Every run MUST end by stating, per frame, how many candidates are undecided, which page to open and which command comes
  next. One page per night MUST link all frames.
- **FR-001a** One command MUST apply saved marks and update the spectra.
- **FR-001b** Products MUST state whether their frame was reviewed, not reviewed, or partly reviewed.
- **FR-001c** Candidates that were not extracted MUST be ordered by joint z where it exists, because main-search z drops in a
  crowded slit.
- **FR-002** Every candidate listed before this feature MUST still be listed.
- **FR-003** Flags MUST NOT change z, status, order or extraction.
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

- **SC-001** Crowding: with six injected sources of S/N_opt ≥ 60, 100% of the injected and real sources are on the page (measured
  before this spec: 72 of 72 and 60 of 60), and after perfect marks all of them are extracted.
- **SC-002** Truth: applying the marks in `tests/fixtures/truth/` extracts the 10 real candidates, none of the 22 rejected ones, and
  1293 only once.
- **SC-003** Steps: the test of US1 passes using only printed commands. The observer completes one real night without help.
- **SC-004** Bright stars: at least 95% of saturated synthetic stars found, none of the galaxies or unsaturated stars, through
  every image source that can carry the information. The star beside 745 is found.
- **SC-005** Held-out nights: completeness by injection, and flags against the observer's marks, on nights that were not used to set
  any limit. The observer marks some frames with flags and z hidden. Until then: "tuned on one pointing".
- **SC-006** No loss: 100% of injected sources listed before are still listed, including those on defects and beside stars.
- **SC-007** Flags on real sources: share of injected sources carrying `defective_column` reported (expected about 17%). No pass
  level is set.
- **SC-008** Added run time ≤ 10 s per frame.

## Gates before the plan (constitution)

- [x] Observer answered the open questions of draft 1 (2026-12-30)
- [x] Observer approves draft 2 (2026-12-31)
- [x] Upstream check: how PypeIt and pyKOSMOS treat bad columns, bright-star masks and close pairs → research.md §0
- [x] Reference notebooks and `resources/` consulted → research.md §1
- [ ] A test for each Success Criterion written and failing before the code (003 did this the wrong way round)

## Out of scope

Redefining CONFIRMED; deciding real or not real automatically; correcting the flat at defects (003/T020); sky-line residuals (003/T019); coadding frames
to settle 1172; A/B mode; line-only candidates.
