# Report: 004 Candidate Evidence

Dates are UT. Commands are given so that each number can be repeated.

## 1. Two telescope positions decide which candidates are real (T018, T019)

On 2025-02-01 both targets were observed at two positions along the slit. A source moves by the offset; a detector defect stays.
`python scripts/dither_check.py REDUCED "science.0012,science.0031 | science.0025,science.0028" --offset 11.5`

| | Offset | Repeats at shifted column | Repeats at same column | Neither, or both |
|---|---|---|---|---|
| Pointing 1, 4 frames | 44 columns (11.4″; log 11.5″) | 19 (11 extracted) | 25 (0 extracted) | 33 (7 extracted) |
| Pointing 2, 2 frames | 58 columns (15.0″; log 15″) | 11 (5 extracted) | 13 (1 extracted) | 9 (1 extracted) |

- A match in every compared frame happens by chance for 15% (pointing 1) and 21% (pointing 2) of columns, so single rows can be wrong.
- `defective_column` is on 27 of the 38 candidates that stay, and on 4 of the 30 that move. One of those 4 is a real source on a shallow
  defect, seen in both frames of its position.
- Five of the 7 "neither, or both" extractions of pointing 1 are real: neighbours there are 44 columns apart, like the offset, so they
  match both ways. The other two (750 and 757) are scattered light of a bright star and carry `bright_star`.
- Joint z ≥ 13 in crowded frames (T019): defects reach joint z = 20, so no cut in significance separates them from sources.

## 2. Bright stars (T015, SC-004)

`tests/unit/test_bright_stars.py`, and a larger trial of 24 synthetic skies with FWHM 0.9–1.7″, one band:

| | Flagged |
|---|---|
| Saturated stars (≥ 4 pixels), plain core | 485 of 490 |
| Saturated stars with bleed trails, as in survey coadds | 451 of 487 |
| Normal stars | 0 of 960 |
| Galaxies, axis ratio 0.12–1 | 0 of 960 |

Together 95.8%: SC-004 (95%) is met, but not for trails alone (92.6%); most of those misses have trails that run into a neighbour. In
the six survey images of the tuning nights, every star with an obvious flat core was found in each image of its field.

## 3. Truth and steps (SC-001 to SC-003)

`tests/integration/test_truth_marks.py` and `test_review_steps.py` pass. SC-003 still needs an observer to do one night.

## 4. Held-out nights (T021)

Searched once on 2026-12-31 with the limits of commit `eba3aee`: 2025-02-08 (1 exposure) and 2025-03-03 (7 exposures, 2 pointings).

**Completeness.** 48 curved sources (drift 17 columns, FWHM 6.1 columns) were added to six copies of raw frames of 2025-03-03.
A candidate within 6 columns counts as listed. At 5 of the 48 places there was already a candidate before.

| Optimal S/N, whole frame | 10 | 15 | 20 | 30 |
|---|---|---|---|---|
| Listed for review | 3 of 12 | 6 of 12 | 9 of 12 | 12 of 12 |
| Extracted without review | 0 | 0 | 0 | 0 |

**What held**: all 8 frames were reduced without a change; arc residuals 0.02–0.05 Å and sky-line residuals 0.09–0.25 Å; the
brightest trace of pointing 2 moves by 51.5 columns (13.3″), and the header offset is 13.4″.

**What did not hold**

- Automatic extraction is less pure than on the tuning night: of 20 extractions the observer marked 14 real, 2 as light of another object
  and 4 not real (§5). `extraction.min_z` = 15 does not transfer. Until reviewed, such spectra carry `REVSTAT = none`.
- The slit match is ambiguous on 7 of 8 frames, so there the star check says "not checked". The match needs several objects on the slit.
- `dither_check.py` first measured the offset from the candidates alone and locked onto the defects. It now takes the logged offset. This
  tool sets no limit of the pipeline.

## 5. The observer's marks on the held-out nights (T025)

Marked 2026-12-31 with significances and warnings hidden: `tests/fixtures/truth/held_out/`. Numbers by
`python scripts/score_marks.py tests/fixtures/truth/held_out/2025-03-03.csv` (and `2025-02-08.csv`).

| 2025-03-03, 7 frames | Real | Not real | Same light | Unsure |
|---|---|---|---|---|
| Candidates | 38 | 79 | 17 | 9 |
| Extracted without review | 12 | 2 | 2 | 0 |
| `defective_column` | 6 | 18 | 2 | 4 |
| `beside_negative` | 21 | 54 | 13 | 9 |
| `shares_light` | 3 | 2 | 7 | 1 |
| `nearly_straight` | 0 | 5 | 1 | 0 |
| Median of the larger z | 18.8 | 7.9 | 10.0 | 11.5 |

2025-02-08, 1 frame: 5 real (2 extracted), 15 not real (2 extracted), 1 same light.

- **The review is needed**: 26 of the 38 real objects were not extracted automatically.
- **Warnings help but do not decide**: `defective_column` is on 23% of the false and 16% of the real ones, much less useful than on the
  tuning frames (11 of 22 against 0 of 10). `beside_negative` is on more than half of both. `shares_light` points to 7 of 17 duplicates.
- One extraction marked real (`science.0093`, column 478) has no usable spectrum: median S/N -3.5, fitted width 0.
- **Conflict to settle**: 11 of the 43 real marks lie within 4 columns of 515, 560, 626, 668, 698, 722, 736, 769, 1022, 1062, 1236 or 1365. These
  columns show candidates on unrelated fields, as a detector defect does. The marks stay as the observer made them. Two telescope
  positions would decide.

**Limits of this test**: the first pages drew the slit at a wrong angle on faint fields (fixed in `5a15422`), which can only have
affected the comparison with the image. After seeing corrected pages the observer changed five marks, all in one frame
(`changes_after_marking.csv`); the table uses the first marks. The frame of 2025-02-08 was marked after a corrected page had been seen.
