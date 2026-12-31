# Report: 004 Candidate Evidence

Dates are UT. Commands are given so that each number can be repeated.

## 1. Two telescope positions decide which candidates are real (T018, T019)

On 2025-02-01 both targets were observed at two positions along the slit. A source moves by the offset; a detector defect stays.
`python scripts/dither_check.py REDUCED "science.0012,science.0031 | science.0025,science.0028"`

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

Not searched yet.
