# Report: 006 Stack First, Then Search and Review

Run on 2026-12-31. `SORTED` is a sorted night, `REDUCED` its reduction after `kosmos-reduce stack`.

## 1. Success criteria

| Criterion | Result | Command |
|---|---|---|
| SC-001 S/N_opt 20 per frame, four frames at two positions: ≥ 85% listed | **met**: 12 of 12 on the stack. The four single frames list 42 of 48 | `scripts/stack_recovery.py` |
| SC-002 fewer candidates from detector columns | **partly**: 9–10 on the stack, 4–8 on each single page, 21–28 on all four | same |
| SC-003 flux within 5%, ≥ 85% of the ideal S/N | **S/N met** (91–117%). **Flux met only for bright objects**: §2 | same |
| SC-004 offset across the slit recognised | **met**: all synthetic cases; in the real set two strips 12.0″ apart, two and three frames. A second real target had one frame 2.0″ aside, unknown before | `kosmos-reduce stack` |
| SC-005 observer marks one stack without help | **open** (006/T013) | — |

## 2. Sources added to raw frames

One real group, four 1800 s frames, two positions 44 columns apart; one of the frames shows another strip of the sky, which does not matter for added
sources. Seeds 1 and 2 with S/N_opt 20 per frame, seed 3 with 60 and 200. `added/true` subtracts what the frames show at that place without added light.

| S/N_opt per frame | e⁻ per row | Listed on the stack | measured / true | added / true | S/N of ideal |
|---|---|---|---|---|---|
| 20 | 14 | 12/12 | 1.06 ± 0.45 | median 1.04, mean 0.97 ± 0.15 | 0.91–1.17 |
| 60 | 41 | 2/3 | 1.03, 0.97 | 1.02, 0.96 | 0.97, 1.00 |
| 200 | 140 | 3/3 | 1.02–1.09 | 0.98–1.02 | 0.93–0.96 |

(± is the scatter of single sources.)

- The missed source lay 16 columns from a bright galaxy. No single frame lists it either: a blend, which needs the image (007).
- **The stated errors are too small for faint objects.** They give 2.5% for the average flux at S/N 20; the scatter is 15%, and 45% including what
  is there already. It comes from structure along the columns of about 5 e⁻ per row (0.3% of the sky), which does not average down with rows.
- A list of 22 candidates matches an empty place by chance in about 20% of cases. All 12 faint sources had z 7.5–12 in the joint search.

## 3. Found on the way

| Finding | Consequence |
|---|---|
| The sky under a masked object was interpolated from the two columns next to it. Their noise was carried over the whole object | Up to 15 columns per side now, **for the extraction only**: used in the searches, it moved weak candidates away from marks made earlier, which the tests with the observer's marks showed. **Changes all spectra slightly.** Synthetic frames, eight sources before and six after: faint source +10% → −1%, bright source +2.7% → +0.6% |
| The local sky level was a median, which lies below the mean of Poisson counts | Clipped mean |
| A faint object is partly fitted as sky. In a first version, spectra of S/N 20 sources ranged from 48% to 154% of the true flux | Objects marked on the stack are kept out of the sky fit of each frame, and their width is measured on the stack |
| The strongest candidate set the curve of the search although it was a defect | Flagged candidates never do. A galaxy went from z = 3.5 to 7.7 |
| Sums of exposures in the same folder would be stacked with their parts | Frames that start at the same time are used once |

## 4. Real groups

- **Drift.** In one set the telescope drifted by 15 and 41 columns (3.9″ and 7.6″ from the header). The pages say so.
- **One position does not help much.** For four frames without steps along the slit, the joint search gives a galaxy the same significance on the stack as on one
  frame (7.7 against 7.9): the column structure is the same in every frame. New exposures should move at least 10″ along the slit.

## 5. Limits

- Shifts are whole columns. The change of the trace shape with column (FR-006) was measured on two bright objects that moved by 44
  columns: up to 0.7 columns over most of the frame and 1.4 at its ends, for a width of 7. It is not corrected.
- The column term of the search is recovered from the stored sky model (002), so frames need not be reduced again.
- Tested on red frames; the blue and binned groups run, but no sources were added there.
- One group was used for tuning and for the counts. A held-out group is still missing.
