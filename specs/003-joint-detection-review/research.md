# Research: 003 Joint Search and Review

## §0 Upstream check (constitution II)

Read 2026-12-30, before the plan.

| Package | Latest | Relevant to this feature |
|---|---|---|
| PypeIt | 3.0.1 (2026-12-07) | No joint or covariance-based object finding. `snr_thresh` keeps its name and meaning |
| pyKOSMOS | 0.3.8.1 (last commit 2025-08-01) | No detection step. `trace` wraps specreduce `FitTrace`. `BoxcarExtract` errors omit the sky noise (`sigB = 1`), and `skysep` is measured from the trace centre, not the aperture edge as its docstring says |
| specreduce | 1.9.0 (2026-05-06); 1.4.1 installed | `FitTrace` differs only in masking options, so the comparison holds for both |

## §1 What limits faint sources on real single frames

Measured on `science.0025` and `science.0028` (same pointing, lamp flat applied, no per-column factor in the sky model).

- Averaged over 64 channels, single channels scatter 1.4 times the photon noise; the sum over all channels, 6.6 times. The excess
  repeats along columns.
- The correlation between channels falls from 0.37 (adjacent blocks) to 0.10 (28 blocks apart). So the pattern changes
  with wavelength, and one factor per column cannot remove it.
- It is the same in both exposures (r = 0.87) and unrelated to the lamp flat (r = −0.05).
- Several columns are defective in both frames: 515, 560, 626, 698, 722, 736. Those near 560 and 626 also show in the lamp flat.

## §2 Decisions

| Decision | Reason | Rejected |
|---|---|---|
| Pattern = correlated noise measured from the frame | keeps the source flux in the data | one factor per column (002/F12): absorbs or weakens the source |
| Search on the brightest trace's curve × amplitude + bend | real traces curve alike, not identically | fixed curve: 28 of 50 found at S/N_opt 20, against 37 with the bend |
| 3 spectral slopes | red and blue sources both occur | flat spectra only |
| Mask what is found, measure noise again, 3 rounds | otherwise sources raise the noise | one round |
| Union with the 002 list | 002 listed 10 of 160 injected curved sources that the joint search missed | replacement |
| Never confirm automatically | negative peaks above 5σ: 11 and 7 per frame | automatic confirmation |
| Bright traces (z ≥ 25) masked | their residual wings imitate neighbours | searching everywhere |

## §3 Findings

- **F1** A candidate the user judged not real from the image (columns 1469 and 1481 in the two frames; 9σ and 20σ in 002) has
  only 1.8σ and 1.5σ in the joint search. The search did not use that judgement.
- **F2** Straight sources (a = 0) are found less often than curved ones, because they look like the pattern. See report.md.
- **F3** Compared with pyKOSMOS using wide sky windows, our extraction is not deeper, and is noisier on sky lines (report.md §4).
  Local sky beside the object removes line residuals that the global model leaves. Follow-up for 001/002, not fixed here.
- **F4** Provenance (constitution III) was incomplete before this feature: settings and software versions were not stored. Fixed with
  `provenance_<time>.yaml` and `PIPEVER`.

## §4 Limits of the evidence

- Thresholds and grid were chosen on the same two frames that are used for the test. Both come from one night and one pointing.
- Injected sources use the shapes of real traces, plus a random bend of about 1 px. A source of a very different shape is not covered.
- A/B mode is not covered.
- The negative-peak count describes the noise only if the noise is symmetric. Defective columns are not.
