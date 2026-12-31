# Report: 003 Joint Search and Review

Run 2026-12-30 with `scripts/compare_pykosmos.py` (fixed seeds) on `science.0025` and `science.0028`, single-frame mode.
pyKOSMOS 0.3.8.1, specreduce 1.4.1. S/N_opt uses the measured gain and read noise (0.6 e⁻/ADU, 6.3 e⁻). Figures: `docs/source/_static/comparison/`.

## 1. Detection at empty positions (SC-001, SC-002)

| Sources | S/N_opt | n | confirmed | main search | joint search | listed (either) |
|---|---|---|---|---|---|---|
| drifting (share 0.5 or 1) | 15 | 40 | 3 | 7 | 16 | 19 |
| drifting (share 0.5 or 1) | 20 | 40 | 4 | 10 | 28 | 33 |
| drifting (share 0.5 or 1) | 30 | 40 | 3 | 18 | 37 | 37 |
| drifting (share 0.5 or 1) | 60 | 40 | 8 | 31 | 38 | 40 |
| straight (share 0) | 15 | 8 | 0 | 2 | 1 | 3 |
| straight (share 0) | 20 | 8 | 0 | 2 | 5 | 5 |
| straight (share 0) | 30 | 8 | 1 | 5 | 3 | 6 |
| straight (share 0) | 60 | 8 | 0 | 3 | 7 | 7 |

FWHM 4, 6 or 9 px; flat, red, blue or broken spectra; random bend of 1 px rms.

**SC-001 met**: 37/40 = 92% at S/N_opt 30 (68% interval 87–96%) and 33/40 at 20. The interval includes values below 90%.
**SC-002 met**: by construction, and no listed source was lost.
**SC-003 met**: `tests/unit/test_joint_search.py`.
**SC-005 met**: the joint search adds 1 s per frame.

## 2. False candidates (SC-004), nothing injected

| Frame | candidates besides the 5 objects | of these from the main search | negative peaks above 5σ |
|---|---|---|---|
| science.0025 | 13 | 6 | 11 |
| science.0028 | 12 | 6 | 7 |

Judged by the observer in §6.

## 3. Tracing: within 2 px rms of the truth, of 48

| S/N_opt | peak/sky | this pipeline, no position | pyKOSMOS, 8 / 20 bins | pyKOSMOS on our sky-subtracted frame, 8 / 20 bins |
|---|---|---|---|---|
| 30 | 0.05 | 39 | 5 / 1 | 1 / 2 |
| 60 | 0.10 | 44 | 15 / 9 | 14 / 9 |
| 125 | 0.21 | 47 | 14 / 18 | 33 / 25 |
| 250 | 0.41 | 48 | 27 / 30 | 46 / 41 |
| 500 | 0.82 | 48 | 33 / 34 | 47 / 47 |
| 1000 | 1.64 | 48 | 46 / 43 | 48 / 48 |

pyKOSMOS gets the true position and a ±20 px window. For this pipeline, the best candidate within 12 px of the source counts.

pyKOSMOS on real objects, rms offset from our trace in px (frame as observed / sky subtracted):

- `science.0025`: 917: 0.3 / 0.3, 944: 4.8 / 2.9, 880: 10.4 / 3.2, 1015: 10.8 / 44.6, 1293: 8.0 / 1.7
- `science.0028`: 917: 3.1 / 0.2, 943: 3.8 / 0.2, 1016: 46.8 / 159.0, 879: 9.5 / 1.1, 1292: 5.6 / 5.9

Without a position:

| Frame | rms from brightest object | same, 55 bins | r with objects erased | r with sky model alone | with position |
|---|---|---|---|---|---|
| science.0025 | 96 px | 127 px | 0.82 | 0.90 | 0.3 px |
| science.0028 | 92 px | 91 px | 0.89 | 0.95 | 3.1 px |

## 4. Extraction, true trace given, median of 24

| Settings | S/N_opt | flux scale | S/N per px between lines | on lines | scatter / quoted error |
|---|---|---|---|---|---|
| this pipeline | 60 | 1.16 | 0.77 | 0.34 | 1.42 |
| this pipeline | 125 | 1.08 | 1.52 | 0.67 | 1.41 |
| this pipeline | 250 | 1.04 | 2.96 | 1.31 | 1.37 |
| this pipeline | 500 | 1.02 | 5.85 | 2.57 | 1.31 |
| pyKOSMOS 8/7/3 (default) | 60 | 1.30 | 0.68 | 0.54 | 7.02 |
| pyKOSMOS 8/7/3 (default) | 125 | 0.96 | 0.96 | 0.75 | 6.81 |
| pyKOSMOS 8/7/3 (default) | 250 | 0.85 | 1.62 | 1.22 | 6.03 |
| pyKOSMOS 8/7/3 (default) | 500 | 0.84 | 3.14 | 2.20 | 4.71 |
| pyKOSMOS 8/16/14 | 60 | 1.16 | 0.97 | 0.59 | 5.48 |
| pyKOSMOS 8/16/14 | 125 | 0.93 | 1.49 | 0.90 | 5.03 |
| pyKOSMOS 8/16/14 | 250 | 0.89 | 2.76 | 1.57 | 4.02 |
| pyKOSMOS 8/16/14 | 500 | 0.88 | 5.43 | 2.98 | 2.99 |
| pyKOSMOS 12/16/14 | 60 | 1.27 | 0.85 | 0.48 | 6.05 |
| pyKOSMOS 12/16/14 | 125 | 1.05 | 1.35 | 0.79 | 5.54 |
| pyKOSMOS 12/16/14 | 250 | 1.00 | 2.49 | 1.36 | 4.50 |
| pyKOSMOS 12/16/14 | 500 | 0.98 | 4.92 | 2.57 | 3.40 |

pyKOSMOS settings are apwidth/skysep/skywidth. This pipeline is not deeper, and is worse on sky lines (research F3).

pyKOSMOS sky windows, noiseless source, share of flux returned:

| FWHM | 8/7/3 | 8/16/14 | 10/3/2 |
|---|---|---|---|
| 4 | 0.98 | 0.98 | 0.42 |
| 6 | 0.84 | 0.88 | 0.15 |
| 9 | 0.54 | 0.70 | 0.04 |

## 5. Regression (FR-004)

Without decisions, all 10 extracted spectra of the two frames are identical to those made before this feature.

## 6. Comparison with human marks (T017)

Truth: `tests/fixtures/truth/`, 35 candidates in two frames: 10 real (the same 5 objects), 22 not real, 1 same light as another
object, 2 unsure.

- Automatic extraction agrees with the marks: 10 of 10 real extracted, no rejected candidate extracted.
- z in the main search does not separate them: real ≥ 18.4, not real ≤ 22.1. 3 of the 8 CONFIRMED in `science.0028` were rejected.
- z in the joint search does: real ≥ 26.1, not real ≤ 12.6. These frames were also used to develop it.
- Of the 13 candidates found only by the joint search, none is a confirmed new object: 10 not real, 1 same light as another object,
  2 unsure (one position, in both frames).

The marks cover only listed candidates, so they do not measure completeness.

## Not covered

A/B mode; another night. See research.md §4.
