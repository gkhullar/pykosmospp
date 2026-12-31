# Plan: 005 Blue Grism, Centre Slit and 2×2 Binning

**Spec**: spec.md, approved 2026-12-31 · **Research**: research.md, written first · **Target**: v0.5

## Constitution Check (v1.2.1)

| Gate | Status |
|---|---|
| I. Approved packages only | numpy, scipy, astropy, matplotlib. No new dependency |
| II. Upstream check | research.md §0, 2026-12-31, before this plan |
| II. Parameter names | one new setting, `detector.by_binning`; limits stay in detector pixels |
| III. Provenance | `BINX`, `BINY`, `SETUP`, `ARCFILE` (all frames of the set), `WAVEREF`, `GAIN`, `RDNOISE` in every product |
| IV. Detector conventions | unchanged; `SlitGeometry` carries the binning |
| IV. Modules | changes only: `conventions`, `io/inventory`, `wavelength/{arc,tilt}`, `extraction/*`, `quality/{slit_identify,review_page}`, `pipeline` |
| V. Injection-recovery | synthetic binned against unbinned; real frames per set-up, in S/N_opt → report.md |
| V. Human-marked truth | none exists for blue; pages are produced for the observer to mark |
| VI. References consulted | research.md §1 |
| VII. No skipped tests; tests first | `tests/unit/test_setups.py` written before the code |

**Deviations**: (1) scaling of the search modules and the tests of this feature were begun as a draft before the plan; (2) no held-out
red centre night exists (research §4); (3) single frames only, as in 003, 004 and 007.

## Data flow

    headers -> set-up (grism, slit position, binning) -> template, gain/read noise, conversion of lengths
    arc frames -> complete sets -> nearest set -> line match per lamp -> joint fit -> own sky lines -> WAVEREF sky | arc only
    everything after calibration: as before, lengths converted once

## How red low stays unchanged (FR-002)

`binned(n, 1)` returns `n`. The arc of three lamps in one frame takes the former path. Checked by reducing two frames with `main` and
with this branch and comparing every product array (SC-005).
