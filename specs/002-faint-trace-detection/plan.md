# Implementation Plan: Faint Trace Detection (002)

**Branch**: `002-faint-trace-detection` | **Date**: 2026-12-29 | **Spec**: [spec.md](./spec.md) | **Research**: [research.md](./research.md)
**Constitution**: v1.2.0

## Summary

Replace the v0.2.1 trace detector with a PypeIt-3.0-style object-finding loop for KOSMOS long-slit frames: preliminary detection → sky subtraction with objects masked → iterative final detection that confirms candidates → trace fitting with reference-trace crutches. It works in single-frame and A/B-difference modes, has a continuum channel (one statistic with `pypeit` and `bank` configurations) and an emission-line blob channel, and is validated by an injection-recovery framework that is built first.

## Technical Context

**Language/Version**: Python 3.10+
**Primary Dependencies**: numpy, scipy (`ndimage`, `interpolate.make_lsq_spline`, `signal`, `optimize.brentq`, `special`), astropy (FITS, stats, modeling Legendre via numpy.polynomial), matplotlib (QA). No new dependencies.
**Storage**: FITS (traces as binary tables + header keywords), YAML (per-frame log, decisions, config), CSV (injection tables).
**Testing**: pytest; fast injection tier inside pytest; full grid via CLI. `tests/conftest.py` enforces no skips (constitution VII).
**Target Platform**: macOS/Linux laptop.
**Performance Goals**: ≤ 60 s per full frame for the whole loop; fast injection tier ≤ 120 s.
**Constraints**: deterministic; frames in electrons with variance; no hard-coded slit range.
**Scale/Scope**: one long slit, 1–10 sources per frame, up to ~20 frames per night.

### KOSMOS Detector Conventions (restated from constitution IV)

`data[row, col]`, rows = spectral (4096), columns = spatial (2148). Wavelength decreases with row (row 0 ≈ 9030 Å, row 4095 ≈ 4950 Å, red disperser). Trace = x(row). Illuminated slit measured from flat (446–1682 on 2025-02-01). Sky lines curved (10–18 rows p2p). Dither along columns; no `NODPOS`.

## Constitution Check

*GATE: passed before Phase 0; re-checked after Phase 1 design (2026-12-29).*

| Gate | Status | Evidence |
|---|---|---|
| I. Approved packages only | ✅ | numpy/scipy/astropy/matplotlib |
| I. No custom algorithm without justification | ✅ | matched filter, b-spline sky and Legendre traces justified in research §3–§6 with PypeIt equivalents |
| II. PypeIt/pyKOSMOS vocabulary | ✅ | contracts/findobj-config.yaml maps every name |
| II. Upstream check recorded | ✅ | research §0 (2026-12-29, PypeIt 2.0.0–3.0.1, pyKOSMOS 0.3.8.1, specreduce 1.4.1) |
| II. Determinism | ✅ | FR-015, SC-006; seeded RNG, no threaded BLAS-dependent fits |
| III. Provenance | ✅ | FR-012 headers/tables + per-frame YAML; decisions log (US4) |
| IV. Modular architecture | ✅ | new modules below, each independently testable |
| IV. Detector conventions | ✅ | restated above; `src/conventions.py` single source of truth |
| V. Injection-recovery Independent Tests | ✅ | US1–US4 independent tests; SC-001..SC-005 in S/N_opt |
| V. Human-marked real-data truth | ⚠️ scheduled | task T012 (user action); until done, real-frame injection uses a provisional exclusion zone and no real-frame truth assertions exist |
| VI. Resources consulted | ✅ | pyKOSMOS `trace` source, user notebook `apo05workflow.ipynb`, pyKOSMOS arc templates |
| VII. No skipped tests | ✅ planned | T003–T004 add enforcement and remove the 44 existing skip markers |

## Architecture

```
                 ┌──────────────────── 002 object finding (src/extraction/findobj_loop.py) ───────────────────┐
calibrated  ──►  │ S0 assemble (single | A−B) ─► S1 sky (no mask) ─► S2 detect ─► S3 mask ─► S4 sky (masked) │
frames (e⁻,      │        ▲                                                         │                         │
var, mask)       │        └──────────── repeat S3–S5 until stable (max_find_iter) ◄─ S5 detect                 │
                 │ S6 confirm (single: post-mask threshold | A/B: negative counterpart) ─► S7 trace fit        │
tilt model ────► │ S8 final sky + model variance (single mode)                                                │
reference trace ►└──────────────────────────────────────────── FindObjectsResult ──────────────────────────────┘
                                                                     │
                                         001 PipelineRunner: subtract sky, fit profile (with variance), extract
validation/injection.py ── builds frames, injects, calls find_objects, scores ── RecoveryTable / report
```

## Project Structure

### Documentation (this feature)

```
specs/002-faint-trace-detection/
├── spec.md, research.md, plan.md, data-model.md, quickstart.md, tasks.md
├── contracts/findobj-config.yaml      # config schema, PypeIt name mapping, defaults
├── contracts/python-api.md            # public function signatures
└── checklists/requirements.md
```

### Source Code

```
src/
├── conventions.py              # NEW: axis/orientation constants, slit-range measurement
├── wavelength/tilt.py          # NEW: TiltModel fit from arc / sky lines
├── extraction/
│   ├── skymodel.py             # NEW: global sky (b-spline in tilt coordinate × illumination + additive)
│   ├── findobj.py              # NEW: continuum statistic (pypeit | bank), line channel, peaks, vetoes
│   ├── tracefit.py             # NEW: block centroids, Legendre fit, crutches
│   ├── findobj_loop.py         # NEW: S0–S8 orchestration, A/B pairing, confirmation
│   ├── findobj_qa.py           # NEW: QA plot (obj_trace analogue)
│   └── trace.py                # CHANGED: detect_traces_cross_correlation → deprecated wrapper
├── validation/
│   ├── __init__.py             # NEW
│   ├── injection.py            # NEW: synthetic frames, source models, S/N_opt scaling, A/B, real-frame injection
│   └── recovery.py             # NEW: matching, metrics, grid runner, report
├── models.py                   # CHANGED: Trace extended; new dataclasses in extraction/findobj_types.py
├── pipeline.py                 # CHANGED: call find_objects; fix variance bugs (pipeline.py:304, :331)
├── cli.py                      # CHANGED: `injection-test`, `find-objects` subcommands
└── io/config.py                # CHANGED: findobj/skysub/trace/ab sections + deprecated aliases
tests/
├── conftest.py                 # NEW: no-skip enforcement
├── fixtures/kosmos_sky_spectrum.npy   # NEW: real sky spectrum template (from science.0025)
├── unit/test_conventions.py, test_tilt.py, test_skymodel.py, test_findobj.py, test_tracefit.py  # NEW
├── unit/test_injection.py      # NEW: harness self-tests (oracle/null detectors, S/N_opt accuracy)
└── injection/test_recovery_fast.py   # NEW: fast tier; SC-001..SC-004 checks at tier resolution
```

## Supersession Map (001 → 002)

| 001 item | Status | Replaced by |
|---|---|---|
| spec.md User Story 2 | superseded | 002 US1–US5 |
| research.md §1 (cross-correlation, emission masking) | superseded | 002 research §2–§5 |
| research.md §2 (iterative AB subtraction, NODPOS pairing) | superseded for detection | 002 research §6–§7 (A−B residual sky, offset pairing) |
| research.md §3 (interactive viewer) | carried into 002 US5 | 002 T043–T046 |
| tasks T057–T062 (viewer) | superseded | 002 US5 tasks |
| tasks T063–T065b (multi-width, metadata, dedup, faint fallback) | superseded | 002 US2/US4 tasks |
| tasks T092–T095 (AB subtraction, pairing) | superseded for detection | 002 T028–T029; 001 keeps AB *extraction* bookkeeping |
| task T123 (faint galaxy scenario) | superseded | 002 US1 fast tier + full grid |
| data-model §10 Trace | extended | 002 data-model §4 |
| config `trace_detection.*` | deprecated aliases | `findobj.*` (contracts/findobj-config.yaml) |

## Complexity Tracking

| Addition | Why needed | Simpler alternative rejected because |
|---|---|---|
| Tilt model | sky lines curve 10–18 rows; single-frame sky residuals would create fake line blobs | row-parallel sky fails at sky lines (measured) |
| Two detection configurations | user asked to compare A and B without two stories | two separate implementations would duplicate S0–S8 |
| Line channel | user test case 2 | `find_min_max` needs prior knowledge of the line row |

## Open Clarifications (to resolve with `/speckit.clarify`; defaults in use until answered)

- **Q-OPEN-1** (answered 2026-12-29): No standard star was taken. Trace shapes come from the bright-source crutch, else the slit-parallel fallback. Fluxing will use the user's own photometry and is deferred.
- **Q-OPEN-2** (deferred 2026-12-29): the data were probably not dithered. A/B mode stays available but optional; initial reductions are single-frame and the goal is a 1D spectrum first.
- **Q-OPEN-3** (deferred with Q-OPEN-2): Which real A/B dataset should be the reference? `data_tests/science.0025/0028` share the same pointing (not dithered). Default: synthetic A/B plus the real null pair until provided.
- **Q-OPEN-4**: Ground truth: user to hand-mark sources (columns at a few rows, class) in `science.0025` and the A/B dataset (task T012).
- **Q-OPEN-5**: Typical line widths of the emission-line blobs (rows)? Default bank 2–15 rows FWHM.
