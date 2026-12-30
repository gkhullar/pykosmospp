# Tasks: Faint Trace Detection (002)

**Input**: spec.md, plan.md, research.md, data-model.md, contracts/ (this folder). **Constitution**: v1.2.0.
**Tests are mandatory** (constitution V, VII): each implementation task is preceded by its test task; tests are written first and must fail before implementation. No skip/xfail anywhere.
**Format**: `- [ ] T### [P?] [Story] Description` — [P] = parallelisable (different files, no dependency). Task IDs are local to 002 (cite as 002/T###).

**Implementation status (2026-12-29)**: Phases 0–6 implemented and tested except T012 (user), T031 (QA plot), T037 (decisions log); Phase 7 T039 done, T038/T040–T042 open; Phase 8–9 open. Findings that changed defaults: research.md §11.

## Phase 0: Constitution Gates

- [x] T001 Upstream check: PypeIt 2.0.0–3.0.1 release notes, object-finding, A-B and parameter docs; pyKOSMOS 0.3.8.1 `trace`; specreduce 1.4.1 → research.md §0; learning-resources-catalog.md updated
- [x] T002 Constitution v1.2.0 (upstream check, detector conventions, injection-recovery, VII no skipped tests) and template updates
- [x] T003 Add `tests/conftest.py` enforcing VII: collection error on skip/skipif/xfail markers; runtime skips/xfails reported as failures; self-test in `tests/unit/test_conftest_policy.py` using `pytester`-free subprocess check
- [x] T004 Remove all 44 skip markers (done: 36 decorators + 8 runtime skips removed; suite 0 skipped) and runtime skips from 001 tests; record each resulting failure in KNOWN_ISSUES.md with owner and target task (001 debt; tests of superseded trace-detection API are rewritten by T024/T031, named there)
- [x] T005 Cascade 002 into 001 docs: spec.md US2, research.md §1–§2, data-model §10, tasks.md, contracts/config-schema.yaml marked superseded/extended with pointers to 002

## Phase 1: Setup

- [x] T006 [P] Tests then implementation: `src/conventions.py` (axis constants, `SlitGeometry.from_flat`, `full`, `slit_mask`); test measures 446–1682 on `data_tests/flats/flat.0026.fits` (±3 px) and orientation constants
- [x] T007 [P] Tests then implementation: `FindObjConfig` in `src/extraction/findobj_types.py` from contracts/findobj-config.yaml defaults; deprecated 001 aliases with DeprecationWarning; auto values (`find_negative`, `skip_final_global`) resolved by mode
- [x] T008 [P] Script `scripts/make_sky_template.py` + fixture `tests/fixtures/kosmos_sky_spectrum.npy`: per-row sky spectrum (e⁻/px, 1800 s) from `science.0025` columns outside provisional source zone 880–980, smile-corrected with the arc tilt model once T013 exists (first version: median of central 200 columns of each side)

## Phase 2: Foundational

- [x] T009 Data types in `src/extraction/findobj_types.py`: DetectionCandidate, FindObjectsInput, FindObjectsResult (with `to_header_cards`, `to_table`, `to_yaml`) per data-model §4, §6
- [x] T010 Extend `src/models.py: Trace` with data-model §5 fields (backward compatible defaults); fix the axis docstring to the convention (spatial = column, spectral = row); unit test for defaults and round-trip to table
- [x] T011 [P] Tests: `tests/unit/test_tilt.py` — synthetic arc with known parabolic smile (8 rows) recovered to RMS ≤ 0.3 rows; real arc `arc.0023` gives smile 10–18 rows p2p consistent with sky-line measurement (research §1)
- [ ] T012 [USER] Hand-mark ground truth on real frames: `tests/fixtures/truth/science.0025.yaml` (sources: class, column at rows 500/2048/3500, FWHM estimate) and the A/B reference dataset (Q-OPEN-3). Blocks T052
- [x] T013 Implement `src/wavelength/tilt.py` (fit_tilt_model, TiltModel; fallback to sky lines) to pass T011
- [x] T014 [P] Tests: `tests/unit/test_skymodel.py` — synthetic frame with curved sky lines and illumination gradient: residual RMS / sqrt(V) within 10% of 1 on blank sky; masked compact source flux absorbed < 1%; A/B residual-sky mode removes 3% sky-line variation to noise level
- [x] T015 Implement `src/extraction/skymodel.py` (fit_global_sky, object_mask) to pass T014; runtime ≤ 15 s per full frame

## Phase 3: User Story 1 — Injection-Recovery Framework (P1)

**Independent Test**: S/N_opt accuracy ≤ 2%; oracle detector → 100% completeness, 0 false positives; null detector → 0%.

- [x] T016 [P] [US1] Tests `tests/unit/test_injection.py`: frame conventions (λ decreasing with row via sky template, slit columns, smile), S/N_opt recomputed within 2% for both classes, A/B source offset and independent noise, sky-line variability, real-frame injection adds flux in e⁻ with Poisson noise, determinism for fixed seed
- [x] T017 [US1] Implement `src/validation/injection.py` per contracts/python-api.md to pass T016
- [x] T018 [P] [US1] Tests `tests/unit/test_recovery.py`: matching rule (spec SC preamble), oracle/null detectors, completeness with Wilson interval, false positives per frame, position stats
- [x] T019 [US1] Implement `src/validation/recovery.py` (match, run_grid, FAST_GRID, FULL_GRID, report CSV/PNG) to pass T018
- [x] T020 [US1] CLI `kosmos-reduce injection-test` in `src/cli.py`
- [x] T021 [US1] Fast tier `tests/injection/test_recovery_fast.py`: runs FAST_GRID with `find_objects` for both modes and both classes; asserts SC-001..SC-004 at tier resolution (completeness at S/N_opt 8 / 10 ≥ the SC value minus the Wilson 68% half-width; false positives ≤ 0.1/frame over blank frames); runtime ≤ 120 s. Written now; fails until US2/US3 are implemented (TDD)

**Checkpoint US1**: T016–T020 pass; T021 runs (failing on SC assertions is expected until Phase 5).

## Phase 4: User Story 2 — Faint Continuum Detection and Tracing (P1) 🎯 MVP

**Independent Test**: fast tier continuum cells (single + A/B) and full-grid continuum report meet SC-001, SC-003, SC-004, SC-005, SC-009.

- [x] T022 [P] [US2] Tests `tests/unit/test_findobj.py` (continuum): pure-noise z profile has MAD-scale 1.00 ± 0.05 in both modes; injected S/N_opt=10 compact source detected with z ≈ 10 ± 2 in bank mode; drift search recovers 20-px-drift trace; pypeit mode equals smoothed formal S/N; v0.2.1 regression frame (research §9) recovered (SC-009); two sources 30 px apart both found; edge trimming
- [x] T023 [US2] Implement continuum channel in `src/extraction/findobj.py` (collapse_blocks, continuum_statistic, detect_continuum, blending, edge trim, maxnumber) to pass T022
- [x] T024 [P] [US2] Tests `tests/unit/test_tracefit.py`: direct trace RMS ≤ 1 px at S/N_opt 10 with curvature; std crutch offset accuracy ≤ 0.5 px at S/N_opt 6; bright-source crutch; slit-parallel fallback flagged; residual-slope diagnostic reported. Replaces old `tests/test_extraction.py` / `tests/unit/test_extraction.py` trace-detection tests (named in T004)
- [x] T025 [US2] Implement `src/extraction/tracefit.py` (fit_trace, crutch_trace, load/save reference trace) to pass T024
- [x] T026 [P] [US2] Tests `tests/unit/test_findobj_loop.py` (single mode): pass log shows S1→S2→S3→S4→S5 order; candidate set converges; final sky refit excludes confirmed sources; CONFIRMED only after post-mask threshold; S8 variance update; determinism (SC-006)
- [x] T027 [US2] Implement `src/extraction/findobj_loop.py` single mode (S0–S8) to pass T026
- [x] T028 [P] [US2] Tests A/B: measure_dither recovers Δ within 0.5 px (Δ = 40–250 px); negative counterpart required for CONFIRMED; off-slit counterpart → CANDIDATE + flag; maxnumber counts signs separately; real null pair `science.0025 − science.0028` gives ≤ 0.1 false positives per frame outside known sources
- [x] T029 [US2] Implement A/B mode in `findobj_loop.py` (`find_objects_ab`, `measure_dither`, header-offset prediction, confirmation) to pass T028
- [x] T030 [US2] Convert `src/extraction/trace.py: detect_traces_cross_correlation` into a deprecated wrapper over `find_objects_single` (variance optional, DeprecationWarning); update `examples/tutorial.ipynb` calls
- [ ] T031 [US2] QA plot `src/extraction/findobj_qa.py` (residual + traces by status, z profiles per pass with thresholds, per-trace fit and residual slope); smoke test writes PNG

**Checkpoint US2**: T022–T031 pass; fast-tier continuum cells meet SC-001/SC-003/SC-004.

## Phase 5: User Story 3 — Emission-Line Blob Detection (P1)

**Independent Test**: fast tier line_blob cells (single + A/B, on/off sky lines) and full-grid report meet SC-002, SC-003, SC-004.

- [x] T032 [P] [US3] Tests (line channel) in `tests/unit/test_findobj.py`: pure-noise z-map MAD-scale 1.00 ± 0.05; blob line S/N_opt=10 recovered within spatial/spectral tolerance; blob on 5577/6300 rows recovered after tilt-aware sky; cosmic ray (1–2 px, 500 e⁻) vetoed; row-constant sky residual produces no candidates
- [x] T033 [US3] Implement `detect_lines` in `src/extraction/findobj.py` to pass T032
- [x] T034 [US3] Integrate line channel into the loop (S2/S5, object mask uses row window, A/B confirmation at same rows and x+Δ); line traces via crutch through blob centroid; tests in `test_findobj_loop.py`

**Checkpoint US3**: fast tier fully green (SC-001..SC-004).

## Phase 6: User Story 4 — Fallbacks and Provenance (P2)

- [x] T035 [P] [US4] Tests: NO_DETECTION result with best_z/best_x on blank frame; `manual` "spat:spec:fwhm" creates MANUAL trace not counted in maxnumber; header cards TRCMETH/TRCSTAT/TRCZ/TRCCHAN per trace; YAML log round-trip
- [x] T036 [US4] Implement manual traces, NO_DETECTION reporting, header/table/YAML outputs to pass T035
- [ ] T037 [US4] Decisions log `decisions.yaml` (manual placements, viewer choices) written per frame; provenance test

## Phase 7: Benchmark and Pipeline Integration

- [ ] T038 [P] Full-grid runner performance: ≤ 60 s per full frame (SC-007) measured and logged
- [x] T039 Pipeline integration (code done; the 001 end-to-end test still fails upstream at file discovery — KNOWN_ISSUES #21) (FR-016): `src/pipeline.py` calls `find_objects_single`/`find_objects_ab` with variance + CR mask, subtracts returned sky, passes variance to `fit_profile` (fixes pipeline.py:304, :331); integration test `tests/integration/test_pipeline_e2e.py` runs end-to-end on synthetic data with an injected source and finds it
- [ ] T040 Benchmark (research D4): `injection-test --grid full --detection-mode both` plus specreduce `FitTrace` baseline; write `reports/injection/benchmark_D4.md`; set the `detection_mode` default; record "D4 outcome" in research.md §3; update contracts and config defaults accordingly
- [ ] T041 CLI `kosmos-reduce find-objects` (single and A/B) writing traces table, header cards, YAML log, QA plot
- [ ] T042 `config/kosmos_defaults.yaml`: add `findobj`, `trace`, `skysub`, `tilt`, `ab` sections from the contract; keep deprecated keys commented with pointers

## Phase 8: User Story 5 — Interactive Confirmation Viewer (P3)

> US5 is implemented by 003/US2 as a static review page plus a decisions file (2026-12-30). T043–T046 are closed by 003/T008–T010.

- [x] T043 (superseded) [P] [US5] Tests: viewer driven with Agg backend and synthetic events returns accepted ids and manual placements
- [x] T044 (superseded) [US5] Implement `src/extraction/interactive.py` (residual image, traces by status, z profile, accept/reject, click-to-place manual trace)
- [x] T045 (superseded) [US5] Wire `--mode interactive` in pipeline/CLI; cancellation returns exit code 5 (001 cli-spec)
- [x] T046 (superseded) [US5] Viewer decisions recorded through T037

## Phase 9: Polish

- [ ] T047 [P] Determinism test across two processes (SC-006)
- [ ] T048 [P] Docs: `docs/source` page for object finding (algorithm, PypeIt mapping, conventions); tutorial section 5 rewritten
- [ ] T049 Update KNOWN_ISSUES.md and CHANGELOG.md (v0.3.0)
- [x] T050 Remove `specs/proposals/us2/` from active docs (move to `specs/002-faint-trace-detection/proposals/` as historical inputs)
- [ ] T051 `/speckit.analyze`-style consistency pass: every FR → task, every SC → test
- [ ] T052 Real-frame truth tests (after T012): detections on `science.0025` match human truth; real-frame injection completeness within 10 percentage points of synthetic at S/N_opt 8–15

## Dependencies

- Phase 0 → Phase 1 → Phase 2 → US1 (Phase 3) → US2 (Phase 4) → US3 (Phase 5) → US4 → Phase 7 → US5 → Polish.
- T013 (tilt) before T015 (sky); T015 before T027; T017/T019 before T021; T023 + T025 before T027; T027 before T029 and T034.
- T012 is a user action and only blocks T052 and the final exclusion zone of T008.

## Requirement Coverage

| Requirement | Tasks | | Requirement | Tasks |
|---|---|---|---|---|
| FR-001 | T026, T027 | | FR-010 | T024, T025 |
| FR-002, FR-003 | T028, T029 | | FR-011 | T023, T035, T036 |
| FR-004, FR-005 | T022, T023 | | FR-012 | T009, T035, T036 |
| FR-006 | T032, T033 | | FR-013 | T016–T021 |
| FR-007 | T028, T029, T034 | | FR-014 | T031 |
| FR-008 | T026, T027 | | FR-015 | T026, T047 |
| FR-009 | T011–T015 | | FR-016 | T039 |
| FR-017 | T007, T042 | | SC-001..SC-005 | T021, T040, T052 |
| SC-006 | T026, T047 | | SC-007 | T021, T038 |
| SC-008 | T003, T004 | | SC-009 | T022 |
