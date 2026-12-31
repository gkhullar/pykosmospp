# Known Issues — pyKOSMOS++

**Last updated**: 2026-12-30 · **Constitution**: v1.2.1 · **Branch state**: 002-faint-trace-detection implemented (Phases 0–6 + pipeline wiring)

## Test status (honest, no skips)

| | Count |
|---|---|
| Tests | 238 |
| Passed | 198 |
| Failed | 34 |
| Errors | 6 |
| **Skipped** | **0** (constitution VII; enforced by `tests/conftest.py`) |

Until 2026-12-29 the suite reported "50 passed, 58 skipped": 44 skip markers (36 decorators, 8 runtime `pytest.skip`) hid the failures below, including that the end-to-end pipeline could not run trace detection (missing `variance_2d` argument at `pipeline.py:304`, missing variance at `:331` — both fixed by 002/T039). All skip markers were removed (002/T004). **Constitution V is not met: no release until zero failures.**

All 64 tests added by feature 002 pass (`tests/unit/test_conventions_tilt_sky.py`, `test_findobj_002.py`, `test_injection.py`, `test_recovery.py`, `test_conftest_policy.py`, `tests/injection/test_recovery_fast.py`).

## Open failures (001 debt), grouped

Owner: user + next session. Target tasks are in `specs/001-galaxy-spec-pipeline/tasks.md` unless noted.

| Group | Failing tests | Likely cause | Target |
|---|---|---|---|
| Pipeline end-to-end | `tests/integration/test_pipeline_e2e.py` (8) | file discovery does not find the synthetic fixtures (`No FITS files found`), so nothing downstream runs (old Issues #21–28) | 001 T114 rework; then re-verify 002/T039 wiring end-to-end |
| PipelineRunner / CLI | `tests/test_integration.py` (5) | same discovery issue; `calibrate` is now dispatched correctly (2026-12-29) | 001 T053–T056 |
| Calibration | `tests/unit/test_calibration.py` (8) | `MasterBias.source_frames` missing; flat tests; cosmic-ray false-positive rate (~7% vs <1% expected) and iteration count growing (old Issues #1–8) | 001 T025–T027 |
| Extraction (001) | `tests/test_extraction.py` (4), `tests/unit/test_extraction.py` (4) | profile/sky/optimal/boxcar API mismatches (old Issues #11–14). **`tests/test_extraction.py`'s generator uses the forbidden axis convention (dispersion along columns) and an unseeded RNG**, so `TestSpatialProfile::test_profile_evaluation` passes or fails at random | rewrite generator to constitution IV + seed; 001 T041–T043, T109 |
| Wavelength | `tests/test_wavelength.py` (3), `tests/unit/test_wavelength.py` (2), `tests/unit/test_wavelength_dtw.py` (2) | arc-line detection and matching APIs; `apply_wavelength_to_spectrum` signature; DTW template-name defaults | 001 T032–T035 |
| Quality | `tests/unit/test_quality.py` (6) | validation/metrics/plots/grading API mismatches (old Issues #15–20) | 001 T045–T048 |

## 1D reduction (2026-12-29) — works end to end on `data_tests/`

`python -m src.cli data_tests --output-dir reduced_2025-02-01` writes one FITS table per object. Open items:

| Item | Status |
|---|---|
| Spectra are not flux calibrated | Deferred by the user; photometry will set the scale (001 spec, Out of Scope note). |
| Blueward of 5461 Å and redward of 8854 Å | Wavelengths are extrapolated (`wave_extrapolated` column), no arc or sky line constrains them; error may reach a few Å. |
| Strong OH residuals | Redward of ~7200 Å, worst at 8280–8350 and 8760–8840 Å. The noise model does not include them. |
| Amplifier step at column 1024 | Sky level differs by 5–10% across it after flat-fielding; the object at x ≈ 1015 lies on it and needs a visual check. |
| Slit identification | Needs several objects on the slit. Of 18 synthetic fields, 17 were recovered to <1 arcsec and one was correctly called ambiguous; no wrong field was accepted. Real data: one field only. |
| `src/extraction/deblend.py` | Python API only. Interpolated coadds have correlated pixels. Close neighbours share the wavelength solution of the nearest extracted trace. |
| `extraction.min_z = 15` | Tuned on these two frames only. |
| Line-only detections | Written to `*_candidates.ecsv` if traced, not extracted: on single frames most are sky residuals at the slit edges. |
| 002 injection harness and `load_real_frame` | Still use gain 1.4 / read noise 3.7 (`src/conventions.py`); synthetic tests are self-consistent, real-frame injection S/N is not until updated. |
| `tests/integration/test_pipeline_e2e.py` | Still cannot run (undefined fixture `test_dataset`, old result attributes); needs rewriting for the new products. |

## Feature 003 — open items and caveats

| Item | Status |
|---|---|
| Sky-line residuals | Spectra are noisier on sky lines than pyKOSMOS with wide local sky windows (1.2–1.7×; 003 report §4). Local sky at the object should be tried (003/T019). |
| Errors | 1.3–1.4× too small between sky lines on real frames (same report). |
| False candidates | 12–13 per frame beyond the extracted objects. By design; decide on the review page. |
| Joint search tuned and tested on the same two frames | Repeat on another night (003/T018). |
| Human truth | Marked for both frames (003/T017, `tests/fixtures/truth/`). It covers listed candidates only. |
| Only one set-up is tested | Red disperser, 2.0-low slit, 1×1 binning. The pipeline does not check the header, so another set-up could give wrong wavelengths without an error (004/T004). |
| CONFIRMED depends on what else is in the slit | With six sources of S/N_opt 60–250 injected, the five real objects keep CONFIRMED in 26 of 60 cases, against 10 of 10 without. They stay listed, so check the review page (004). |
| Defective columns 515, 560, 626, 698, 722, 736 | Give strong negative peaks beside false candidates. Flat-field correction there not checked (003/T020). |

## Feature 002 — open items and caveats

| Item | Status |
|---|---|
| **Real single-frame sensitivity limited by systematics** | On real `science.0025` the off-source scatter of the continuum collapse is 16–37× the noise model; a per-column slit-illumination term brings it to ~6.7×, and z is renormalised by that scale. Real single-frame detection limits are ~5–7× worse than synthetic until an illumination (twilight/sky) flat is part of 001 calibration. A−B differencing reduces the excess to ~2× (research 002 §11 F12–F13). |
| Straight traces in single frames | The per-column illumination term (`skysub.illum_columns`) absorbs continuum sources drifting < ~3 px end to end (partly up to ~6 px at S/N_opt 8). Since 2026-12-30 they are reported (`straight_candidates`, log warning) instead of lost, but not confirmed or extracted: one frame cannot separate them from column structure. A twilight/sky flat would remove the need for the term. |
| Human ground truth (002/T012) | **User action.** Needed to judge the 8 extra continuum detections on `science.0025` and to enable real-frame truth tests (T052). Provisional exclusion zone 880–980 is used meanwhile. |
| A/B reference dataset (Q-OPEN-3) | `science.0025/0028` share one pointing (not dithered). Real A/B tests use them only as a null pair. Please provide a dithered dataset. |
| Dither from data alone | Off by default (`ab.measure_without_prior: false`): dither must come from config or headers (spurious offsets on the real null pair). Header→pixel conversion of `ARCOFFX/Y` is not implemented yet; pass `dither_offset_px` or `header_dither_px`. |
| Benchmark D4 (002/T040) | Not run. Fast tier already shows pypeit mode at 0% for drifting traces at S/N 8 (bank 100%). Run `kosmos-reduce injection-test --grid full --detection-mode both` and record the outcome in research §3. |
| QA plot (T031), decisions log (T037), CLI `find-objects` (T041), runtime check (T038), viewer (US5) | Not implemented, except the viewer, which is the review page of feature 003. Full-frame runtime measured ad hoc: ~40–60 s single, ~65–80 s A/B (SC-007 target 60 s). |
| Fast injection tier | 55 s in pytest (S/N points of the success criteria only); the whole FAST_GRID via CLI takes ~140 s per detection mode. |
| `test_profile_evaluation` flakiness | See Extraction (001) row. |

## Rules (constitution VII)

- Never add skip/skipif/xfail/importorskip or comment out assertions. A failing test stays failing and is listed here.
- A test may be deleted only if it tests superseded behaviour, and the deleting task names the replacement test.
- Run the full suite before every commit.
