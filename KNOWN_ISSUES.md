# Known Issues — pyKOSMOS++

**Last updated**: 2026-12-31 · **Constitution**: v1.2.1 · **State**: 001 test debt closed; 004 and 007 implemented; held-out nights marked; 005 and 006 implemented, marks of the observer open

## Test status (honest, no skips)

| | Count |
|---|---|
| Tests | 382 |
| Passed | 382 |
| Failed or errors | **0** |
| **Skipped** | **0** (constitution VII; enforced by `tests/conftest.py`) |

The 35 failures and 6 errors listed here until 2026-12-31 (001 debt) are closed. Which test replaced which, and the errors in the code
that they had hidden, are in `specs/001-galaxy-spec-pipeline/tasks.md`, Phase 10. The tests of real frames need `data_tests/`, which is not in
the repository.

## 1D reduction (2026-12-29) — works end to end on `data_tests/`

`python -m src.cli data_tests --output-dir reduced_2025-02-01` writes one FITS table per object. Open items:

| Item | Status |
|---|---|
| Spectra are not flux calibrated | Deferred by the user; photometry will set the scale (001 spec, Out of Scope note). |
| Blueward of 5461 Å and redward of 8854 Å | Wavelengths are extrapolated (`wave_extrapolated` column), no arc or sky line constrains them; error may reach a few Å. |
| No order-blocking filter | None was used on the nights reduced so far. Light bluer than about 4500 Å can appear at twice its wavelength, so beyond about 7400 Å spectra of blue objects may be contaminated. Not measured; no warning in the products yet (005 US3). |
| Strong OH residuals | Redward of ~7200 Å, worst at 8280–8350 and 8760–8840 Å. The noise model does not include them. |
| Amplifier step at column 1024 | Sky level differs by 5–10% across it after flat-fielding; the object at x ≈ 1015 lies on it and needs a visual check. |
| Slit identification | Needs several objects on the slit: ambiguous on 7 of 8 held-out frames. There, angle and direction come from the header, checked on 7 frames of 3 fields. Of 18 synthetic fields, 17 were recovered to <1 arcsec and one was correctly called ambiguous; no wrong field was accepted. Real data: one field only. |
| `src/extraction/deblend.py` | Python API only. Interpolated coadds have correlated pixels. Close neighbours share the wavelength solution of the nearest extracted trace. |
| `extraction.min_z = 15` | Does not transfer: on held-out nights 6 of 20 automatic extractions were wrong (4 not real, 2 light of another object), and 26 of 38 real objects of one night were not extracted. Review before use (004 report §5). |
| Line-only detections | Written to `*_candidates.ecsv` if traced, not extracted: on single frames most are sky residuals at the slit edges. |
| 002 injection harness and `load_real_frame` | Still use gain 1.4 / read noise 3.7 (`src/conventions.py`); synthetic tests are self-consistent, real-frame injection S/N is not until updated. |
| Few bias frames | The noise of the master bias is not in the errors. They are 5% too small with 3 bias frames and 1% with 10 (synthetic night, 001/T203). |

## Feature 008 — open items and caveats

| Item | Status |
|---|---|
| Uncertain placements | Faint fields can match several places; the page says so. Colour and DESI help to decide, by eye only |
| Colours below S/N 5 per pixel | Scatter 0.2-0.5 mag, in the quoted errors. The constant of the centre slit rests on two objects |
| Weak bumps at the amplifier joint | Extracted in most blue frames near column 1016; flagged, not removed |
| Redshift of a DESI spectrum | Rounded to 0.001, as the viewer gives it |

## Feature 006 — experimental until 1.0

Observer, 2026-12-31: on real nights the stack pages show wrong sky images, no detections, and tracks that do not follow objects. One cause is
found and fixed (slit placement, 008). The rest is work for 1.0.

| Item | Status |
|---|---|
| Level of faint continua | Uncertain by about 5 e⁻ per row (column structure of the sky), not in the errors: 15% at S/N 20 per frame (006 report §2, 006/T015) |
| Frames at one position | Stacking adds little to the search; the pages say that defects are not separated |
| Held-out group | Counts and tuning come from one group (006/T014) |

## Feature 003 — open items and caveats

| Item | Status |
|---|---|
| Sky-line residuals | Spectra are noisier on sky lines than pyKOSMOS with wide local sky windows (1.2–1.7×; 003 report §4). Local sky at the object should be tried (003/T019). |
| Errors | 1.3–1.4× too small between sky lines on real frames (same report). |
| False candidates | 12–13 per frame beyond the extracted objects. By design; decide on the review page. |
| Joint search tuned and tested on the same two frames | Searched on two held-out nights: added sources are listed in 12 of 12 cases at S/N_opt 30, 9 of 12 at 20, 6 of 12 at 15 (004 report §4). |
| Human truth | Marked for both frames (003/T017, `tests/fixtures/truth/`). It covers listed candidates only. |
| CONFIRMED depends on what else is in the slit | With six sources of S/N_opt 60–250 injected, the five real objects keep CONFIRMED in 26 of 60 cases, against 10 of 10 without. They stay listed, so check the review page (004). |
| Defective columns 515, 560, 626, 698, 722, 736 | Give strong negative peaks beside false candidates. Flat-field correction there not checked (003/T020). |

## Feature 005 — open items and caveats

| Item | Status |
|---|---|
| Second-order light | No order-blocking filter was used. Red spectra carry `ORDER2`; the size of the effect is not measured. |
| Red centre slit | One night on sky, so nothing could be held out. |
| Blue sky lines | 5–7 lines, none below 5461 Å except Hg 4358: the correction is a constant. Balmer lines of stars suggest errors up to 1.5 Å near 4340 Å (005 report §3). |
| Bright sky lines at 2×2 | Residuals 1.3–1.4 times the noise. |
| No human marks | Pages of all 20 frames wait for the observer (005/T019). |

## Feature 007 — open items and caveats

| Item | Status |
|---|---|
| Two objects that are one peak in the image | Never listed (0 of 20 at 12 columns and FWHM 2.7″). Click the second one on the page. |
| Flux of faint companions | On a real frame 4–11% too low at S/N_opt 60, mostly 15–30% too low at 10–20 (007 report §2). Cause not found. |
| Pairs beside the amplifier joint (column 1024) | Bumps occur there without sky light, and light is exchanged between the two spectra near 7600–8000 Å. Flag `amplifier_joint`. |
| Order of work | Code came before plan, upstream check and real-frame injection (007 research, first paragraph). |

## Feature 004 — open items and caveats

| Item | Status |
|---|---|
| Warm detector | At CCDTEMP near 190 K (2025-08-19; also the calibrations of 2025-06 and 2025-07) the dark signal is 2100–2600 ADU in 900 s, against about 115 ADU in 1800 s at 165 K. Its fixed pattern hides faint sources. The frame is marked `WARMDET`; dark frames of the same length are needed to recover it. |
| `defective_column` on real sources | One real source in the tuning night sits on a 3.5% defect and carries the flag. The flag never removes a candidate. |
| Bright stars | Found: 96% of simulated saturated stars, 0 of 1920 normal stars and galaxies. Weakest case: long bleed trails in poor seeing (FWHM 1.7″), 86%. Trails longer than 30″ or stars within 16″ of the image edge can be missed. |
| Real marks on recurring columns | 11 of 43 real marks on the held-out nights lie on columns that also show candidates on unrelated fields. Unsettled (004 report §5). |
| Crowded slit, scattered starlight | Broad light beside a bright star can still be extracted (750/757 on 2025-02-01). It carries `bright_star`; mark it not real. |

## Feature 002 — open items and caveats

| Item | Status |
|---|---|
| **Real single-frame sensitivity limited by systematics** | On real `science.0025` the off-source scatter of the continuum collapse is 16–37× the noise model; a per-column slit-illumination term brings it to ~6.7×, and z is renormalised by that scale. Real single-frame detection limits are ~5–7× worse than synthetic until an illumination (twilight/sky) flat is part of 001 calibration. A−B differencing reduces the excess to ~2× (research 002 §11 F12–F13). |
| Straight traces in single frames | The per-column illumination term (`skysub.illum_columns`) absorbs continuum sources drifting < ~3 px end to end (partly up to ~6 px at S/N_opt 8). Since 2026-12-30 they are reported (`straight_candidates`, log warning) instead of lost, but not confirmed or extracted: one frame cannot separate them from column structure. A twilight/sky flat would remove the need for the term. |
| Human ground truth (002/T012) | **User action.** Needed to judge the 8 extra continuum detections on `science.0025` and to enable real-frame truth tests (T052). Provisional exclusion zone 880–980 is used meanwhile. |
| A/B reference dataset (Q-OPEN-3) | Found: on 2025-02-01 `science.0012/0031` are offset by 44 columns (11.4″) from `science.0025/0028`, as logged. A−B subtraction has not been tried on them. |
| Dither from data alone | Off by default (`ab.measure_without_prior: false`): dither must come from config or headers (spurious offsets on the real null pair). Header→pixel conversion of `ARCOFFX/Y` is not implemented yet; pass `dither_offset_px` or `header_dither_px`. |
| Benchmark D4 (002/T040) | Not run. Fast tier already shows pypeit mode at 0% for drifting traces at S/N 8 (bank 100%). Run `kosmos-reduce injection-test --grid full --detection-mode both` and record the outcome in research §3. |
| QA plot (T031), decisions log (T037), CLI `find-objects` (T041), runtime check (T038), viewer (US5) | Not implemented, except the viewer, which is the review page of feature 003. Full-frame runtime measured ad hoc: ~40–60 s single, ~65–80 s A/B (SC-007 target 60 s). |
| Fast injection tier | 55 s in pytest (S/N points of the success criteria only); the whole FAST_GRID via CLI takes ~140 s per detection mode. |
| `test_profile_evaluation` flakiness | See Extraction (001) row. |

## Rules (constitution VII)

- Never add skip/skipif/xfail/importorskip or comment out assertions. A failing test stays failing and is listed here.
- A test may be deleted only if it tests superseded behaviour, and the deleting task names the replacement test.
- Run the full suite before every commit.
