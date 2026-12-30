# Phase 0: Research — Faint Trace Detection (002)

**Feature**: 002-faint-trace-detection | **Date**: 2026-12-29 | **Constitution**: v1.2.0
**Inputs**: 001 research.md §1–§2 (superseded here), proposals in `specs/002-faint-trace-detection/proposals/` (A: PypeIt-aligned, B: matched filter, C: prior-driven), PypeIt 3.0 documentation, pyKOSMOS 0.3.8 source, measurements on `data_tests/`.

---

## 0. Upstream Check (constitution II gate)

**Checked on**: 2026-12-29. **Versions read**: PypeIt release notes 2.0.0 → 3.0.1 (https://pypeit.readthedocs.io/en/stable/whatsnew.html), PypeIt stable docs (object finding, A-B differencing, parameter reference), pyKOSMOS 0.3.8.1 source (`pykosmos.trace`), specreduce 1.4.1 (installed).

| Upstream change | Relevance to 002 | Adopted as |
|---|---|---|
| PypeIt 2.0: `find_maxdev`→`trace_maxdev`, `find_extrap_npoly`→`trace_extrap_npoly` | parameter vocabulary | config names (contracts/findobj-config.yaml) |
| PypeIt 2.0: new `trace_maxshift` (default 1.0 px), `trace_min_max` | trace following for curved traces / limited spectral range | FR-010 |
| PypeIt 2.0: per-object trace QA plot `<objname>_<det>_<slit>_obj_trace.png` | QA | FR-014 |
| PypeIt 3.0: PCA `svd_solver='full'`; sky fits pinned to one BLAS thread | run-to-run determinism | constitution II, FR-015, SC-006 |
| PypeIt 3.0: slit edges traceable from standard-star / pinhole trace | reference traces as a first-class input | FR-010 crutch hierarchy |
| PypeIt 3.0: manually identified objects used for 2D-coadd offsets | manual objects are first-class | US4, FR-011 |
| PypeIt 3.0: manual spatial-flexure `shift` override (blank = auto, number incl. 0 = override) | override semantics | same semantics for `dither_offset_px` (null = measure) |
| PypeIt 3.0: `force_center_obj` (echelle only) | not applicable to long slit; `manual` covers it | not adopted |
| PypeIt 3.0: `moment1d()` no longer truncates wide apertures | extraction (001) | noted for 001 |
| PypeIt 3.0: MMIRS A−B nod background subtraction | confirms A−B as standard mode | FR-002 |
| PypeIt 3.0: empirical spatial profiles from flats for optimal extraction (Binospec IFU) | extraction (001) | noted for 001 |
| pyKOSMOS 0.3.8: `pk.trace` is a deprecated wrapper of `specreduce.tracing.FitTrace` (bins along wavelength, Gaussian peak per bin, `Spline1D`; KOSMOS needs `Waxis=0, Saxis=1`, i.e. transpose) | KOSMOS axis convention; baseline tracer | constitution IV; benchmark baseline |
| KOSMOS is not a PypeIt-supported spectrograph (no entry through 3.0.1) | PypeIt cannot be called directly on KOSMOS frames | reimplement on scipy; PypeIt = reference only |

**PypeIt 3.0 parameter defaults used as reference** (from the stable parameter reference): `snr_thresh=10.0`, `find_fwhm=5.0`, `find_trim_edge=[5,5]`, `find_numiterfit=9`, `maxnumber_sci=10`, `maxnumber_std=5`, `trace_npoly=5` (Legendre), `trace_maxdev=2.0`, `trace_maxshift=1.0`, `use_std_trace=True`, `skip_second_find=False`, `skip_final_global=False` (True recommended for difference imaging), `skip_skysub=False`, `find_negative=None` (auto-True when background frames are science frames), `bspline_spacing=0.6`, `sky_sigrej=3.0`, `local_maskwidth=4.0` (FWHM units), `max_mask_frac=0.8`, `no_poly=False`, `mask_by_boxcar=False`, `boxcar_radius=1.5″`, `sn_gauss=4.0`.

---

## 1. Measured KOSMOS facts (2025-02-01 data in `data_tests/`)

| Fact | Measurement | Consequence |
|---|---|---|
| Frame shape | 4096 rows × 2148 cols | rows = spectral |
| Wavelength direction | arcs match pyKOSMOS `NeRed2.0-low` template at lag 0 unflipped (corr 0.36 vs 0.24 flipped, 3/3 arcs); sky lines 5577/5890/6300/6364/6864/7341 Å at predicted rows; 6364/6300 ≈ ⅓ | λ decreases with row: row 0 ≈ 9030 Å, row 4095 ≈ 4950 Å, −1.03 Å/px |
| Illuminated slit | flat > 50% of p95: columns 446–1682 (1237 px ≈ 5.3′) | lensed arcs (10–30 px) are 1–3% of the slit |
| Sky-line curvature | 5577: 17.5 rows p2p across slit; 6300: 13.5; 7341: 10.0 (parabolic smile, minimum near slit centre) | row-parallel sky models fail; tilt model required in single-frame mode |
| Header dither keywords | `ARCOFFX/Y`, `BOREOFFX/Y` present; `NODPOS` absent | pair by offsets or explicit config |
| `science.0025` vs `.0028` | identical `ARCOFFX/Y` (0.0023308, 0.0023833), 35 min apart, TELROT differs | NOT an A/B pair; usable as an (A−A′) null pair for real-noise false-positive tests |
| Sources in `science.0025` | two continuum sources ≈30 px apart near columns 910–950, drifting several px along rows (Proposal C quick look; NOT yet human-confirmed) | provisional; human truth required (task T012) |

---

## 2. What PypeIt 3.0 does, and our order of operations

**PypeIt 3.0 multislit object finding** (`FindObjects.run()` → `objs_in_slit()`):

1. Global sky subtraction with **no** objects masked (or user `user_regions`).
2. **First object-finding pass** on the sky-subtracted frame: rectify; sigma-clip along the spectral direction (rejects cosmic rays, may also clip bright emission lines); collapse along the spectral direction (optionally only rows in `find_min_max`); compute the formal S/N of the collapsed profile from the noise model; smooth with a Gaussian of `find_fwhm`; peaks above `snr_thresh` (default 10); drop peaks within `find_trim_edge`; keep the `maxnumber_sci` highest.
3. Build an object mask from detections (width from each object's measured FWHM).
4. **Second global sky subtraction** with objects masked.
5. **Second object-finding pass** (skipped if `skip_second_find`).
6. Final global sky with an updated noise model (skipped if `skip_final_global`; recommended True for difference imaging, where sky *residuals* are fit).
7. Traces: iterative centroid fitting (`find_numiterfit`, `trace_npoly`, `trace_maxdev`, `trace_maxshift`, `trace_min_max`); faint objects use the standard-star trace as a crutch (`use_std_trace=True`, `std_spec1d`).
8. A−B mode (`comb_id`/`bkg_id`): the background frame is subtracted at image level; negative traces are searched (`find_negative` auto) and modelled but only extracted with `return_negative`; `maxnumber` counts positive and negative traces separately.
9. Extraction stage (not 002): local sky + optimal extraction (`local_maskwidth`, `sn_gauss`, `model_full_slit`, ...).

**Decision D1 — order of operations.** Adopt the user's sequence, which is PypeIt's sequence generalised to iterate until stable:

```
S0  assemble input: single frame, or D = A − B (V = V_A + V_B, mask = OR)
S1  preliminary sky model, no object mask      (single: full sky; A/B: residual sky)
S2  preliminary detection  (continuum + line channels; negatives in A/B)
S3  object mask from candidates (half-width = local_maskwidth · FWHM / 2, min 6 px)
S4  sky model with objects masked
S5  final detection on the new residual
    repeat S3–S5 until the candidate set is stable (positions within 0.5 px,
    same membership) or max_find_iter (default 3) passes
S6  confirmation (single: passes threshold after its own masked sky refit;
    A/B: positive + negative counterpart at the dither offset)
S7  trace fitting (direct, or crutch shape + offset)
S8  (single mode, skip_final_global=False) final sky with model-based variance
```

**Deviation from PypeIt (documented per constitution II)**: PypeIt runs exactly two passes; we iterate to convergence with `max_find_iter=3` default (two passes + one confirmation pass). `skip_second_find=True` reproduces PypeIt's quick-look single pass.

---

## 3. Detection statistic — harmonising Proposals A and B

**Challenge**: Proposal A (PypeIt-style smoothed S/N with one `find_fwhm`, `snr_thresh`) and Proposal B (inverse-variance matched-filter bank with drift search and calibrated thresholds) compete. The user asked to harmonise or test them independently without making the spec confusing.

**Observation**: both collapse a sky-subtracted residual along the spectral axis and correlate with a Gaussian. A is the single-width, zero-drift, unweighted-smoothing special case of B. They differ only in (i) the normalisation of the smoothed profile, (ii) number of widths, (iii) drift search, (iv) threshold calibration.

**Decision D2 — one module, two configurations.** `detection_mode: pypeit | bank` in `findobj`. Both share the collapse code and all of S0–S8.

Notation: residual R = D − M (M = sky model), variance V, weights w = 1/V (0 where masked or where |R|/√V > `clip_sigma`, default 5 — the PypeIt sigma-clip analogue; this also removes bright emission lines from the continuum channel, which the line channel handles). Spectral blocks b = 1..B (`n_spec_blocks`, default 16, rows restricted to `find_min_max`).

Per block and column x:
 N_b(x) = Σ_y w R,  W_b(x) = Σ_y w.

- **`pypeit` mode (baseline, Proposal A)**: one block (B=1); s(x) = N(x)/√W(x) is the formal S/N of the inverse-variance collapse; smoothed ŝ = G_find_fwhm ⋆ s (unit-sum kernel); detect peaks ŝ ≥ `snr_thresh`. This mirrors `objs_in_slit` closely enough to serve as the PypeIt baseline.
- **`bank` mode (Proposal B)**: for Gaussian profile P_σ (widths from `find_fwhm` list), F_b(x0) = (P_σ ⋆ N_b)(x0), G_b(x0) = (P_σ² ⋆ W_b)(x0). Along a straight drift track x_b = x0 + s·(y_b − y_ref)/n_rows, the matched-filter significance is

  **Z(x0, σ, s) = Σ_b F_b(x_b) / √( Σ_b G_b(x_b) )**

  which equals the optimal S/N for a source of constant amplitude in each block. For a source matched in width and drift, E[Z] ≈ S/N_opt of the source after masking. Width bank default FWHM = [3, 5, 8, 12, 20] px (adjacent ratio ≤ 1.67 → ≤ 6% S/N loss at worst); drift grid from −`max_drift` to +`max_drift` (default 20 px end-to-end) in steps of min(FWHM)/2.
- **Renormalisation (both modes, `z_renormalize: true`)**: for each width, scale = 1.4826·MAD of the zero-drift profile over columns farther than 3·FWHM from candidates and inside the trimmed slit; z ← z/scale. Scale recorded; flag if > 1.5 (correlated noise, bad sky model). In bank mode the narrowest width's scale is applied to all widths and only when it exceeds `z_renorm_min` = 1.1 (injection tests: unconditional renormalisation cost ~3% of S/N from MAD noise; pypeit mode always rescales because its smoothed S/N is not unit-variance).
- **High-pass (both modes)**: before matched filtering, subtract a running median along x of the collapsed mean profile with window `highpass_window` (default 301 px; 151 px cost 3–5% of S/N in injection tests), removing residual sky gradients along the slit (the v0.2.1 failure mode). Sources ≤ 30% of slit are protected by masking candidates from the running median in passes ≥ 2.

**Cost**: bank mode with 16 blocks × 5 widths × ~27 drifts over 1237 columns is ~3×10⁶ cheap operations after the collapse (one pass over the 5×10⁶-pixel frame). The 001 rejection of matched filtering as "computationally expensive" does not hold.

**Decision D3 — thresholds.** `snr_thresh` is in z units in both modes. Provisional defaults: bank `snr_thresh=5.0`, pypeit-mode `snr_thresh=5.0` for the benchmark (PypeIt's own default 10 is reported alongside). `candidate_thresh=3.5` defines sub-threshold candidates (kept for A/B pairing and the viewer, never CONFIRMED on their own). Look-elsewhere: ~10⁴ effective trials per frame in bank mode gives a Gaussian false-alarm probability ≈ 3×10⁻³ per frame at z=5; the injection harness measures the actual rate (SC-004).

**Decision D4 — the benchmark chooses the default.** Task T040 runs the full injection grid for `pypeit` and `bank` modes (and the pyKOSMOS/specreduce `FitTrace` peak finder as an external baseline) and records completeness and false positives per frame. The default becomes the mode that meets SC-001..SC-004 with fewer false positives; ties go to `pypeit` (simpler, constitution simplicity principle). Until T040, the default is `bank`. The result is written into this section as "D4 outcome" with the report path.

This keeps one user story (US2) and one FR set; A vs B is a config switch, measured by US1.

---

## 4. Emission-line channel (user test case 2)

**Challenge**: a line blob covers ~1% of rows; collapsing all rows dilutes it by ~10×, and the continuum channel's sigma-clip removes it. The trace of a line-only object is defined only by the blob.

**Options**: (a) PypeIt `find_min_max` — user restricts rows by hand; (b) sliding row windows with the continuum statistic (Proposal A); (c) 2D matched filter over (spatial σx × spectral σy) (Proposal B).

**Decision D5 — 2D matched filter on the residual.** z(x, y) = (K ⋆ R/V) / √(K² ⋆ 1/V) with separable Gaussian K (σx from widths [3, 5, 8, 12] px FWHM, σy from `line_fwhm_spec` [2, 4, 8, 15] rows FWHM), computed with `scipy.ndimage.gaussian_filter1d` (K² of a Gaussian is a Gaussian with σ/√2, constants tracked analytically). Before filtering, a running median along x (window `highpass_window`) is subtracted from each row of R, which removes row-constant sky-line residuals while leaving compact blobs intact. Local maxima above `line_snr_thresh` (default 6.0; ~10⁶ trials per frame) become line candidates with a row window [y0 − 2σy, y0 + 2σy]. Vetoes: masked-pixel fraction > 50% in the kernel core; single-pixel dominance (one pixel contributes > 50% of the numerator → cosmic ray); best σx at the smallest width with z dropping > 50% when the peak pixel is excluded. Option (a) remains available via `find_min_max` for the continuum channel.

**Rationale**: (c) is the optimal linear detector for a compact blob, is a few seconds on a full frame, and handles lines on curved sky lines because the sky model removes the smile first.

---

## 5. Trace fitting and crutches — and the Proposal C drift question

**What pyKOSMOS does**: `pk.trace(img, nbins=20, guess, window, Waxis=0, Saxis=1)` transposes KOSMOS frames and calls `specreduce.tracing.FitTrace(bins=nbins, peak_method='gaussian', trace_model=Spline1D())`: Gaussian peak in each wavelength bin, then a cubic spline. It traces one object, with `guess`/`window` for faint ones. No reference-trace crutch and no differential-refraction model. The user's notebook used `nbins=55`.

**What PypeIt does**: centroid iteration with Legendre `trace_npoly=5`, rejection `trace_maxdev`, `trace_maxshift`; faint objects use the standard-star trace shape (`use_std_trace=True`), shifted to the object position. No DAR slope term.

**Proposal C** added a DAR slope γ when the reference trace comes from another frame. Estimated effect: differential refraction between 5000 and 9000 Å at airmass 1.1–1.5 changes by ≲0.4″ between standard and science, ≲1.4 px along the slit (only the component along the slit PA matters), versus target FWHM 3–8 px. **Decision D6**: the slope term is overkill for 002 and is not in either reference pipeline. Crutch = reference shape + fitted offset only. A residual-slope diagnostic (linear fit of block-centroid residuals vs row) is reported in QA, so if DAR ever matters it is visible.

**Trace algorithm (FR-010)**: number of trace blocks n = clip(⌊(Z/3)²⌋, 4, 64) so each block has z ≈ 3; per block, the matched-filter peak within ±max(2σ, 3 px) of the predicted track position, refined to 0.25 px by parabolic interpolation, with uncertainty from the peak curvature; Legendre fit of order min(`trace_npoly`, max(1, n_good // 4)) with weighted iterative rejection at `trace_maxdev`, `find_numiterfit` re-centring iterations each limited to `trace_maxshift`. Direct trace accepted if n_good ≥ 4, reduced χ² ≤ 4 and the trace stays inside the slit; otherwise crutch: (1) standard-star trace file (`use_std_trace`, `std_trace_file`), (2) brightest direct-traced CONFIRMED source in the same frame, (3) slit-parallel. Offset fitted by maximising Z along the shifted reference track.

---

## 6. Sky model and tilt

**Decision D7 — tilt model + b-spline global sky (PypeIt-style), simplified.**

- **TiltModel**: from the arc (fallback: science-frame sky lines): ≥ 15 isolated lines from a central-column extraction; row centroids in 20-px column bins across the slit; Δrow(x, y) relative to the slit-centre column fitted with a 2D Legendre (`tilt_order_spat=3`, `tilt_order_spec=2`) and 3σ rejection. Validation: synthetic smile recovered to < 0.3 rows; per-point RMS on real arc/sky lines 0.4–0.5 rows (flag above 0.6). For sky subtraction the tilt is fitted from the science frame's own sky lines (arc as fallback) because arc and sky tilts differ by ~0.5 rows (flexure; §11 F9).
- **Sky (single frame)**: spectral coordinate t = y − Δrow(x, y). Model M(x, y) = S(t)·(1 + p(x)) + q(x, y): S = cubic least-squares b-spline in t with knots every `bspline_spacing` rows (KOSMOS default 0.3, PypeIt default 0.6 — documented deviation: the 2″ wide-slit sky lines are flat-topped with steep edges, and in injection tests 0.6 left sky-line residuals that produced false line blobs while 0.3 matched the true-sky result; the smile gives sub-row sampling), p = slit-illumination polynomial of order `sky_spatial_order` (default 2; `no_poly` disables), q = additive low-order polynomial in x per 256-row superblock interpolated in y. Weighted by 1/V, `sky_niter=3` alternations with rejection at `sky_sigrej`. Objects masked from S3 onward.
- **Sky (A/B)**: same machinery on D to remove residual sky (time-variable sky lines follow the same tilt). `skip_final_global=True` by default.
- **Variance update (S8)**: V ← max(M, 0) + RN² (+ source term from the residual smoothed) when `skip_final_global=False`, removing Poisson-noise bias from data-based variance. Requires frames in electrons.
- Sources ≤ 30% of slit (user) → spatial order 2 cannot absorb them.

---

## 7. A/B confirmation

**Decision D8.** In D = A − B, a source appears positive at x (A position) and negative at x + Δ. The dither Δ is taken from config `dither_offset_px` (null = measure), else measured from D by maximising c(Δ) = Σ_x max(Z(x), 0)·max(−Z(x + Δ), 0) over |Δ| in [`min_dither`, `max_dither`] (needs one source with z ≳ 7 in each image), else predicted from header offset differences (sign checked against data when possible). Confirmation: positive candidate with z₊ ≥ `candidate_thresh`, negative counterpart with z₋ ≥ `candidate_thresh` at x + Δ ± max(2 px, 0.5·FWHM) (same rows for line blobs), and z_pair = (z₊ + z₋)/√2 ≥ threshold (`snr_thresh` or `line_snr_thresh`). The pair gains √2 in sensitivity and rejects cosmic rays and detector artefacts that do not repeat at the dither offset. Both traces are returned (negative flagged, PypeIt `return_negative` semantics downstream).

---

## 8. Injection-recovery design (constitution V)

**Decision D9.**

- **Sources**: `continuum` — Gaussian spatial profile (FWHM 3–20 px), smooth spectrum (flat or power-law slope), trace x(y) = x0 + drift·u + curv·u², u = (y − 2048)/2048; `line_blob` — 2D Gaussian (spatial FWHM 3–12 px, spectral FWHM 2–15 rows) at row y_line on the same kind of trace, plus optional continuum with S/N_opt ≤ 2.
- **Strength**: amplitude solved (Brent) so that S/N_opt = √(Σ s²/V) equals the target, with V = sky + RN² + s in the exposure where the source is positive.
- **Synthetic frames**: 4096 × 2148 (full tier) or 1024 × 700 crops (fast tier) obeying the conventions; sky = real KOSMOS sky spectrum extracted from `science.0025` source-free columns (stored as a fixture), warped by a parabolic smile (8 rows edge-to-centre) and a slit illumination profile, Poisson + read noise 3.7 e⁻; A/B exposures have independent noise and sky-line intensity variations (default 3% rms per line group).
- **Real frames**: bias-subtracted (overscan median) × gain 1.4 → e⁻; sources injected at columns outside exclusion zones (human truth file; provisional zone 880–980 until T012). Real null pair: `science.0025 − science.0028` (same pointing).
- **Matching**: CONFIRMED candidate within max(2 px, 0.5·FWHM) of the injected x at the reference row (and max(3 rows, spectral FWHM) of y_line for blobs). Unmatched CONFIRMED candidates on blank inputs = false positives.
- **Metrics**: completeness per cell with Wilson 68% interval; false positives per frame; position bias and scatter; trace RMS (over rows inside `trace_min_max`).
- **Tiers**: fast (pytest, ≤ 120 s): 2 classes × 2 modes × S/N {5, 8, 15}, 2 crop frames × 3 sources per cell; full (CLI `kosmos-reduce injection-test --grid full`): S/N {3, 4, 5, 6, 8, 10, 15, 20, 30} × widths × drifts × modes × classes × 50 injections, report committed under `reports/injection/`.

---

## 9. v0.2.1 failure analysis (regression input for SC-009)

Synthetic test (2026-12-20): 2000 × 300 frame, sky 100 e⁻/px with 0.05% per-px gradient, tilted Gaussian trace (σ = 2.5 px, 20 px drift), peak 0.3–10 e⁻/px (integrated S/N ≈ 3–110). `detect_traces_cross_correlation` returned one "trace" at x ≈ 289 (sky-gradient edge) with SNR ≈ 9.8 (≈ sky/σ_pix) for every source strength; the true trace at x ≈ 150 was never found. Causes: no sky subtraction before collapse; per-pixel noise used for a collapsed profile; gradient mask discarding ~90% of pixels; full-frame collapse smearing the tilt; per-row centroiding including sky. Each cause is addressed by D1–D7.

---

## 10. Alternatives rejected or deferred

| Alternative | Source | Status | Reason |
|---|---|---|---|
| Keep cross-correlation with emission-line masking | 001 §1 | rejected | fails v0.2.1 regression; masks line-only targets |
| Wrap PypeIt at runtime | A | rejected | no KOSMOS spectrograph class; PypeIt containers (tilts, slits) needed |
| PypeIt as validation oracle | A | deferred | separate conda env; optional benchmark |
| FAP calibration from null frames with trials correction | B | deferred (P2 option) | z renormalisation + measured false positives suffice for MVP; real null pair available for later |
| Exponential/Sérsic profile bank | B | deferred | lensed arcs are compact (user) |
| DAR slope for crutch traces | C | rejected | D6; not in pyKOSMOS or PypeIt; ≲1.4 px |
| Multi-exposure 2D coadd before detection | C | deferred → feature 003 | needs spatial-flexure registration; A/B pairing covers the main case |
| Header-based absolute position prior | C | deferred | no boresight column calibration; `NODPOS` absent |
| Decision log `decisions.yaml` for manual actions | C | adopted (US4) | constitution III |

## Decision log

| ID | Decision | Section |
|---|---|---|
| D1 | prelim find → sky (masked) → iterative final find → confirm → trace | §2 |
| D2 | one detection module, `detection_mode: pypeit | bank` | §3 |
| D3 | thresholds in z; `snr_thresh=5`, `candidate_thresh=3.5` | §3 |
| D4 | default mode chosen by injection benchmark (T040); provisional `bank` | §3 |
| D5 | 2D matched-filter line channel with vetoes | §4 |
| D6 | crutch = shape + offset; no DAR slope | §5 |
| D7 | tilt model + b-spline sky × illumination + additive low-order term | §6 |
| D8 | A/B confirmation by negative counterpart at measured dither | §7 |
| D9 | injection design, S/N_opt, two tiers, real-frame injection | §8 |

---

## 11. Implementation findings (2026-12-29, recorded during /implement)

Measured with the injection harness (`src/validation/`) and on real frames `data_tests/science/science.0025/0028`. Each finding changed a default; the contract (contracts/findobj-config.yaml) carries the new values.

| # | Finding | Evidence | Change |
|---|---|---|---|
| F1 | `make_lsq_spline` too slow for 5×10⁶ sky pixels | 20 s for 6×10⁵ points | sparse design matrix + banded normal equations: 1.8 s for 5×10⁶ |
| F2 | Tilt model is required | synthetic sky residual χ std 1.00 with tilt vs 3.5–7.7 without; at bright lines 1.04–1.19 vs 16–29 | confirms D7 |
| F3 | `bspline_spacing` 0.6 leaves residuals on flat-topped wide-slit sky lines | false line blobs at 5577/6300 Å with 0.6; none with 0.3 (= true-sky result) | KOSMOS default 0.3 (deviation from PypeIt 0.6) |
| F4 | z renormalisation noise | MAD of a 600-px profile has ±15% noise for wide kernels; unconditional renormalisation cost ~3% S/N | narrowest-width scale applied to all widths, only when > `z_renorm_min` = 1.1 (bank) |
| F5 | High-pass edge artefact | constant edge padding produced z ≈ 3–4 structure at slit edges, inflating the scale to 1.5 and dropping S/N-8 completeness to 50% | running median over in-slit columns with mirrored edges; window 301 px (151 px cost 3–5% S/N) |
| F6 | Bright line blobs absorbed by the continuum channel in A/B | 50% completeness at line S/N 15 | line candidates on continuum tracks kept and flagged `on_continuum` (no duplicate trace) |
| F7 | Cosmic rays of 2–3 px passed a single-pixel veto | unmasked CRs became line candidates | veto on the 3 brightest pixels' share of the numerator (> 0.6) |
| F8 | Detection efficiency | z/S/N_opt = 0.94 (statistic alone), 0.93 in the loop | — |
| F9 | Real sky lines vs arc tilt | arc- and sky-derived tilt differ by ~0.5 rows (arc→science flexure); with the arc tilt, false line blobs at z ≈ 100 on red OH lines | pipeline fits the tilt from the science sky lines, arc as fallback (`fit_tilt_model_with_fallback`) |
| F10 | Slit-extended sky-line residuals | row-constant removal insufficient on real data | running median along the slit (61 px on 4-px bins) before the blob search (`line_bg_window`) |
| F11 | Systematic sky-line residuals in single frames | real frame: z ≈ 15 false blobs on 5577 Å near the slit edge | detection variance + (σ_t ∂Sky/∂row)², σ_t = tilt RMS (`sky_sys_rows`), single mode only |
| F12 | **Single-frame systematics dominate on real KOSMOS data** | off-source z scatter of the continuum collapse: 16–37× the noise model (raw), 37–100× with a crude pixel flat; slit-illumination function has ~2.8% rms column-scale structure | per-column multiplicative illumination term in the sky model (`illum_columns`, weights S²/V, objects masked): scatter 37× → 6.7×. Remaining excess is additive column structure, indistinguishable from faint continuum in one frame. Real single-frame sensitivity is therefore ~5–7× worse than synthetic until an illumination/sky flat is part of 001 calibration |
| F13 | **A−B removes the single-frame systematics** | real A−B (0025−0028): scatter 2.0–2.2× and flat across widths (vs 16–37× single); residual factor ≈ 2 consistent with source variability between exposures (0028 has ~half the S/N) | A/B is the most sensitive mode on real data; dithered observations are strongly preferred |
| F14 | Dither from data alone is unsafe | same-pointing pair gave spurious "dithers" of 98.5 px (one coincidental pair of different variable sources) and 298 px (≥2 noise pairs) | dither must come from config or headers; data only refine (±5 px); `measure_without_prior: false` |

| F15 | Gain and read noise were wrong | photon transfer on flat.0026/0029: 0.60 e⁻/ADU below 70 kADU (config had 1.4); bias pairs: 10.5 ADU = 6.3 e⁻ (config had 3.7); ADC is 18-bit | config updated. z values above from real frames (F12–F14 and the text below) predate this and are too high |
| F16 | An additive pedestal must be removed before flat-fielding | 100–150 ADU outside the slit in 1800 s; sky-vs-flat column structure has slope 0.3–0.6 with it, 0.8–1.2 without | `src/calibration/detector.py`; this is why a crude pixel flat made F12 worse |
| F17 | The quartz lamp and the sky illuminate the slit differently | sky up to 50% too bright at the left slit edge after full flat-fielding | flat used only for structure narrower than 101 columns |
| F18 | Flats are saturated redward of ~7500 Å (rows < ~1500) | 35% of the slit area above 235 kADU | no pixel-level flat there; shorter flats needed |
| F19 | The 20-px kernel merges sources 26 px apart | `science.0025` lost x ≈ 944 | `find_fwhm` = [3, 5, 8, 12]; fast injection tier still passes |
| F20 | Arc and sky wavelength scales differ smoothly | −2.5 to +1.2 Å over 5460–8920 Å, same in both frames; leave-one-out error 1.3 Å with a constant shift, 0.17 Å with a quadratic | `src/wavelength/arc.py: correct_to_sky` |
| F21 | Column-parallel sources are absorbed by the per-column illumination term (F12) | single frame, FWHM 5: S/N_opt 30 not detected at zero drift. Upstream has no such term (PypeIt `global_skysub`: b-spline × low-order polynomial, illumination from flats; specreduce `Background`: windows beside the trace) | second search with the term put back; new detections flagged `straight_trace`, never confirmed. 162/162 injections (drift 0–6 px, S/N_opt 8–30) confirmed or flagged, 0 on 8 blank frames; `science.0025/0028` spectra unchanged |
| F22 | Rejected fixes for F21 | (a) no term: z of the brightest real source 114 → 30, most others lose confirmation; (b) factor from sky-line contrast only, additive Legendre series projected out: drifting sources at S/N_opt 8 fall from 10/12 to 0/12, because noise in the factor is multiplied by the sky | term kept |

**Fast tier (bank mode, synthetic, 2026-12-29)**: continuum S/N_opt 8 → 100% single and A/B; line blob S/N_opt 10 → 100% single, 83–100% A/B; negative counterpart found for 100% of A/B recoveries; 0 false positives on blank frames; pypeit mode 0% at S/N 8 on drifting (16 px) traces (smearing by the single full-frame collapse — input to D4).

**Real frame `science.0025` (single, provisional, no human truth yet)**: the two known continuum sources are confirmed (x ≈ 917, z ≈ 49; x ≈ 944, z ≈ 32) with direct traces drifting 910.7 → 922.8 and 937.8 → 949.8 px over the detector (RMS 0.05–0.4 px). Eight further continuum candidates (x ≈ 720, 735, 879, 1015, 1294, 1363, 1472, 1567) are CONFIRMED at z 12–21 after renormalisation; whether they are field sources or residual systematics requires the human truth file (T012).
