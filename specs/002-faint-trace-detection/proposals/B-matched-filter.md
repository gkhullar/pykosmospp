# Proposal B — Statistically Calibrated Matched-Filter Trace Detection

**Lens**: detection theory. **Status**: draft for comparison against A (PypeIt-aligned classical loop) and C (prior-driven / multi-exposure / human-in-the-loop).
**Supersedes (if chosen)**: research.md §1 decision, FR-005 detection clause, SC-002 wording, tasks T063, T064, T065, T065b.

---

## 1. Pitch

Treat "is there a trace at spatial position x with width w?" as a hypothesis test. After a sky model is removed, the pipeline collapses the residual frame in wavelength blocks using inverse-variance weights. It then applies a bank of compensated spatial templates, from point source to extended LSB, and normalises the result into a Z-score with an **empirically measured** noise level. That noise level absorbs correlated noise from flat-fielding, rectification and binning. Evidence is combined across blocks (continuum channel) and over narrow wavelength windows (emission-line channel). Thresholds come from a target **false-alarm rate per frame**, calibrated on null frames rather than picked by hand. Every trace ships with a Z, a frame-level FAP, a best width, a profile-consistency score and a fitted trace with uncertainties. Non-detections ship with a **flux upper limit**. This fits users who need numbers they can defend: completeness and false-alarm statistics for a faint-galaxy sample, line-only emitters, and an honest answer to "is it really there?". It is a poor fit for users who only want a quick look at bright targets. For them the machinery is overhead, though it degrades gracefully to a PypeIt-like S/N threshold.

Note that the existing decision is *already* a matched filter. Cross-correlation with a Gaussian is the optimal filter for white noise. What it lacks is noise weighting, background compensation, a width bank and a calibrated threshold. So the old rejection as "computationally expensive" does not hold (§4.8).

---

## 2. Revised User Story 2 (Spec Kit format)

### User Story 2 — Statistically Calibrated Faint Trace Detection (Priority: P2)

An astronomer observing faint and low-surface-brightness galaxies needs the pipeline to find every trace whose integrated signal is statistically significant. That includes continuum-faint emission-line galaxies and objects several arcseconds wide. Each detection must carry a quantified false-alarm probability, so the astronomer can choose a purity/completeness operating point. Faint candidates must be neither silently accepted nor silently dropped.

**Why this priority**: Faint-galaxy science is the pipeline's reason to exist (it is what sets it apart from pyKOSMOS). Without calibrated significance, US2 scenario 3 ("quality metrics… minimum quality thresholds") cannot be met in a principled way. It depends on US1 infrastructure (variance, CR mask, sky model).

**Independent Test**: Run the detector on (a) a synthetic injection–recovery grid with realistic correlated noise, a sky gradient and sky lines, and (b) null frames: sign-flipped residuals, same-position exposure differences and blank-sky frames. Verify completeness vs integrated S/N, the false-alarm rate per frame, and trace RMS against the SC thresholds. Run the current code, a pyKOSMOS-`findtrace`-style detector and a PypeIt-style S/N-image threshold as baselines on the same inputs.

**Acceptance Scenarios**:

1. **Given** a sky-subtracted frame with a continuum point source at integrated S/N = 7 and per-pixel S/N ≪ 1, **When** trace detection runs, **Then** the trace is reported in the `detected` tier with Z ≥ z_detect, best width within one bank step of the truth, and a Chebyshev trace whose RMS against the truth is ≤ 1.0 px.
2. **Given** a galaxy with no detectable continuum but one emission line with integrated line S/N = 9, **When** detection runs, **Then** the emission-line channel reports it with `channel = "line"`, the wavelength-row window of the line, and a frame-level FAP ≤ 0.05. The trace position is the line centroid, extrapolated along the dispersion direction with the shape of a reference trace.
3. **Given** an exponential-profile LSB galaxy with FWHM of 40 px (11.6″) at integrated S/N = 10, **When** detection runs, **Then** it is detected with best width ≥ 25 px, and the sky model has not absorbed it: the recovered amplitude is ≥ 80% of the injected value.
4. **Given** a null frame with no source (a sign-flipped residual or the difference of two same-position exposures), **When** detection runs over 200 realisations, **Then** the mean number of `detected`-tier traces per frame is ≤ 0.05 (binomial 95% upper bound ≤ 0.09) and the number of `candidate`-tier traces is ≤ 1.
5. **Given** a frame where nothing exceeds z_candidate, **When** detection completes, **Then** the pipeline does not halt. It logs the best-candidate Z and FAP and a 5σ flux upper limit per width. If `trace_position_hint` is set, it performs a **forced** detection at the hint and reports a *local* p-value (no trials penalty) with `tier = "forced"`. Otherwise it skips extraction with a warning (FR-018 quality tier).
6. **Given** detections in several tiers, **When** the interactive viewer opens (T057–T062), **Then** `detected` traces are preselected and `candidate` traces are shown unselected with their Z/FAP. Per-trace QA plots (significance map, block centroids with error bars and fit, collapsed profile with template) are written to `logs/qa/`.

### New / changed Functional Requirements

- **FR-005 (replaces detection clause)**: The system MUST detect traces with a background-compensated, inverse-variance-weighted matched-filter bank applied to the sky-subtracted residual in wavelength blocks. Noise MUST be normalised empirically. Thresholds MUST be derived from a configured false-alarm rate per frame. The interactive selection requirement is unchanged.
- **FR-005a**: Before detection, the system MUST subtract a sky model and MUST pass the variance and cosmic-ray/bad-pixel mask. Detection and sky modelling MUST iterate at least twice (sky → detect → mask objects → re-sky → re-detect).
- **FR-005b**: The system MUST search a continuum channel and an emission-line channel, and report which channel(s) triggered.
- **FR-005c**: Each Trace MUST carry: `z_score`, `fap_frame`, `p_local`, `channel`, `best_width_px`, `profile_family`, `tilt_px_per_kpix`, `trace_rms_px`, `centroid_sigma_px[]`, `n_blocks_used`, `profile_consistency`, `tier ∈ {detected, candidate, forced}`.
- **FR-005d**: Non-detections MUST report a flux upper limit per template width at z_detect.
- **FR-005e**: The null calibration (thresholds, N_eff, noise-correlation factor) MUST be stored with provenance (input null frames, git hash, config hash) and be reusable across frames with the same instrument setup (Principle III).
- **FR-005f**: Detection MUST be deterministic for a fixed seed and config. Any random null realisations MUST use a recorded seed.

### Success Criteria (replacing SC-002)

Here S/N_int = sqrt(Σ_{x,y} s²/V), the ideal optimal-extraction S/N of the injected signal s over the full frame.

- **SC-002a** Continuum point sources (FWHM 3–6 px): completeness ≥ 90% at S/N_int = 7 and ≥ 50% at S/N_int = 5.
- **SC-002b** Extended sources (Gaussian/exponential, FWHM 12–50 px): completeness ≥ 80% at S/N_int = 10.
- **SC-002c** Line-only emitters (single line, FWHM 3–8 rows): completeness ≥ 90% at line S/N_int = 9.
- **SC-002d** False alarms: ≤ 0.05 `detected` and ≤ 1 `candidate` per frame on null sets. The empirical FAP of reported p-values must be within a factor of 2 of nominal in the range 10⁻³–10⁻¹.
- **SC-002e** Trace RMS (fitted vs true) ≤ 0.3 px at S/N_int ≥ 30 and ≤ 1.0 px at S/N_int = 10. Pull distribution (residual/σ) has std between 0.8 and 1.25.
- **SC-002f** At matched FAP, completeness is strictly higher than all three baselines in every S/N bin, and ≥ 2× the current code at S/N_int = 10.
- **SC-002g** Detection runtime ≤ 60 s per 2048×4096 frame on a 2023 laptop, excluding one-time null calibration.

---

## 3. Revised research.md §1

### 1. Faint Trace Detection Algorithms (revised)

**Challenge**: Detect traces with integrated S/N ≈ 5–10 but per-pixel S/N ≪ 1, including line-only and multi-arcsecond LSB galaxies. This has to work despite sky gradients and sky lines, cosmic rays, correlated noise (flat-fielding, rectification, binning), tilted traces and serendipitous sources, and each detection needs a defensible significance.

**Options Evaluated**:

1. **Median collapse + Gaussian cross-correlation + peak finding** (current; pyKOSMOS `findtrace`)
   - Pros: simple; community precedent.
   - Cons: no background removal (on synthetic data it locked onto the sky edge, reporting SNR ≈ 9.8 regardless of source); median collapse discards about 36% of the S/N relative to a weighted mean; per-pixel noise used for a smoothed profile; a single width; a gradient mask discards about 90% of pixels, including line-only galaxies; no FAP.
   - Ref: pyKOSMOS `findtrace`.
2. **PypeIt-style S/N image + threshold** (`snr_thresh`, `find_fwhm`, `trace_maxshift`)
   - Pros: proven, iterates with sky; well understood; Principle II aligned.
   - Cons: one smoothing FWHM; threshold not tied to a false-alarm rate; weak for widths ≫ find_fwhm and for line-only sources.
   - Ref: PypeIt object finding docs; whatsnew v2–3.
3. **Inverse-variance matched-filter bank with empirical noise and FAP calibration** (this proposal)
   - Pros: optimal linear detector for a known profile in Gaussian noise; the bank covers unknown widths with ≤ 4% S/N loss; the line channel recovers line-only galaxies; per-trace FAP and upper limits.
   - Cons: needs a correct sky model upstream; needs null frames for calibration; more parameters; extended sources are degenerate with sky residuals.
   - Ref: Kay (1998) *Fundamentals of Statistical Signal Processing II*; Horne (1986); Gross & Vitells (2010) look-elsewhere effect; Stouffer et al. (1949).
4. **2D source detection on the frame** (photutils `detect_sources`, SExtractor-like)
   - Pros: off-the-shelf.
   - Cons: ignores the 1D structure of a trace (a source is coherent along λ), so it gives up about sqrt(N_blocks) in power; thresholds per pixel.
5. **ML / CNN detectors**
   - Cons: forbidden without justification (constitution); no training set; uncalibrated.

**Decision**: Option 3, with Option 2's iterate-with-sky loop and its parameter names wherever they map.

**Rationale**: The integrated S/N of a faint trace is spread over ~10⁶ pixels. Only a detector that sums them with optimal weights can reach the SC-002 limits. The threshold must also reflect the trials actually searched (positions × widths × wavelength windows), which only an explicit null calibration provides. All building blocks are scipy/astropy primitives: `scipy.ndimage.correlate1d`, `scipy.fft`, `astropy.stats.mad_std`/`sigma_clip`, `astropy.modeling.Chebyshev1D` + `FittingWithOutlierRemoval`, `scipy.stats.combine_pvalues(method="stouffer"|"fisher")`, `scipy.stats.genextreme`. The only custom code is the orchestration and the null calibration, which §4.6 justifies and validates.

**Implementation Notes**: see §4. The gradient-based emission mask is removed. Sky-line rows are down-weighted automatically through 1/V, and emission lines become signal in the line channel.

**Alternatives rejected and why**: Option 1, because it is demonstrably broken on synthetic data and has no significance model. Option 2 as the primary method, because a single-width threshold has no FAP and misses LSB and line-only targets. It is kept as a baseline and as the `mode: fast` fallback. Option 4, because it is less powerful than a trace-aware statistic. Option 5, because of the constitution and calibration problems.

---

## 4. Algorithm specification

Notation: residual R(x,y) = D − S (sky), variance V(x,y), mask M (True = bad), x spatial (0…2047), y spectral (0…4095). Arrays are `data[y, x]`, and the Trace docstring is fixed to match.

### 4.1 Required upstream background model
The sky is S(x,y) = I(x)·b_y(x), where I(x) is slit illumination from the flat and b_y is a Legendre polynomial in x of order ≤ `sky_order_x` (default 2). It is fitted per row with `FittingWithOutlierRemoval(sigma_clip, 3σ)` on unmasked pixels outside the current object mask. Pass 1 has no object mask. Pass 2 masks ±2·FWHM_best around each detection. Keeping the order low across the 2048 px slit is what keeps a 40–60 px LSB galaxy from being absorbed. Sources wider than ~25% of the slit need nodding (see Risks).

### 4.2 Weighted collapse in blocks
Blocks B_b span `block_rows` = 256 rows, giving N_b = 16, with 50% overlap for trace fitting only. Weights are w = (1−M)/V.

C_b(x) = Σ_{y∈B_b} w(x,y) R(x,y) / Σ_{y∈B_b} w(x,y),  Var[C_b(x)] = 1 / Σ_{y∈B_b} w(x,y) ≡ V_b(x).

### 4.3 Compensated matched-filter statistic
Template P_k(u) is defined on window |u| ≤ h_k = 3·FWHM_k. It is *compensated*: P_k is projected orthogonal to {1, u} within the window, so a local constant or linear sky residual gives zero response. For each block, width k and centre x₀:

T_{b,k}(x₀) = Σ_u P_k(u) C_b(x₀+u)/V_b(x₀+u) / sqrt( Σ_u P_k(u)² / V_b(x₀+u) ).

Â = (Σ P C/V)/(Σ P²/V) is the ML amplitude, and σ_Â = (Σ P²/V)^(-1/2). Numerator and denominator are two `correlate1d` calls (on C/V and 1/V). Under H₀ with correct V and white noise, T ~ N(0,1).

**Empirical normalisation**: correlated noise inflates Var[T]. For each (b,k), the scale is estimated as σ̂_{b,k} = `mad_std`(T_{b,k}) over x outside the object mask and slit edges, and Z_{b,k} = T_{b,k}/σ̂_{b,k}. The ratio σ̂/1 is the noise-correlation factor. It is logged, and the run is flagged if it is > 1.5.

### 4.4 Width bank and tilt
- Gaussian FWHM_k ∈ {2.5, 3.7, 5.5, 8, 12, 18, 27, 40, 60} px (0.7″–17″), a geometric ratio of 1.47. For Gaussians with width ratio r, the correlation is ρ = sqrt(2r/(1+r²)), which is 0.963 at r = 1.47, so the worst-case S/N loss between bank members is ≤ 4%.
- Exponential scale h ∈ {3, 8, 20} px (for LSB discs). An optional Sérsic n = 4 bank is off by default.
- Tilt: traces are tracked as x₀ + s·(y_b − y_mid) with s ∈ [−`trace_maxshift`, +`trace_maxshift`] px/kpix in steps of 0.5·FWHM_k per 4096 rows. Within one 256-row block the drift is ≤ 0.3 px for s ≤ 5 px/kpix, so per-block smearing is negligible.

### 4.5 Channels and combination
**Continuum channel**: Stouffer across blocks along a track, Z_c(x₀,k,s) = Σ_b Z_{b,k}(x₀+sΔy_b) / sqrt(N_b,valid). Blocks with > 50% masked pixels are dropped. (An S/N-weighted Stouffer is unnecessary because the 1/V weighting is already inside each block.)

**Line channel**: First remove the continuum per spatial column, using a running median along y over 151 rows of R. Then compute the 2D separable statistic: spatial template P_k (k restricted to FWHM ≤ 27 px) × spectral Gaussian G_j with σ_j ∈ {1.5, 3, 6} rows. It uses the same compensated/inverse-variance form, run through `scipy.fft`-based correlation. Empirical normalisation is applied per (k,j) on off-object pixels. The channel statistic is Z_ℓ(x₀,k) = max_{y,j} Z_{k,j}(x₀,y), and the argmax gives the line row(s).

**p-values**: p_c = Φ̄(Z_c). For the line channel, p_ℓ comes from the empirical (GEV-fitted) null distribution of the max over y, j. The combined p is Šidák over the two channels: p = 1 − (1 − min(p_c,p_ℓ))². Fisher combination is reported as a diagnostic for sources with both. Šidák is chosen as primary because it keeps full power for single-channel (line-only) sources.

### 4.6 Threshold and FAP calibration (look-elsewhere)
The frame-level FAP of a candidate with local p is FAP = 1 − (1 − p)^{N_eff}. N_eff is the effective number of independent trials over (x₀, k, s, [y, j]), fitted on null frames as the value that makes the empirical CDF of the per-frame minimum p match the formula. Starting values are N_eff,c ≈ 2048·Σ_k 1/FWHM_k·N_s ≈ 3×10³ and N_eff,ℓ ≈ 5×10⁵. For α = `false_alarms_per_frame` = 0.05:

z_detect = Φ̄⁻¹(α/N_eff) ≈ 4.5 (continuum) / 5.4 (line);  z_candidate uses α = 1 (≈ 3.4 / 4.6).

**Null sets**, in order of preference: (i) differences of consecutive same-position exposures, scaled by 1/√2 (the source cancels and real correlated noise is kept); (ii) blank-sky or offset-sky frames; (iii) sign-flipped residual −R (valid for single-sided positive search when there is no negative signal; not valid for A−B frames); (iv) synthetic noise drawn from V convolved with the measured noise autocorrelation kernel. Results are cached in `calibrations/detection_null_<setup>.fits`. **Justification for custom code** (Principle I): no package provides a trials-calibrated threshold for this composite statistic, but every primitive is library code and SC-002d validates the outcome directly.

### 4.7 Trace fitting, profile hand-off, fallbacks
- Peaks: local maxima of max_{k,s} combined Z, using non-maximum suppression with separation max(`min_separation`, 1.5·FWHM_best).
- Per block: sub-pixel centre from parabolic interpolation of Z_{b,k*} near the track, with σ_x,b ≈ √2·σ_{k*}/Z_{b,k*} (the Cramér–Rao bound for a Gaussian profile). Blocks with Z_b ≥ 2 are kept.
- Fit: `Chebyshev1D` with degree ≤ `trace_npoly` (3) chosen by BIC, weights 1/σ_x², and `FittingWithOutlierRemoval` with clipping at `trace_maxdev` = 3σ. The fit is evaluated over `trace_min_max` and reports `trace_rms_px` and the covariance.
- Fallback when n_blocks_used < 4 (line-only or very faint): adopt the shape of a reference trace (the brightest trace in the frame, or a standard-star trace from the night, as in PypeIt `std_trace`), offset to x₀. If neither exists, use a straight line with the global s.
- `profile_consistency` = reduced χ² of block profiles against the scaled template, plus the scatter of the best width across blocks.
- Hand-off: optimal extraction (Horne) gets P_{k*} recentred on the trace as its initial profile. Above Z ≈ 20 it is replaced by an empirical profile from stacked rectified blocks. This fixes the profile.py issues: float centres, background term included, and no "lowest-gradient" row selection.
- No detection: report max Z, its FAP, and the upper limit A_lim,k = z_detect·σ_Â,k in e⁻ per block. Then apply the forced-hint or skip behaviour from Scenario 5. Spatial binning is **not** offered as a remedy, because the width bank already provides its gain and states the limit honestly.

### 4.8 Compute cost (2048 × 4096 = 8.4 Mpx, float64)
| Step | Operations | Estimate |
|---|---|---|
| Sky fit (2 passes, 4096 rows × order 2, clipped) | ~10⁸ flops | 2–5 s |
| Weighted collapse, 16 blocks | 2 passes over 8.4 Mpx | < 0.2 s |
| Continuum bank: 16 blocks × 12 templates × 2 correlations × 2048 px | ~10⁷ | < 0.1 s |
| Tilt tracks: 2048 × 12 × ~11 slopes × 16 | 4×10⁶ | < 0.1 s |
| Line channel: 7 spatial × 3 spectral × 2 (num/den) FFT correlations on 8.4 Mpx | 42 FFTs × ~0.4 s | ~17 s (≈ 6 s with 2× spectral binning) |
| Trace fits | negligible | < 0.1 s |

Total is about 20–25 s per frame, which is within SC-001 (30 min for 10 frames). Null calibration takes about 200 realisations × 20 s ≈ 70 min once per setup, or about 7 min with 20 realisations plus a GEV tail fit. The continuum channel alone takes under 1 s, so the old rejection doesn't apply.

### 4.9 Config (proposed `trace_detection` block)
```yaml
trace_detection:
  method: matched_filter          # matched_filter | snr_threshold (PypeIt-style fallback) | legacy
  block_rows: 256
  widths_fwhm_px: [2.5, 3.7, 5.5, 8, 12, 18, 27, 40, 60]
  exponential_scales_px: [3, 8, 20]
  window_halfwidth_fwhm: 3.0
  trace_maxshift: 5.0             # px per 1000 spectral rows (PypeIt name)
  line_channel:
    enabled: true
    spectral_sigma_rows: [1.5, 3.0, 6.0]
    max_spatial_fwhm_px: 27
    continuum_median_rows: 151
  false_alarms_per_frame: 0.05    # sets z_detect
  candidate_false_alarms_per_frame: 1.0
  null_calibration:
    source: auto                  # auto | exposure_difference | blank_sky | sign_flip | synthetic
    n_realisations: 50
    seed: 20251222
    cache: true
  noise_correlation_warn: 1.5
  sky_iterations: 2
  sky_order_x: 2
  trace_npoly: 3
  trace_maxdev: 3.0
  min_blocks_for_fit: 4
  min_separation: 20
  max_traces: 10
  trace_position_hint: null
```
`min_snr`, `prominence` and `kernel_sigma` are deprecated. `min_snr`, if set, maps to a fixed z_detect override with a warning that the FAP is then uncalibrated.

---

## 5. Validation plan

- **Injection grid** (50 realisations per cell, on real sky-subtracted KOSMOS residuals where available, otherwise synthetic data with measured correlated noise, a sky gradient, sky lines and CRs at the observed rate):
  - S/N_int ∈ {3, 5, 7, 10, 15, 20, 30, 50}
  - FWHM ∈ {3, 6, 12, 25, 50} px, profile ∈ {Gaussian, exponential}
  - tilt ∈ {0, 2, 10, 30} px/4096
  - channel ∈ {continuum, line-only, both}
  - position ∈ {centre, 40 px from the slit edge, 15/30 px from a bright source}
- **Outputs**: completeness vs S/N_int per width/channel, ROC curves (completeness vs false alarms per frame, sweeping z), width-recovery confusion matrix, trace-residual and pull histograms, p-value calibration (P–P plot on nulls), upper-limit coverage (injected flux at A_lim is recovered ~50% of the time).
- **Null tests**: 200 null frames per null type. Fit N_eff on half and test on the other half. Check the bias of the noise-correlation factor against injected correlation kernels (from flat × rectification).
- **Baselines at matched FAP**: current `detect_traces_cross_correlation` (after wiring fixes), a re-implementation of pyKOSMOS `findtrace`, and a PypeIt-style S/N-image threshold (snr_thresh = 5, find_fwhm = 5). PypeIt itself is optional, run on the same FITS.
- **Required real data** (see clarify Q1): ≥ 2 pairs of same-position science exposures; ≥ 1 blank or offset-sky frame per grating; the 20-frame faint-galaxy benchmark from SC-002; ≥ 1 known line-only emitter; ≥ 1 extended LSB target; one standard-star frame for the reference trace shape.

---

## 6. Pre-coding gates and draft tasks

**Gates before /speckit.implement**
1. **/speckit.clarify** questions: (Q1) Which null data exist: repeated same-position exposures, sky frames, nods? (Q2) What false-alarm rate is acceptable per frame, and is a candidate tier wanted in the viewer? (Q3) What range of galaxy sizes (max effective radius in arcsec) is expected, and what fraction of the slit could they fill? (Q4) Is detection run on rectified frames, and what are the typical trace tilt and the line FWHM in rows for the gratings used? (Q5) Is roughly 25 s per frame acceptable, or should the line channel be opt-in?
2. **Constitution**: MINOR amendment (1.2.0) to Principle V adding "detection features MUST ship null-frame FAP tests and injection–recovery completeness tests". Add a Principle I justification entry for the null-calibration code (§4.6). No new dependencies.
3. **data-model.md §10 Trace**: add the FR-005c fields, a new `DetectionResult` entity (significance cube summary, z thresholds, N_eff, noise-correlation factors, null provenance) and an `UpperLimit` entity. Fix the axis docstring.
4. **contracts/config-schema.yaml**: add the §4.9 block with validation ranges; deprecate `min_snr`/`prominence`/`kernel_sigma`.
5. **spec.md/research.md/tasks.md**: apply §2–§3 and mark T063/T064/T065/T065b superseded.

**Draft tasks (test-first)**
- T300 [P] `tests/fixtures/synth_faint.py`: generator with correlated noise, sky gradient/lines, CRs, Gaussian/exponential/line-only injections, tilt; returns truth.
- T301 [P] Test: null frames give a `detected`-tier rate ≤ 0.05 per frame and calibrated p-values (SC-002d).
- T302 [P] Test: point-source completeness (SC-002a); T303 [P] extended LSB (SC-002b + amplitude ≥ 80%); T304 [P] line-only (SC-002c).
- T305 [P] Test: trace RMS and pulls (SC-002e); T306 [P] no-detection gives upper limit, forced hint and skip (Scenario 5).
- T307 [P] Test: beats baselines at matched FAP (SC-002f); T308 runtime benchmark (SC-002g).
- T310 Fix pipeline.py wiring: variance, CR mask, sky before detection, sky↔detect iteration (FR-005a).
- T311 `src/extraction/background.py`: illumination × low-order clipped sky with object mask.
- T312 Weighted block collapse and variance; T313 compensated template bank and statistic; T314 empirical normalisation and noise-correlation factor.
- T315 Line channel; T316 channel combination and p-values.
- T317 `src/extraction/null_calibration.py`: null-set construction, N_eff fit, GEV tail, cache with provenance.
- T318 Peak NMS, per-block centroids, Chebyshev/BIC fit, reference-trace fallback.
- T319 Trace / DetectionResult model fields; T320 config schema and loader.
- T321 Profile hand-off to extract_optimal; fix profile.py (float centres, background term).
- T322 Per-trace QA plots; T323 viewer tiers (extends T059–T061).
- T324 Validation notebook: ROC/completeness on the real benchmark; record results in research.md.

---

## 7. Risks, weaknesses, complementarity

- **Top risk: sky-model degeneracy for extended sources.** Any background fit absorbs part of a source that fills a large fraction of the slit, and the compensated template deliberately ignores flat pedestals. Sources wider than ~25% of the slit are undetectable in a single frame without nodding or offset sky. The FAP itself stays correct; completeness is what drops.
- **The calibration depends on null data that may not exist.** The sign-flip null misses positive-skewed systematics (sky-line residuals, scattered light). The synthetic null is only as good as the measured autocorrelation. If Q1 returns "no repeats", the FAP numbers are model-dependent and should be labelled as such.
- **Non-Gaussian tails** (CR residuals, hot columns, sky-line edges) break Φ̄-based p-values. The empirical normalisation and GEV fit mitigate this, but the residual mask quality is critical.
- **Complexity and parameter surface** are larger than A's. There is a risk of over-engineering before US1 is solid. Mitigation: `method: snr_threshold` ships first as the fallback, sharing T310–T312.
- **Line-only trace geometry** is weakly constrained (one block), so it relies on a reference trace.
- **Complements A**: A provides the PypeIt-aligned sky↔object iteration, naming and QA conventions that B reuses. B's statistic can be dropped into A's loop in place of `snr_thresh`, which turns A's thresholds into calibrated FAPs. **Complements C**: Z maps add across exposures (Stouffer over exposures gives √N_exp gain). Priors from C (known position or redshift giving line rows) reduce N_eff and turn global p-values into local ones. A human confirming candidates is exactly the `candidate` tier. B supplies the significance currency that both A and C can use.
