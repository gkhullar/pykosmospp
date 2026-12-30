# Proposal A: PypeIt-Aligned Classical Object Finding for US2

**Lens**: Copy PypeIt's proven multislit loop for KOSMOS long-slit data.
**Status**: Draft for comparison (alternatives: B, detection theory / matched filter; C, priors, multi-exposure, human in the loop)
**Supersedes, if chosen**: research.md §1; tasks T063, T064, T065, T065b. T057–T062 and T066–T068 (the interactive viewer) stay and use the new `Trace` fields.

---

## 1. Pitch

Faint-trace detection is a solved problem in other pipelines. This proposal ports PypeIt's solution instead of inventing a new one. The current detector fails because it runs **before** sky subtraction and uses the **wrong noise**. The fix is PypeIt's order of operations:

1. Model the global sky with a b-spline along the arc-line tilts.
2. Find objects on the sky-subtracted S/N image collapsed along wavelength ("smashed"), using a propagated noise model.
3. Refine each trace with iterative centroiding, using PypeIt's `trace_*` controls.
4. If the object is too faint to trace, borrow the trace shape from the standard star.
5. If nothing is found, extract manually or at the acquisition position.
6. Iterate local sky and optimal extraction.

Parameter names follow PypeIt `FindObjPar`, `SkySubPar` and `ExtractionPar`. A PypeIt user can then carry settings across, and results can be checked object by object against PypeIt.

**Best for**: users who want a defensible, citable algorithm (Kelson 2003 sky; Horne 1986 extraction; PypeIt, Prochaska et al. 2020) with predictable behaviour and failure modes reviewers already know. It is not the most sensitive option for very extended or line-only sources; see §7.

**Wrap or reimplement**: reimplement natively and keep PypeIt as an optional test oracle. Reasons:

- PypeIt has no APO/KOSMOS spectrograph class. I checked the spectrograph list, 2026-12.
- `objs_in_slit` and `global_skysub` expect PypeIt containers: `tilts` image, `slitmask`, `SpecObjs`, and the `pypeit.bspline` extension.
- PypeIt pins Python and numpy versions, and its parameters were renamed in v2.0.
- The parts we need (smash, b-spline sky, trace fit, Horne extraction) fit in roughly 800 lines on top of scipy (`make_lsq_spline`, `gaussian_filter1d`, `numpy.polynomial.legendre`). Principle I's "no custom implementations" applies to wavelength calibration, flux calibration and cosmic-ray rejection, not to object finding.
- PypeIt is BSD-3, so citing it or porting small routines is allowed.

---

## 2. Revised User Story 2 (Spec Kit format)

### User Story 2: Faint Trace Identification (Priority: P2)

An astronomer observing faint and low-surface-brightness galaxies with KOSMOS needs the pipeline to:

- remove the sky first;
- find every source whose collapsed S/N passes a documented threshold, including emission-line-only sources;
- trace each source using its own light when possible, or the standard star's trace shape when not;
- still produce an extraction at a user-given or acquisition position when nothing is detected.

**Why this priority**: The science case depends on this step. It also blocks US1 today: `pipeline.py:304` raises a TypeError, and on synthetic data the detector locks onto the sky gradient.

**Independent Test**: Inject synthetic traces into real KOSMOS sky-dominated frames. Use the grid in §5: S/N, FWHM, tilt, and continuum vs line-only. Report completeness, false positives per frame and trace RMS against (a) current code, (b) pyKOSMOS `findtrace`, and (c) PypeIt `objs_in_slit` where it can run.

**Acceptance Scenarios**:

1. **Given** a sky-dominated frame with a continuum point source at integrated S/N = 8 and per-pixel S/N ≈ 0.3, **When** object finding runs with defaults, **Then**:
   - the source is detected within 1 px of its true spatial position;
   - its trace RMS is ≤ 0.5 px;
   - the result is the same whether sky lines are present or masked.
2. **Given** a source whose only signal is one or two emission lines, **When** finding runs, **Then**:
   - the line-window pass detects it with `trace_source="line_pass"`;
   - its trace comes from the std crutch, or is a straight line if no std is available;
   - its `find_min_max` window is reported.
3. **Given** an extended LSB galaxy with FWHM ≈ 30 px (8.7") and integrated S/N = 20, **When** global sky is fitted, **Then**:
   - the object mask covers the galaxy's measured extent, not a fixed 30 px;
   - the sky model removes ≤ 10% of the injected galaxy flux;
   - a warning is raised if the mask exceeds `max_mask_frac` of the slit.
4. **Given** a faint science target and a standard star from the same night and setup, **When** the target's own trace fit fails the `trace_maxdev` or S/N gates, **Then**:
   - the std trace, shifted to the detected spatial position, is used;
   - the choice is logged as `trace_source="std_crutch"` and written to FITS headers.
5. **Given** no detection above `snr_thresh`, **When** a `manual` entry or `force_center_obj: true` is configured, **Then**:
   - an extraction is produced at that position with the std or straight trace shape;
   - it carries quality flag `NO_DETECTION`.
   - Otherwise the frame is skipped with a warning that reports the peak z found and the three options from the spec edge case.
6. **Given** two runs on the same input and config, **When** compared, **Then** traces, sky models and 1D spectra are bit-identical. This requires a single-thread BLAS context and no randomness.

**Functional requirements (new or changed)**:

| ID | Requirement |
|---|---|
| FR-020 | Sky MUST be modelled and subtracted **before** object finding. Order: unmasked global sky → find → masked global sky → find → final global sky with the updated noise model (`skip_final_global` can turn off the last step). |
| FR-021 | Object finding MUST use the propagated variance of the collapsed and smoothed profile (§4.2). The cosmic-ray mask and bad-pixel mask MUST be applied. |
| FR-022 | The global sky MUST be a b-spline in the tilt-corrected spectral coordinate with a low-order spatial polynomial. Sigma rejection is `sky_sigrej`. Each object's mask half-width comes from its measured extent. |
| FR-023 | Detection MUST include a sliding spectral-window pass so emission-line-only sources are found. That pass uses its own threshold, `snr_thresh_line`. |
| FR-024 | Traces MUST be fit with Legendre order `trace_npoly`, rejecting points by `trace_maxdev`, limiting per-iteration shifts by `trace_maxshift`, over the spectral range `trace_min_max`. |
| FR-025 | `use_std_trace` / `std_spec1d`: a reduced standard-star trace MUST be usable as the shape crutch. |
| FR-026 | `manual` and `force_center_obj` MUST give an extraction when nothing is detected. Manual objects MUST also be added to the sky mask. |
| FR-027 | Each `Trace` MUST record `name` (PypeIt `SPATxxxx-SLIT0001-DET01`), `detection_snr`, `fwhm`, `trace_source`, `trace_rms`, `spec_range` and `mask_halfwidth`. A QA PNG `<frame>_<objname>_obj_trace.png` MUST be written per object. |
| FR-028 | Config keys MUST use PypeIt names. Old keys (`min_snr`, `expected_fwhm`, `max_traces`) are accepted as deprecated aliases with a warning. |

**Success criteria (measured on the §5 grid, 50 realizations per cell)**:

- **SC-101**: Completeness for continuum point-like sources (FWHM 3–8 px):
  - ≥ 90% at integrated S/N ≥ 8;
  - ≥ 50% at integrated S/N ≥ 6.
  - Integrated S/N is the optimal-extraction S/N summed over `find_min_max`, with `snr_thresh=5`.
- **SC-102**: Extended sources (exponential disk, FWHM 15–30 px): ≥ 90% completeness at integrated S/N ≥ 15.
- **SC-103**: Line-only sources (1–3 lines, unresolved spectrally): ≥ 85% completeness at summed line S/N ≥ 10.
- **SC-104**: False positives:
  - ≤ 0.05 per frame on sky-only injections that use real sky templates;
  - ≤ 0.2 per frame on real blank-field KOSMOS frames.
- **SC-105**: Trace RMS against injected truth:
  - ≤ 0.3 px for direct traces at integrated S/N ≥ 30;
  - ≤ 0.5 px for std-crutch traces with tilts up to 20 px over 4096 rows;
  - spatial zero-point error ≤ 0.5 px at integrated S/N = 8.
- **SC-106**: Sky residuals in object-free pixels:
  - normalized residuals (D−S)/√V have robust σ between 0.9 and 1.1;
  - mean absolute bias < 0.05σ on and off sky lines.
- **SC-107**: Detection, sky modelling and extraction take ≤ 60 s per 2048×4096 frame on a laptop. Runs are deterministic (FR scenario 6).

---

## 3. Revised research.md §1

### 1. Faint Trace Detection Algorithms (revised)

**Challenge**: Detect long-slit KOSMOS sources down to integrated S/N ≈ 6. This includes extended LSB galaxies and emission-line-only sources, on a 2048×4096 detector where sky lines and illumination gradients dominate. Detection must be reproducible and comparable to community pipelines.

**Options Evaluated**:

1. **Cross-correlation with a Gaussian template on the raw frame** (current decision)
   - Pros: simple; matches pyKOSMOS `findtrace`.
   - Cons:
     - no sky removal, so it detects the sky gradient (measured: reported SNR ≈ 9.8 regardless of the source);
     - wrong noise term;
     - the emission-line mask throws away about 90% of pixels and all line-only sources;
     - collapsing the whole detector smears tilted traces.
   - Reference: pyKOSMOS.
2. **PypeIt loop: global b-spline sky → smashed S/N → iterative trace → std crutch → manual**
   - Pros:
     - proven on more than 40 spectrographs;
     - known parameters and failure modes;
     - the sky model also feeds local sky and extraction;
     - results can be checked against PypeIt.
   - Cons:
     - needs arc-line tilts;
     - the global sky can absorb very extended light;
     - spectral sigma-clipping removes emission lines, so a line pass is needed;
     - a single `find_fwhm` is not matched to extended sources.
   - References: PypeIt `findobj_skymask.objs_in_slit`, `skysub.global_skysub`, `skysub.local_skysub_extract`; Kelson 2003 (PASP 115, 688); Horne 1986.
3. **Matched filter / likelihood-ratio bank** (lens B)
   - Pros: optimal for a known profile; formal handling of the number of trials.
   - Cons: still needs the sky and noise model from option 2; template-bank trials raise thresholds; less community precedent for long-slit data.
4. **Prior-driven forced extraction** (lens C)
   - Pros: works at any S/N if the position is known.
   - Cons: no discovery of serendipitous sources; depends on acquisition accuracy.
5. **Run PypeIt end-to-end** (after adding a KOSMOS spectrograph class)
   - Pros: no reimplementation.
   - Cons: duplicates the whole project; conflicts with the pyKOSMOS header conventions and the module structure in Principle IV; heavy dependencies.

**Decision**: Option 2. Reimplement natively with PypeIt parameter names, and add one documented deviation: the sliding-window line pass (FR-023).

**Rationale**:

- Fixes every diagnosed defect at its root: sky before detection, propagated noise, CR mask, tilt-aware coordinates.
- Principle II: adopts PypeIt names and order of operations, so deviations stay small and documented.
- The same variance and sky models carry into optimal extraction, which closes the open FR-014 gap.

**Implementation notes**: see §4. Turn on determinism with `threadpoolctl.threadpool_limits(1)` around the sky fits when available. No PCA is used (single slit), so the `svd_solver='full'` concern does not apply.

**Alternatives rejected and why**:

- Option 1: shown to fail; see the defect list.
- Option 5: scope too large; KOSMOS is unsupported upstream. It is a good long-term upstream contribution, not a dependency.
- Options 3 and 4: not rejected outright. They plug into steps 4.3 and 4.5 (§7) rather than replacing the scaffolding.

---

## 4. Algorithm Specification

Conventions: `data[i, j]`, where `i` is the spectral row (0–4095) and `j` is the spatial column (0–2047). The `Trace` docstring will be fixed to match. All values are in electrons.

### 4.1 Noise model (iterated, model-based)

```
V_ij = max(S_ij + O_ij, 0) + RN^2 + (ε · max(S_ij + O_ij, 0))^2,    ivar_ij = M_ij / V_ij
```

- `S` is the current sky model and `O` the current object model. Iteration 0 uses `max(D, 0)`.
- RN = 3.7 e⁻ and gain = 1.4 are used upstream to convert to electrons.
- ε = `adderr` = 0.01.
- `M` is the good-pixel mask: BPM ∧ ¬CR ∧ ¬saturated.
- A model-based variance avoids the negative bias that data-based variance causes at low counts.

### 4.2 Detection statistic (smashed S/N)

1. **Rectify.** Shift each row by `-(x_crutch(i) - x_crutch(i_ref))`, where `x_crutch` is the std trace if available and a constant otherwise. Use linear interpolation and propagate V the same way. Tilted objects then stay in one column.
2. **Smash** over rows `R = find_min_max` (default: the full range minus 50 rows at each end), with `r = D - S`:
   ```
   F_j = Σ_{i∈R} M'_ij r_ij,        V_j = Σ_{i∈R} M'_ij V_ij
   ```
   `M'` adds a 4σ spectral sigma-clip around the running median, as PypeIt does. The line pass in step 5 does not apply this clip.
3. **Smooth.** Use a Gaussian kernel `g` with σ_g = `find_fwhm`/2.3548 and Σg = 1:
   ```
   F̃ = g ∗ F,     Ṽ_j = Σ_k g_k^2 V_{j-k},     z_j = F̃_j / sqrt(Ṽ_j)
   ```
   For a point source this is close to the integrated S/N, because g approximates a matched filter. Under the null hypothesis z ~ N(0,1).
   - Optional `snr_renorm`: divide z by η = 1.4826·MAD(z over masked-sky columns) when η > 1.1, to absorb correlated sky residuals. η is logged.
4. **Peaks.** Keep local maxima of z with z > `snr_thresh` (default 5.0, versus PypeIt's 10). Then:
   - require separation > `find_fwhm`;
   - drop peaks within `find_trim_edge` = [5, 5] px of the slit edges;
   - keep the top `maxnumber_sci` = 10.
   - Sub-pixel position comes from a Gaussian fit to z within ±`find_fwhm`.
   - Extent `[j_lo, j_hi]` is where F̃/√Ṽ falls to `skymask_nthresh` = 1.0. The mask half-width is max(2·FWHM_fit, extent).
   - With about 2048/5 ≈ 400 independent trials, z = 5 gives about 1e-4 false positives per frame under pure Gaussian noise. Real systematics will dominate, so SC-104 is measured empirically.
5. **Line pass.** Repeat steps 2–4 in sliding windows of `find_line_window` = 48 rows, stride 24 (about 170 windows), with no spectral clip and only the CR mask applied.
   - Threshold `snr_thresh_line` = 7.0, which corrects for the extra trials across windows.
   - A candidate must also pass a CR-veto: signal in at least 3 contiguous rows and a spatial FWHM ≥ 0.6·`find_fwhm`.
   - A hit sets `spec_range` to the window, the equivalent of an automatic PypeIt `find_min_max`.
6. **Optional `find_fwhm` list** (for example `[5, 15]`): run step 3 once per width and merge peaks. Each additional width raises the threshold by 0.3. This deviates from PypeIt and is documented.

### 4.3 Global sky model

- The spectral coordinate τ_ij comes from a 2D arc tilt model (new: `TiltModel`, a Legendre fit to arc-line centroids traced across the slit). If no tilt model exists, τ = i and the product is flagged `SKY_NO_TILT`.
- The spatial coordinate is s = j/2047.
- Fit:
  ```
  S(τ, s) = Σ_b c_b B_b(τ) · [1 + Σ_{k=1..npoly} a_k P_k(s)]
  ```
- Breakpoint spacing is `bspline_spacing` = 0.6 px in τ, using `scipy.interpolate.make_lsq_spline` on pixels sorted by τ.
- npoly is 0–3, chosen by BIC. Fit order: first B(τ) with a_k = 0, then a_k on residuals, then alternate twice.
- Weights are `ivar × skymask`. Iterate rejection with `sky_sigrej` = 3.0, up to 5 times.
- If the object mask covers more than `max_mask_frac` = 0.8 of the slit, or `user_regions` is set, fit only the listed sky regions and warn.
- After each sky fit, update V (§4.1).

### 4.4 Trace refinement

- Start from x(i) = x_crutch(i) + Δ, with Δ from step 4.2.4.
- Bin rows into blocks of n_b = clip(⌈(10/z)²·N_R⌉, 16, 512), so each block reaches S/N ≈ 10.
- In each block, compute a Gaussian-weighted centroid on the sky-subtracted image within ±`find_fwhm`, the PypeIt `moment1d` analogue. Use the full aperture width, without truncation (the v2 fix).
- Clamp each update to |Δx| ≤ `trace_maxshift` = 1.0 px.
- Fit Legendre order `trace_npoly` = 5 (3 if z < 20) over `trace_min_max`, rejecting points with |res| > `trace_maxdev` = 2.0 px.
- Repeat `find_numiterfit` = 9 times.
- Accept the direct trace if: z ≥ `trace_snr_min` = 15, RMS ≤ `trace_maxdev`/2, at least 60% of blocks are kept, and the maximum deviation from the crutch shape is ≤ 5 px.
- Otherwise use the crutch: x(i) = x_std(i) − x_std(i_ref) + Δ. The order of preference is std star (`use_std_trace` / `std_spec1d`), then the brightest same-frame trace with z > 50, then a straight line.
- Outside `trace_min_max`, extrapolate with order `trace_extrap_npoly` = 3.

### 4.5 Fallbacks

- **Manual** (PypeIt syntax `det:spat:spec:fwhm[:boxcar_rad]`), for example `manual: ["1:1024.0:2048:6.0"]`. The trace shape comes from the crutch through (spat, spec). Manual objects join the sky mask. They are flagged `MANUAL`, plus `NO_DETECTION` if z at that position is below `snr_thresh`.
- **force_center_obj**: places one object at `slit_center_pix`, taken from the acquisition header or config.
- Otherwise: skip, log the peak z and the spec edge-case options (a)–(c). Spatial binning in option (b) is applied to the smash, not the data.

### 4.6 Local sky and optimal extraction

- For each object, fit a local sky in [x−`local_maskwidth`·FWHM−w, x+…], or across the full slit if `model_full_slit`.
- Profile:
  - integrated S/N < `sn_gauss` = 4: Gaussian of fitted FWHM (or `find_fwhm` if `use_user_fwhm`), with a background term;
  - otherwise: empirical b-spline profile in (x − trace) coordinates.
- Horne extraction, iterated 3 times with V updated from S+O.
- `min_frac_prof` = 0.05.
- Boxcar of radius `boxcar_radius` = 1.5" (5.2 px) is always produced as well.
- This replaces `profile.py`'s int() truncation and its lowest-gradient row selection.

### 4.7 Config (replaces `trace_detection`; adds `findobj` and `skysub`, extends `extraction`)

```yaml
findobj:
  snr_thresh: 5.0
  snr_thresh_line: 7.0
  snr_renorm: true
  find_fwhm: 5.0              # px; float or list
  find_trim_edge: [5, 5]
  find_min_max: null          # [row_lo, row_hi]
  find_line_window: 48
  maxnumber_sci: 10
  maxnumber_std: 5
  skymask_nthresh: 1.0
  trace_npoly: 5
  trace_maxdev: 2.0
  trace_maxshift: 1.0
  trace_min_max: null
  trace_extrap_npoly: 3
  find_numiterfit: 9
  trace_snr_min: 15.0
  use_std_trace: true
  std_spec1d: null
  manual: []                  # ["det:spat:spec:fwhm[:boxcar_rad]"]
  force_center_obj: false
  slit_center_pix: null
  skip_second_find: false
skysub:
  bspline_spacing: 0.6
  sky_sigrej: 3.0
  max_mask_frac: 0.8
  local_maskwidth: 4.0
  user_regions: null          # PypeIt percentage syntax ":10,35:65,80:"
  no_poly: false
  skip_final_global: false
  adderr: 0.01
  deterministic_blas: true
extraction:
  boxcar_radius: 1.5          # arcsec
  sn_gauss: 4.0
  use_user_fwhm: false
  model_full_slit: false
  min_frac_prof: 0.05
```

---

## 5. Validation Plan

**Injection grid.** Inject into real KOSMOS sky frames (science frames with sources masked, or offset-sky frames) so that sky lines, fringing and illumination are realistic. Use a Latin hypercube of about 3000 injections over:

- integrated S/N ∈ {3, 4, 5, 6, 8, 10, 15, 30, 100};
- FWHM ∈ {3, 5, 8, 15, 30} px;
- profile ∈ {Gaussian, Moffat β=2.5, exponential disk};
- tilt over 4096 rows ∈ {0, 2, 5, 10, 20} px, plus quadratic curvature;
- type ∈ {continuum, line-only with 1/2/3 lines, continuum + strong lines};
- position: centre, within 15 px of an edge, or 10–30 px from a bright star.

Blank sky-only frames give the false-positive rate. **Metrics**: completeness curves, false positives per frame, trace RMS, zero-point error, fraction of flux removed by the sky, and the distribution of z under the null hypothesis (it must be N(0,1)).

**Baselines** (same frames):

1. Current code, patched only to pass `variance_2d`.
2. pyKOSMOS `findtrace`, from `resources/pykosmos_reference`.
3. PypeIt `objs_in_slit` + `global_skysub`, in a separate conda env with pypeit ≥ 2.0. The harness passes one full-frame slit, our tilt image and our variance.
4. An oracle extraction at the known position, giving the upper bound on S/N.

Agreement with PypeIt on detections should be ≥ 95% at z > 10, and differences must be explained.

**Real frames required** (clarify with the user):

- standard star and faint-galaxy science frames from the same night and setup;
- arcs good enough for tilt tracing;
- one blank or offset sky field;
- one known line-only emitter (HII region or ELG);
- one LSB galaxy with published photometry, for the flux-absorption check;
- one frame with a serendipitous star.

---

## 6. Pre-coding Gates and Draft Tasks

**Spec Kit gates before /implement**:

1. **Constitution amendment (MINOR)**:
   - add `pypeit` (optional, tests only) and `threadpoolctl` (optional) to the allowed packages;
   - clarify under Principle II that PypeIt parameter names take precedence for new config keys, with aliases for old ones.
2. **/speckit.clarify questions**:
   - Is a standard star taken every night and setup?
   - How large are KOSMOS arc-line tilts? If < 0.5 px across the source region, defer `TiltModel`.
   - Should `slit_center_pix` come from a header keyword or from config?
   - Is lowering `snr_thresh` to 5 acceptable given the interactive confirmation step?
   - Can real frames be included in tests (Principle V)?
3. **data-model.md**:
   - `Trace` gains the FR-027 fields and a fixed axis docstring;
   - new `TiltModel`, `SkyModel` (coefficients + V) and `ObjectMask` entities;
   - `Spectrum2D` carries `sky_model`.
4. **contracts/config-schema.yaml**: the §4.7 blocks plus deprecated aliases. **cli-spec.yaml**: `--std-spec1d`, `--manual`.
5. Revise research.md §1 (this text), add §1b on tilts, run /speckit.analyze, and mark T063/T064/T065/T065b superseded.

**Tasks** (tests first; [P] = can run in parallel):

- T200 Constitution amendment and /speckit.clarify record
- T201 Update spec.md US2/FR/SC, research.md §1, data-model.md and contracts
- T202 [P] Extend `tests/fixtures/synthetic_data.py`: real-sky injection, tilt, line-only, exponential disk, CR, edge cases
- T203 [P] Test: z ~ N(0,1) on sky-only frames (|μ| < 0.05, σ = 1 ± 0.05) (SC-104/106)
- T204 [P] Test: global sky residuals and LSB flux absorption ≤ 10% (SC-106, scenario 3)
- T205 [P] Test: completeness and false-positive grid, a small CI subset plus a full `@slow` run (SC-101–104)
- T206 [P] Test: trace refinement RMS, `trace_maxshift` / `trace_maxdev` behaviour (SC-105)
- T207 [P] Test: std crutch, manual, force_center and no-detection paths (scenarios 4–5)
- T208 [P] Test: determinism (scenario 6); integration test that pipeline order is sky → find → extract (fixes the :304/:331 TypeErrors)
- T209 [P] `@pytest.mark.pypeit` oracle harness (skipped if pypeit is absent)
- T220 `src/extraction/noise.py`: §4.1 variance model
- T221 `src/wavelength/tilts.py`: `TiltModel` from arcs (or the documented τ = i fallback)
- T222 `src/extraction/skysub.py`: global b-spline sky with masking and rejection
- T223 `src/extraction/findobj.py`: smash, z, peaks, line pass, extents
- T224 `src/extraction/trace.py`: iterative refinement and crutch logic; remove `detect_traces_cross_correlation` (or keep it as a deprecated baseline)
- T225 std_spec1d loader and same-night std association
- T226 Manual and `force_center_obj` fallbacks, plus quality flags
- T227 `profile.py` / `extract.py`: local sky, Gaussian or b-spline profile with background, iterated Horne
- T228 `pipeline.py`: reorder, pass variance and CR mask, write provenance headers (`TRCSRC`, `DETSNR`, `SNRTHR`)
- T229 Per-object `_obj_trace.png` and smash-histogram QA
- T230 Config loader aliases and deprecation warnings
- T231 Validation report notebook comparing against the baselines; update T057–T062 to read the new `Trace` fields

---

## 7. Risks, Weaknesses, Complementarity

**Risks**:

1. **Top risk: the global sky absorbs extended LSB light.** A spatial polynomial across a 10′ slit can fit a 30 px exponential disk wing. Mitigations: extent-based masks, BIC-limited npoly, `user_regions`, and the SC-102/scenario-3 test. These may still fail for galaxies filling more than 50% of the slit, where only nodding or offset sky (lens C) works.
2. **Arc tilt model is a new dependency** (T221). Without it, the sky residuals at bright lines will be too large to meet SC-106 on red setups.
3. **`find_fwhm` is a single, fixed smoothing width**, so extended sources lose sensitivity: about √(5/30) in z for a 30 px source. The width list helps but adds trials.
4. **The line pass is our own addition**, not PypeIt's. Its thresholds need tuning on real CR-cleaned frames.
5. The std crutch assumes the target's trace shape matches the standard's. Airmass and ADR differences can bend it by a few pixels across 4096 rows.
6. The `snr_renorm` correction can hide a broken noise model. η is therefore logged, and values above 1.5 are flagged.

**Complementarity**:

- A provides the scaffolding the other lenses also need: the noise model, sky model, tilt coordinates, trace and crutch machinery, and PypeIt-compatible outputs.
- **B** can replace the step 4.2.3–4.2.6 statistic with a matched-filter or likelihood-ratio bank that handles trials formally, which addresses risks 3 and 4, while keeping A's sky and trace stages.
- **C** feeds A's existing hooks: acquisition priors into `slit_center_pix` / `manual`, multi-exposure stacks into the smash (more rows, same statistic), and human clicks into `manual` entries. C's nod or offset sky is the remedy for risk 1.
