# Feature Specification: Faint Trace Detection for KOSMOS Long-Slit Spectra

**Feature Branch**: `002-faint-trace-detection`
**Created**: 2026-12-29
**Status**: Draft (planning complete, implementation pending)
**Constitution**: v1.2.0
**Supersedes**: 001 User Story 2 (Faint Trace Identification), 001 research.md §1 (trace detection) and §2 (AB subtraction, detection-relevant part), 001 tasks T057–T068, T065b, T092–T095, T123. See plan.md "Supersession Map".
**Input**: User description: "Faint trace detection is big enough to be its own step. Two test cases: a faint continuum galaxy, and an emission-line blob whose trace runs north–south (along the dispersion axis) with noisy or undetected continuum. Make injection-recovery a critical part of the independent test. Do a preliminary trace detection, then sky subtraction, then a final iterative trace detection to confirm. A/B dithering is common, so blank sky exists at the trace location in the other frame. Galaxies (small lensed arcs) never exceed 20–30% of the slit, which is very long."

## Clarifications

### Session 2026-12-29

- Q: What are the target classes? → A: (1) faint continuum galaxy (compact lensed arc, a few to ~20 px wide); (2) emission-line blob with noisy/undetected continuum, whose trace runs along the dispersion axis.
- Q: How is success judged? → A: Injection-recovery is the critical part of the Independent Test, run on synthetic and real frames, single and A/B-dithered.
- Q: Order of operations? → A: preliminary trace detection → sky subtraction (objects masked) → final iterative trace detection that confirms candidates. This matches PypeIt 3.0 (research.md §2).
- Q: Dispersion direction? → A: Always vertical (rows). Confirmed from data: wavelength decreases with row index (row 0 ≈ 9030 Å, row 4095 ≈ 4950 Å, red disperser). See constitution IV.
- Q: Source extent vs slit? → A: Sources occupy ≤ 20–30% of the slit; the illuminated slit is ≈1237 px (≈5.3′) and lensed arcs are tiny. A global sky model with low-order spatial terms will not absorb source flux.
- Q: Dithering? → A: A/B dithering along the slit is common, including injection tests. In an A−B difference, the B frame provides blank sky at the A trace position and vice versa; the negative image is a confirmation signal.
- Q: Should Proposal A (PypeIt loop) and Proposal B (matched-filter bank) be separate stories? → A: No. One detection statistic with two configurations; PypeIt-style detection is the single-width special case of the bank. The injection-recovery benchmark chooses the default (research.md Decision D4).
- Q: Proposal C trace drift modelling (DAR slope)? → A: Not in scope. Neither pyKOSMOS (`pk.trace` → `specreduce.FitTrace`: binned Gaussian centroids + spline) nor PypeIt (`use_std_trace` crutch, offset only) models a differential-refraction slope. Reference-trace crutches shift the shape by an offset only (research.md D6).

## User Scenarios & Testing *(mandatory)*

Every story's Independent Test is an injection-recovery experiment (constitution V). Source strength is always quoted as **S/N_opt** (matched-filter S/N of the injected source in one exposure).

### User Story 1 - Injection-Recovery Framework (Priority: P1)

As an astronomer, I need to know the detection limits of the pipeline for my targets before I trust any detection or non-detection. The pipeline can inject synthetic faint continuum galaxies and emission-line blobs into synthetic or real KOSMOS frames, single or A/B-dithered, run trace detection, and report completeness, false positives and position accuracy.

**Why this priority**: It is the yardstick for every other story. Without it, "works on faint galaxies" cannot be verified, and the A-vs-B detector choice cannot be made.

**Independent Test**: Inject sources with known S/N_opt into a blank synthetic frame and recompute S/N_opt from the injected model and variance; it must match the requested value within 2%. Run the harness with a trivial oracle detector (returns injected positions) and confirm completeness = 100% and false positives = 0; run with a null detector and confirm completeness = 0%.

**Acceptance Scenarios**:

1. **Given** a configuration of source class, S/N_opt, FWHM, trace drift, position and dither offset, **When** the harness builds a synthetic KOSMOS frame (4096×2148, wavelength decreasing with row, curved sky lines, Poisson + read noise), **Then** the injected source has the requested S/N_opt within 2% and the frame obeys the KOSMOS Detector Conventions.
2. **Given** a real KOSMOS science frame and a list of empty slit positions, **When** sources are injected, **Then** they are added in electrons with matching Poisson noise and the injection log records position, S/N_opt, class and seed.
3. **Given** dithering is enabled with offset Δ, **When** the harness builds an A/B pair, **Then** the source lies at x in A and x+Δ in B with independent noise, and the sky differs between exposures by a configurable sky-line variability.
4. **Given** a detector configuration and a grid, **When** the harness runs, **Then** it reports completeness per cell, false positives per frame (measured on blank frames), position bias/scatter and trace RMS, as a CSV table and a completeness plot, deterministically for fixed seeds.
5. **Given** the fast tier, **When** pytest runs, **Then** the fast grid finishes in ≤120 s and is never skipped.

---

### User Story 2 - Faint Continuum Galaxy Detection and Tracing (Priority: P1) 🎯 MVP

As an astronomer observing faint lensed arcs, I need the pipeline to find a faint continuum trace that is invisible by eye, model and remove the sky around it, re-detect it to confirm, and fit its trace along the dispersion axis, in single frames and A/B pairs.

**Why this priority**: Faint continuum galaxies are the primary science case and the current detector fails on them (it locks onto the sky gradient).

**Independent Test**: Injection-recovery grid for class `continuum` (S/N_opt 3–30, FWHM 3–20 px, drift 0–20 px, single and A/B) on synthetic frames and on real frame `science.0025.fits` at empty positions. Pass = SC-001, SC-003, SC-004, SC-005.

**Acceptance Scenarios**:

1. **Given** a single sky-dominated frame with a compact continuum source at S/N_opt ≥ 8, **When** object finding runs, **Then** the preliminary pass proposes it, the sky is refit with it masked, and the final pass confirms it at the injected position within max(2 px, 0.5·FWHM).
2. **Given** an A/B pair, **When** object finding runs on A−B, **Then** a positive trace at x and a negative trace at x+Δ are found, and the positive trace is CONFIRMED only if its negative counterpart is present at the measured dither offset.
3. **Given** a frame with a sky-brightness gradient along the slit and curved sky lines, **When** object finding runs, **Then** no candidate is reported at slit edges or gradient features (the failure of the v0.2.1 detector).
4. **Given** a confirmed source with S/N_opt ≥ 10, **When** the trace is fit, **Then** the trace RMS versus the injected trace is ≤ 1.0 px; **Given** a source too faint to trace directly, **Then** the trace shape is borrowed from a reference trace (standard star, or the brightest confirmed source in the frame) shifted by a fitted offset, and the trace is flagged with its method.
5. **Given** two sources 30 px apart (as in `science.0025.fits`), **When** object finding runs, **Then** both are reported as separate candidates.

---

### User Story 3 - Emission-Line Blob Detection (Priority: P1)

As an astronomer, I need the pipeline to find an emission-line source whose continuum is undetected: a compact blob in the 2D frame (spatially compact, a few to tens of rows along the dispersion axis), and to define its trace along the dispersion axis through the blob.

**Why this priority**: The second user test case. A continuum-only detector collapses all rows and dilutes a line that covers ~1% of rows; line-only sources need their own search channel.

**Independent Test**: Injection-recovery grid for class `line_blob` (line S/N_opt 4–30, spatial FWHM 3–12 px, spectral FWHM 2–15 rows, continuum S/N_opt ≤ 2, single and A/B, line placed on and off bright sky-line rows). Pass = SC-002, SC-004.

**Acceptance Scenarios**:

1. **Given** a blob with line S/N_opt ≥ 10 and no detectable continuum, **When** object finding runs, **Then** the line channel reports a candidate with spatial position within max(2 px, 0.5·FWHM) and row centre within max(3 rows, spectral FWHM).
2. **Given** a blob placed on a bright curved sky line, **When** object finding runs in single-frame mode, **Then** the sky model (with tilt) removes the sky line well enough that the blob is still recovered and sky-line residuals do not produce false blobs beyond SC-004.
3. **Given** an A/B pair, **When** object finding runs, **Then** the blob is CONFIRMED only if a negative blob appears at the same row and at x+Δ.
4. **Given** a cosmic-ray hit (sharp, 1–3 px), **When** object finding runs, **Then** it is not reported as a line blob (rejected by mask, profile-width test and, in A/B, the missing negative counterpart).
5. **Given** a confirmed blob, **When** the trace is built, **Then** it passes through the blob centroid with a shape from the reference trace (or slit-parallel if none, flagged), and the candidate carries its spectral window (row range) for downstream extraction.

---

### User Story 4 - Fallbacks and Provenance for Undetected Targets (Priority: P2)

As an astronomer, when my target is not detected, I need a documented, reproducible outcome: an upper limit on detectability, and optionally a forced trace at a position I provide (or the expected position from the dither and a reference source), clearly flagged in outputs.

**Why this priority**: Faint-target programmes routinely produce non-detections; silent skipping or unflagged forced traces corrupt science.

**Independent Test**: Inject sources at S/N_opt 1–3 (below threshold) and blank frames; verify that the result reports "no detection" with the best z and position, that `manual` positions (PypeIt `spat:spec:fwhm` syntax) produce traces flagged `MANUAL`, and that every trace's method and status appear in the output FITS header and the per-frame decisions log.

**Acceptance Scenarios**:

1. **Given** no candidate passes the threshold, **When** object finding finishes, **Then** the result records `status=NO_DETECTION`, the highest z with its position and width, and the frame is not silently dropped.
2. **Given** a `manual` entry in config, **When** object finding runs, **Then** a trace is created at that position (shape from reference trace if available), flagged `trace_method=manual`, and it does not count against `maxnumber_sci` (PypeIt semantics).
3. **Given** any trace, **When** outputs are written, **Then** headers record `TRCMETH` (direct / std_crutch / bright_crutch / slit_parallel / manual), `TRCSTAT` (CONFIRMED / CANDIDATE / MANUAL), detection z, channel, and pass history.

---

### User Story 5 - Interactive Confirmation Viewer (Priority: P3)

As an astronomer, I want to review candidates (confirmed and sub-threshold) on the sky-subtracted 2D frame and collapsed z-profile, accept or reject them, or place a manual trace, with my decisions recorded.

**Why this priority**: Useful, but only after detection is reliable (it replaces 001 T057–T062). Not part of the MVP.

**Independent Test**: Drive the viewer programmatically (non-interactive backend) with simulated clicks on an injected frame; verify selections and manual placements are returned and written to the decisions log.

**Acceptance Scenarios**:

1. **Given** a result with candidates, **When** the viewer opens, **Then** it shows the residual image, traces coloured by status, and the z-profile with thresholds.
2. **Given** a user rejects a candidate or places a manual trace, **When** they accept, **Then** the returned selection and the decisions log reflect it.

### Edge Cases

- **Source at slit edge**: candidates within `find_trim_edge` of the illuminated edges are discarded (PypeIt semantics).
- **Two sources closer than 2·FWHM**: reported as one candidate with a `blended` flag.
- **A/B offset unknown or zero**: if header offsets are identical (as in `data_tests/science/science.0025/0028`), frames are not paired; a warning explains why. A measured dither from bright sources overrides headers.
- **Negative counterpart falls off the slit**: positive candidate kept as CANDIDATE (not CONFIRMED) with flag `pair_offslit`.
- **Line blob on the strongest sky lines (5577, 6300)**: higher variance lowers z naturally; residual-dominated rows are flagged, not silently masked.
- **Cosmic rays**: masked upstream; additional profile-width veto (FWHM < 1.5 px rejected) in the line channel.
- **Extended source wider than 30% of slit**: out of scope (user statement); flagged if a candidate's best width exceeds 30% of slit length.
- **No standard-star trace and no bright source**: crutch falls back to slit-parallel (straight) trace, flagged.
- **Tilt model fit fails (weak arc lines)**: fall back to tilt measured from sky lines in the science frame; if both fail, CriticalPipelineError for single-frame mode (A/B mode can proceed, flagged).

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST implement object finding as an explicit, logged sequence: (S1) preliminary sky model with no object mask → (S2) preliminary detection → (S3) object mask from candidates → (S4) sky model with objects masked → (S5) final detection, repeated S3–S5 until the candidate set is stable or `max_find_iter` is reached → (S6) confirmation → (S7) trace fitting. `skip_second_find=True` reduces to a single pass (PypeIt semantics).
- **FR-002**: The system MUST support single-frame mode and A/B difference mode. In A/B mode the input is D = A − B with V = V_A + V_B and combined masks; the sky model fits residual sky in D, and `skip_final_global` defaults to True (PypeIt semantics for difference imaging).
- **FR-003**: A/B pairs MUST be defined explicitly in config or inferred from header offset differences (`ARCOFFX/Y`, `BOREOFFX/Y`) plus plate scale. The dither offset MUST come from config or headers; positive/negative pairs in the data only refine it (±5 px). A dither measured from the data alone is off by default (real-frame test: coincidental pairs of different variable sources gave spurious offsets). `NODPOS` MUST NOT be required.
- **FR-004**: Detection MUST operate on sky-subtracted residuals with a propagated variance, using one statistic family: inverse-variance-weighted collapse in spectral blocks, matched filtering with a bank of spatial widths (`find_fwhm` scalar or list) and a drift search, combined across blocks. A single width with zero drift MUST reproduce PypeIt-style detection.
- **FR-005**: Detection significance MUST be expressed as z (Gaussian-equivalent), optionally renormalised by the robust scatter of off-source z (`z_renormalize`). The applied scale MUST be recorded and flagged if > 1.5.
- **FR-006**: The system MUST run a line channel that searches the residual image with 2D kernels (spatial widths × spectral widths) for compact blobs, with its own threshold (`line_snr_thresh`), a minimum-width veto, and spectral-window output.
- **FR-007**: In A/B mode, a positive candidate MUST be CONFIRMED only if a negative candidate exists at x+Δ (±tolerance) consistent in significance; otherwise it remains CANDIDATE. `find_negative` defaults to True in A/B mode.
- **FR-008**: In single-frame mode, a candidate MUST be CONFIRMED only if it passes `snr_thresh` in the final pass after the sky was refit with that candidate masked.
- **FR-009**: The sky model for single frames MUST account for curved sky lines via a tilt model fitted from arc frames (fallback: science-frame sky lines), and fit a b-spline along the tilt-corrected spectral coordinate (`bspline_spacing`) with a low-order spatial polynomial (`sky_spatial_order`, disabled by `no_poly`) and sigma rejection (`sky_sigrej`).
- **FR-010**: Trace fitting MUST use block centroids from the matched filter with a Legendre fit (`trace_npoly`, reduced automatically when few blocks are usable), rejection (`trace_maxdev`), step limit (`trace_maxshift`) and range (`trace_min_max`). When direct tracing fails quality checks, the trace MUST use a reference shape (`use_std_trace` → standard-star trace file; else brightest direct-traced source in the frame; else slit-parallel) shifted by a fitted offset only.
- **FR-011**: The system MUST honour `find_trim_edge`, `find_min_max`, `maxnumber_sci` (positives and negatives counted separately) and `manual` (not counted against maxnumber).
- **FR-012**: Every result MUST record per candidate: id, sign, channel, x at reference row, row window (line channel), best width, z per pass, status, pair id, flags; per trace: method, Legendre coefficients and domain, RMS, blocks used, reference trace id, offset. These MUST be written to FITS headers/tables and a per-frame YAML log (constitution III).
- **FR-013**: The system MUST provide an injection-recovery harness (User Story 1) as a Python API, a CLI subcommand `kosmos-reduce injection-test`, and a fast pytest tier.
- **FR-014**: The system MUST produce a QA plot per frame: residual image with traces, z-profile per pass with thresholds, and per-trace fit (PypeIt `obj_trace.png` analogue).
- **FR-015**: All randomness MUST be seeded; identical inputs, config and seed MUST give identical candidate lists and traces.
- **FR-016**: The pipeline (001 `PipelineRunner`) MUST call the new object-finding entry point with variance and masks, subtract the returned sky model, and pass variance to profile fitting (fixes pipeline.py:304 and :331).
- **FR-017**: Configuration MUST use PypeIt 3.0 names where equivalents exist; KOSMOS extensions are listed in contracts/findobj-config.yaml. Old 001 keys (`trace_detection.min_snr`, `expected_fwhm`, `max_traces`) MUST be accepted as deprecated aliases with a warning.

### Key Entities

- **ObjectFindingInput**: residual-ready frame(s): data (e⁻), variance, mask, illuminated slit range, mode (single | ab), dither offset, tilt model, optional reference trace.
- **TiltModel**: row offset of constant-wavelength curves as a function of (column, row); fitted from arcs; RMS.
- **SkyModel**: 2D model image, mask used, parameters, pass number.
- **DetectionCandidate**: one positive or negative detection in one channel, with significance history and status.
- **Trace** (extended from 001): adds method, status, sign, Legendre coefficients, RMS, reference id, offset, spectral window.
- **FindObjectsResult**: candidates, traces, final sky model, per-pass log, z-profiles, config snapshot, provenance.
- **InjectionSpec / InjectionRecord / RecoveryTable**: injection configuration, per-injection outcome, aggregated completeness.

## Success Criteria *(mandatory)*

All criteria are measured by the injection-recovery harness (constitution V). "Recovered" = a CONFIRMED candidate within max(2 px, 0.5·FWHM) of the injected position at the reference row (and, for blobs, within max(3 rows, spectral FWHM) of the line centre).

- **SC-001**: Continuum, compact (FWHM 3–8 px), single frame: completeness ≥ 90% at S/N_opt = 8 and ≥ 50% at S/N_opt = 6.
- **SC-002**: Line blob (continuum S/N_opt ≤ 2), single frame: completeness ≥ 90% at line S/N_opt = 10, including blobs on sky-line rows.
- **SC-003**: A/B mode (both classes): completeness ≥ 90% at S/N_opt = 8 (continuum) and 10 (line) per positive image, with the negative counterpart identified for ≥ 95% of recovered sources.
- **SC-004**: False positives (CONFIRMED, not injected, not a known real source): ≤ 0.1 per frame on blank synthetic frames in each mode, and on real frames with known sources masked.
- **SC-005**: Position accuracy at S/N_opt = 20: |bias| ≤ 0.3 px, scatter ≤ 0.5 px; trace RMS vs injected trace ≤ 1.0 px at S/N_opt = 10 (direct or crutch).
- **SC-006**: Determinism: two runs with identical inputs and seeds produce identical outputs.
- **SC-007**: Runtime: full object-finding loop ≤ 60 s per 4096×2148 frame on a laptop; fast injection tier ≤ 120 s.
- **SC-008**: Test integrity: zero skipped or xfailed tests in the suite (constitution VII).
- **SC-009**: Regression: on the v0.2.1 failure case (tilted trace with sky gradient, research.md §1), the new detector recovers the source at S/N_opt ≥ 10 where the old one did not.

## Assumptions

- Input frames are bias-subtracted, flat-fielded, in electrons, with a variance array and cosmic-ray mask (001 calibration).
- The illuminated slit range and an arc frame for the tilt model are available per night.
- Sources occupy ≤ 30% of the slit length.
- No standard-star trace is available (Q-OPEN-1, answered 2026-12-29); the bright-source crutch supplies the trace shape. A standard trace is used if one is provided.
- Dither offsets are along the slit and larger than ~3×FWHM.

## Out of Scope

- Optimal extraction, local sky subtraction during extraction, 1D coadding (remain in 001, consuming 002 traces).
- Multi-exposure 2D coadding before detection (Proposal C idea; candidate for a future feature 003).
- Differential-refraction slope fitting of crutch traces.
- Sources wider than 30% of the slit; IFU or multi-slit modes.
