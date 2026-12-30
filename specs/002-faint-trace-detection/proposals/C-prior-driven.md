# Proposal C — Prior-Driven, Multi-Exposure, Human-in-the-Loop Trace Identification (User Story 2)

**Status**: Draft proposal (one of A/B/C). Does not modify spec.md / research.md / tasks.md.
**Date**: 2026-12-29

## 1. Pitch

For a genuinely faint LSB galaxy, searching all 2048 spatial columns of one frame for "something above noise" is the wrong problem. We already know most of the answer before looking at the pixels: the **trace shape** (tilt/curvature along the spectral axis), which we take from a bright source in the same slit or from the night's standard star; roughly **where** the target sits along the slit (a user hint, a known offset from a reference star, or header offsets); and the frame-to-frame **relative offsets** of a sequence. So the only things we fit for the target are a **spatial offset δ** (and optionally a width w). We fit them on a **registered coadd** of all exposures, under a prior, and the result is labelled honestly as DETECTED, PRIOR_CONFIRMED, FORCED or USER_PLACED. A blind detector still runs, but its job is to *propose candidates*, and the priors decide among them. The interactive viewer becomes a tool for confirming or adjusting a trace, and every human decision is saved as a replayable parameter (Principle III). **Best for**: targeted programmes with known targets (acquisition or blind-offset stars, standard stars on the same night, several exposures per target), where you want an extraction at the right place even below single-frame detectability. **Not best for**: blind searches for serendipitous emitters (lens B is better there).

### What the KOSMOS headers actually provide (checked on `data_tests/science/science.00{25,28}.fits`)

| Prior need | Keyword(s) | Present? |
|---|---|---|
| Target coords | `RA`, `DEC` (sexagesimal strings), `OBJNAME`, `RADECSYS`, `EQUINOX` | Yes |
| Telescope offsets | `ARCOFFX/Y` (deg), `BOREOFFX/Y`, `CALOFFX/Y` | Yes (both frames are identical: ARCOFF = 2.33e-3, 2.38e-3 deg) |
| Slit orientation | `OBJANGLE` (−64.5°), `TELROT`, WCS `CD*` (instrument-plane, ~0.336"/px, CRPIX 530,164) | Proxy only; no explicit slit-PA keyword |
| Slit | `SLIT='2.0-low'`, `DISPERSR` | Yes (width/type, not the boresight column) |
| Nod position | `NODPOS` (read by `ScienceFrame`) | **No.** It does not exist on KOSMOS |
| Guider/acquisition centroid, slit-viewer image link | — | **No** |
| Frame type, timing | `IMAGETYP='Object'`, `EXPTIME=1800`, `DATE-OBS`, `AIRMASS`, `ZD` | Yes |

Consequences: (a) a nod has to be **inferred from changes in ARCOFF/BOREOFF**, not from a keyword. (b) An absolute "where on the detector" prior needs a one-time **boresight-column calibration** from standard stars, because the mapping from header to column is not in the header. (c) Pairing by time proximity alone is dangerous. The two test frames are 35 min apart at the *same* pointing, so the time-proximity rule in `group_ab_pairs` / `ab_subtraction.pairing.match_by_time` would subtract the galaxy from itself. A quick look at the test frames finds two continuum sources about 30 px apart (x≈910→925 and x≈945→951 over rows 200–3800). Each drifts by several px along the spectral axis, and their positions agree to ≲1 px between exposures. Column 215 is a hot/bad column. Frame 0028 has about half the S/N of 0025, so coadd weights matter. This is the exact situation this proposal targets: a brighter in-slit source supplies the trace shape for a fainter neighbour.

---

## 2. Revised User Story 2 (Spec Kit format)

### User Story 2 — Faint Trace Identification Using Priors and Multiple Exposures (Priority: P2)

An astronomer observing LSB galaxies with several exposures per target, a standard star (or a bright source in the slit), and an approximate idea of where the target falls along the slit needs the pipeline to locate the target's trace even when it cannot be seen in any single frame. They also need to know whether each trace was detected, inferred from priors, forced, or placed by a human.

**Why this priority**: The scientific use case is faint targets. Blind single-frame detection fails exactly there. Priors and coadding are what make the extraction both possible and honest.

**Independent Test**: Inject synthetic LSB traces (tilted like the real KOSMOS traces, with sky gradient, CRs and line-only cases) into N = 1–8 registered exposures that include a bright reference source. Measure offset accuracy, completeness and false-label rate with and without priors, and with deliberately wrong priors.

**Acceptance Scenarios**:

1. **Given** 4 exposures in which the target has matched-filter S/N ≈ 3 per frame (undetectable singly) and a standard star from the same night, **When** trace identification runs, **Then** the frames are registered and coadded, the target offset is recovered within 1 px of truth, the trace is labelled DETECTED (coadd TS ≥ τ_det), and its position is propagated to every frame for extraction.
2. **Given** a line-only emitter (no continuum; one or two emission lines), **When** detection runs, **Then** it is found by the incoherent (per-block) statistic without masking emission lines, and labelled DETECTED or PRIOR_CONFIRMED.
3. **Given** a bright serendipitous source in the slit 30 px from the faint target, **When** detection runs, **Then** the bright source becomes the ReferenceTrace (its shape is reused), it is reported as a separate trace, and it is *not* chosen as the target unless it lies within the prior.
4. **Given** no candidate passes even the prior-informed threshold, **When** forced extraction is enabled, **Then** a spectrum is extracted at the posterior or prior position with the reference profile, flagged `TRCMODE='FORCED'`, and its integrated S/N is reported (possibly ≈ 0). It is never labelled detected.
5. **Given** the user drags the trace to a different column in the viewer, **When** they click Accept, **Then** extraction uses the user's δ, the FITS header records `TRCMODE='USER'` with the original and user positions, and the decision is written to `decisions.yaml`. Re-running with `--decisions decisions.yaml` reproduces the identical output non-interactively.
6. **Given** a prior that is wrong by 25 px (5σ_p) and a target at coadd S/N ≥ 8, **When** detection runs, **Then** the true position is recovered (the robust mixture prior) and a `PRIOR_TENSION` warning is logged.

### New or changed functional requirements

- **FR-005 (replaces)**: The system MUST identify target traces by fitting a spatial offset (and optionally a width) relative to a ReferenceTrace, maximizing the likelihood in §4 combined with a position prior. A blind matched-filter detector MUST run on the background-subtracted, trace-aligned data to propose candidates. Emission-line masking MUST NOT be used for detection.
- **FR-005a**: The system MUST build a ReferenceTrace from, in priority order: (1) the brightest in-slit source in the same frame or coadd, (2) a standard-star frame from the same night and setup, (3) a user-supplied polynomial. If none is available, it falls back to a straight trace with a `NO_REFERENCE` flag.
- **FR-005b**: The system MUST group science frames by OBJNAME and setup, compute relative spatial offsets from header offset differences plus a measured flexure shift, coadd them with inverse-variance weighting, detect on the coadd, and propagate positions back to each frame.
- **FR-005c**: The system MUST support forced extraction at a prior, posterior or user position, with explicit flags.
- **FR-005d**: Every trace MUST carry `mode ∈ {DETECTED, PRIOR_CONFIRMED, FORCED, USER}`, together with the prior source, μ_p, σ_p, δ̂ ± σ_δ, TS_coh, TS_inc and the ReferenceTrace provenance, in both the FITS headers and the params file.
- **FR-005e**: Human decisions MUST be saved to a replayable `decisions.yaml`. Batch mode MUST be able to consume it.
- **FR-006 (amend)**: A/B pairs MUST be identified from header offset differences (|Δ along slit| ≥ 2·FWHM). Time proximity alone MUST NOT create a pair.

### Success criteria

- **SC-US2-1**: Offset recovery with a ReferenceTrace: median |δ̂−δ| ≤ 0.5 px and 90th percentile ≤ 1.0 px at coadd matched-filter S/N = 7. Median ≤ 0.25 px at S/N ≥ 20.
- **SC-US2-2**: With σ_p ≤ 5 px, completeness ≥ 90% at single-frame S/N = 3 with N = 4 coadded, compared with ≤ 20% for the single-frame blind detector on the same data.
- **SC-US2-3**: On target-free injections with a prior, the DETECTED+PRIOR_CONFIRMED rate is ≤ 2%.
- **SC-US2-4**: With the prior wrong by 5σ_p and coadd S/N ≥ 8, the target is recovered at its true position in ≥ 90% of trials.
- **SC-US2-5**: Line-only emitter (line S/N = 8, zero continuum): completeness ≥ 90%.
- **SC-US2-6**: On a night with a standard star, ≤ 20% of faint-target frames need manual action. 100% of manual decisions replay to bit-identical 1D output.
- **SC-US2-7**: For a trace that drifts 15 px across the detector, matched-filter S/N loss is ≤ 5% relative to a straight trace.

---

## 3. Revised research.md §1

### 1. Faint Trace Detection Algorithms (revised)

**Challenge**: Locate LSB galaxy traces at single-frame S/N ≲ 3. The traces are tilted by several px along the spectral axis, sit on sky gradients, may be line-only, and may share the slit with brighter sources. Multiple exposures and header metadata are available.

**Options Evaluated**:

1. **Blind cross-correlation on the full-detector collapse** (the current §1 decision)
   - Pros: simple; pyKOSMOS-like.
   - Cons: smears tilted traces; locks onto sky-gradient edges when there is no background removal; the emission mask discards about 90% of pixels and loses line-only galaxies; the large trials factor (~2048/FWHM ≈ 400) forces a high threshold.
   - Ref: pyKOSMOS `findtrace()`.
2. **Matched filter in trace-aligned coordinates** (lens B)
   - Pros: optimal for a known profile; correct noise calibration.
   - Cons: still blind, so the trials factor is unchanged; single-frame only unless combined with coadding.
3. **Reference-trace offset fit with a prior** (PypeIt `use_std_trace`, manual extraction, `force_center_obj`)
   - Pros: 1–2 free parameters; the trials factor drops to about σ_p/FWHM, giving a lower threshold at the same false-alarm rate; tilt is handled exactly.
   - Cons: needs a reference; risk of prior bias.
   - Refs: PypeIt manual extraction and `use_std_trace`; slit edges traced from a pinhole or standard and padded (v2.0+).
4. **Registered 2D coadd before detection** (PypeIt coadd2d; manually identified objects drive the offsets)
   - Pros: √N depth.
   - Cons: needs registration (header offsets + flexure); PSF/transparency changes between frames.
5. **A−B nod template** (PypeIt MMIRS A−B)
   - Pros: removes sky systematics; the ± pair signature is a distinctive template.
   - Cons: no extra depth compared with a 2-frame coadd; no NODPOS on KOSMOS.

**Decision**: Use **Option 3 on top of Option 4**, with Option 2 as the candidate proposer. Option 5 comes later, as an alternative template for nodded data.

**Rationale**: With σ_p = 3 px and FWHM = 5 px there are ~1–2 effective trials instead of ~400. At a false-alarm probability of 10⁻³ per frame, the required significance drops from ≈4.3σ to ≈3.1σ, roughly a factor of 2 in exposure time. Coadding adds √N. Trace-shape reuse is standard PypeIt practice (Principle II).

**Implementation Notes**: Sky is subtracted *before* detection, and the variance and CR mask are always passed (this fixes the diagnosed pipeline.py:304/331 defects). Detection is done in trace-aligned coordinates u = x − x_ref(y). The noise comes from the collapsed statistic itself, not from the per-pixel median variance. The profile center is kept as a float, never truncated with int().

**Alternatives rejected and why**: Per-row centroiding (unusable below S/N ~1 per row). Emission-line masking (removes line-only targets). Treating a pure time-proximity pairing as a nod (would self-subtract same-pointing sequences such as the `data_tests` pair).

**Knock-on changes**: §2 becomes nod detection from offsets, plus the A−B (and A−B−B+A, 3-lobe) template as a *detection* aid. Iterative sky modelling stays for same-pointing sequences. §3 viewer becomes a confirmation/adjustment tool (see §4.6).

---

## 4. Algorithm specification

### 4.1 ReferenceTrace

On the sky-subtracted reference frame (or coadd), find the brightest candidate. Centroid it in spectral blocks of Δy = 64 rows, using a Gaussian plus linear-background fit with float centers. Then fit `x_ref(y) = Σ_k c_k T_k(y)` (Chebyshev, order 2–3) with sigma clipping, and keep its FWHM_ref(y). Valid only if per-block S/N ≥ 10 over at least 60% of rows.

A standard star taken at a different airmass or PA differs by DAR along the slit. In that case allow a linear term: `x(y) = x_ref(y) + δ + γ·(y − y₀)`, so γ becomes a second free parameter.

### 4.2 Offset likelihood

Work in trace-aligned coordinates and split the rows into blocks b. For each block, take the inverse-variance-weighted, CR-masked collapse D_b(u) with variance V_b(u). Model:

  D_b(u) = A_b · P(u − δ; w) + a_b + s_b·u + ε,  ε ~ N(0, V_b)

The local linear background (a_b, s_b) is fitted jointly with A_b. With P̃ the profile after projecting out the background terms:

  F_b(δ,w) = Σ_u P̃ D_b / V_b,  N_b(δ,w) = Σ_u P̃² / V_b

These give two statistics:

- **Coherent** (continuum): TS_coh(δ,w) = (Σ_b F_b)² / Σ_b N_b
- **Incoherent** (line-friendly): TS_inc(δ,w) = Σ_b max(0, F_b)² / N_b

Then TS = max(TS_coh, TS_inc − κ), with κ calibrated so that both statistics have the same null false-alarm rate. The null distribution is calibrated empirically: evaluate TS at random u positions on a source-masked frame. The profile log-likelihood is ΔlnL = TS/2. The width w runs over a grid {FWHM_ref, 1.5×, 2.5×, 4×} to allow for extended galaxies, and is marginalized.

### 4.3 Prior and posterior

The prior on δ is a robust mixture:

  π(δ) = (1−ε)·N(δ; μ_p, σ_p²) + ε·U(slit)

This is what keeps a wrong prior from capturing the answer (scenario 6). Sources for μ_p, highest priority first:

1. `trace_position_hint` (CLI/config), σ_p = user value (default 3 px).
2. `ref_offset_arcsec` from the reference star: μ_p = x_ref + d/0.29, σ_p = 2 px.
3. Pointing model: μ_p = x_bore(slit) + (ΔARCOFF, ΔBOREOFF projected on the slit axis using OBJANGLE/TELROT)/0.29. σ_p comes from the scatter of standard-star calibrations. This source is *later*, not MVP.
4. Relative offsets within a sequence, from header offset differences (σ ≈ 1 px + flexure).

The posterior is ln p(δ|D) = TS(δ)/2 + ln π(δ) + const, evaluated on a 0.1 px grid. Report the MAP, the 68% interval, the likelihood-only peak δ_L, and the prior dominance D = |δ_MAP − δ_L|/σ_δ.

**Labels**:
- DETECTED if TS(δ_MAP) ≥ τ_det = 25.
- PRIOR_CONFIRMED if τ_pri = 9 ≤ TS < 25 and |δ_MAP − μ_p| ≤ 2σ_p. This label always requires either viewer confirmation (interactive mode) or the `PRIOR_CONFIRMED` flag being accepted in batch mode.
- Otherwise go to forced extraction (4.5).
- `PRIOR_TENSION` warning if TS(δ_L) ≥ 25 and |δ_L − μ_p| > 3σ_p.

### 4.4 Registration and coadd

Group frames by (OBJNAME, SLIT, DISPERSR, night). For each frame i:

  Δ_i = Δ_i^hdr + Δ_i^flex

Δ^hdr comes from header offset differences. Δ^flex is the cross-correlation shift of the ReferenceTrace profile, or of the slit-edge profile in the sky if no reference exists; a manual override follows the PypeIt pattern (blank = auto, number = override). Pixels are binned in the u-coordinate (0.5 px sub-bins, so there is no interpolation of the data). Frames are combined with weights w_i ∝ (transparency·seeing factor)/σ²_i, using sigma-clipped means and CR masks. Detection runs on the coadd. Frame positions are δ_i = δ̂ − Δ_i. MVP extracts each frame at δ_i and combines the 1D spectra (T103/T104). 2D-coadd extraction comes later.

**Nods**: if |Δ^hdr| ≥ 2·FWHM, form D = A − ŝB, where ŝ is a sky scale factor. The template is T(u) = P(u−δ) − P(u−δ−Δ_nod). For two pairs, the shift-and-add gives a −1/+2/−1 template. It plugs into the same F_b/N_b statistic as a signed template, without max(0,·) on the lobe sign.

### 4.5 Forced extraction

Extract at δ_MAP (or at μ_p if D > 2, i.e. the result is prior-dominated) with P(w = FWHM_ref). Use optimal extraction plus a boxcar of 2·FWHM. Write the headers `TRCMODE='FORCED'`, QUALFLAG bit `FORCED`, and the integrated S/N, plus a null spectrum: the same extraction at μ_p ± 3·FWHM on empty sky, for comparison. Disabled if `forced.enabled=false`; in that case the frame is skipped (edge-case option c).

### 4.6 Interactive confirmation (redesigns T057–T062)

- **Panels**: the trace-aligned coadd image (not the raw frame); the collapsed profile with TS(δ), prior band and posterior overlaid; and a live box showing δ, w, TS, extraction S/N and mode.
- **Interactions**: click to place δ; drag to adjust; scroll to change w. Buttons: *Accept*, *Force here*, *Reset to likelihood peak*, *Reset to prior*, *Skip*. Candidates from the blind detector are shown as markers, and serendipitous sources can be ticked for extraction (US5).
- **Unbiasing**: the likelihood curve is drawn first. The prior is overlaid only on toggle.
- **Provenance**: Accept writes `TRCMODE='USER'`, `TRCUSRX` (user x at y₀), `TRCAUTOX` (auto x), `TRCUSRW`, `TRCUDATE`, plus a `decisions.yaml` entry (frame, action, x, w, reason, pipeline version).

### 4.7 Configuration

```yaml
trace_detection:
  blind:            {expected_fwhm: 5.0, min_separation: 20, block_rows: 64}
  reference_trace:
    source: auto            # auto | in_frame | standard | polynomial | none
    standard_frame: null
    poly_order: 3
    min_block_snr: 10
    dar_slope_free: auto    # true when reference is from another frame
  priors:
    trace_position_hint: null   # spatial px at y0, or null
    hint_sigma: 3.0
    ref_offset_arcsec: null
    pointing_model: false       # requires boresight calibration (later)
    boresight_column: null
    mixture_eps: 0.1
  thresholds: {ts_detect: 25.0, ts_prior: 9.0, prior_window_sigma: 2.0}
  width_grid_factors: [1.0, 1.5, 2.5, 4.0]
  coadd:
    enabled: true
    flexure_shift: null         # null = auto, number = override (px)
    max_flexure: 5.0
  forced:     {enabled: true, use_prior_if_dominance_gt: 2.0, null_offset_fwhm: 3.0}
  interactive: {show_prior_by_default: false, decisions_file: decisions.yaml}
ab_subtraction:
  pairing: {method: header_offsets, min_nod_fwhm: 2.0}   # replaces match_by_time
```

---

## 5. Validation plan

1. **Injection–recovery** (synthetic, KOSMOS geometry 4096×2048, tilts of 5–15 px, sky gradient, CRs). Grid: S/N ∈ {1, 2, 3, 5, 8, 15} per frame × N ∈ {1, 2, 4, 8} × {continuum, line-only, extended w = 4×FWHM}. Compare the blind single-frame detector, blind on the coadd, and prior + coadd. Outputs: completeness curves, offset error against the Cramér–Rao bound σ_δ ≈ FWHM/(2.35·√TS), and false-label rate on empty injections.
2. **Prior mis-specification**: offset the prior by {0, 1, 2, 3, 5, 10}σ_p, and also scale σ_p by 0.3× (too confident). Measure recovery and the rate of wrong-position PRIOR_CONFIRMED labels; tune ε and τ_pri.
3. **Coadd gain versus N**: check TS ∝ N within 15% on synthetic data. Add registration errors of 0.5–2 px and measure the S/N loss.
4. **Real data**:
   - (a) `data_tests` frames: use the brighter source as the reference for the fainter one. Check that positions agree between 0025 and 0028 (≤ 1 px). Inject fake LSB traces at known δ.
   - (b) **Required new data**: a standard star plus ≥ 3 exposures of a faint target on the same night and setup, ideally with one along-slit nod sequence and one blind-offset acquisition. This is needed for the boresight calibration and the A−B template.
5. **Replay test**: run interactively, save decisions, replay in batch, and diff the FITS outputs.

---

## 6. Pre-coding Spec Kit gates and draft tasks

**Constitution**:
- Amend Principle III so that "human decisions (trace placement, forced extraction) are reduction parameters and MUST be recorded and replayable."
- Add a gate: "no product labelled detected unless TS ≥ τ_det; prior/forced/user modes flagged."
- Principle II is satisfied by citing PypeIt `use_std_trace`, manual extraction and `force_center_obj`.

**data-model.md**:
- New entities:
  - `ReferenceTrace` (source kind, frame, coeffs, FWHM(y), rms, valid rows)
  - `TracePrior` (μ, σ, source, ε)
  - `TraceSolution` (δ, σ_δ, w, TS_coh, TS_inc, mode, dominance, posterior grid)
  - `FrameRegistration` (Δ_hdr, Δ_flex, override)
  - `HumanDecision`
- `ScienceFrame` gains ARCOFFX/Y, BOREOFFX/Y, OBJANGLE, TELROT and a *derived* `nod_position`.
- Fix the Trace docstring axis convention (data[y = spectral, x = spatial]).
- `InteractiveSelection` (§18) becomes `TraceConfirmation`.

**Contracts**:
- config-schema: the block in §4.7.
- cli-spec: `--trace-hint X[:SIGMA]`, `--reference-frame`, `--ref-offset-arcsec`, `--decisions`, `--no-coadd`, `--no-forced`.
- Exit code 5 is kept for cancel.

**Clarify questions for the user**:
1. Are targets acquired via blind offsets from stars, and are those offsets logged?
2. Are standard stars taken with the same slit and rotator angle?
3. Do you nod along the slit, and by how much?
4. Should PRIOR_CONFIRMED require a human in batch mode?
5. Is a 2D coadd a desired output product?
6. What width range should be allowed for extended galaxies?

**Dependencies**:
- First fix the pipeline order defects (sky before detection; pass variance and CR mask).
- Rewrite US5 T094 (offset-based pairing).
- T103/T104 (1D combine) are needed for MVP.
- T096 (multi-trace) consumes the serendipitous-source output.

**MVP**: reference trace, offset fit, hint and relative-offset priors, same-pointing coadd, forced mode, provenance and replay, viewer v1. **Later**: pointing-model prior, A−B/3-lobe template, DAR slope term, 2D-coadd extraction, sky-line flexure.

**Draft tasks (test-first)**:
- T400 [P] Synthetic multi-exposure generator (tilted traces, sky gradient, CRs, line-only, offsets, nods) in tests/fixtures.
- T401 Tests: header offsets → px; nod inference from ARCOFF/BOREOFF; same-pointing frames are not paired. → T402 implementation (models.py, ObservationSet).
- T403 Tests: ReferenceTrace from an in-frame source and from a standard; rms ≤ 0.3 px at S/N 20. → T404 `src/extraction/reference.py`.
- T405 Tests: offset likelihood (F_b, N_b, TS_coh/TS_inc), null calibration, Cramér–Rao comparison. → T406 `src/extraction/offset_fit.py`.
- T407 Tests: prior mixture, posterior, labels, PRIOR_TENSION, mis-specification grid. → T408 `src/extraction/priors.py`.
- T409 Tests: registration and coadd (TS ∝ N, flexure override). → T410 `src/extraction/coadd.py`.
- T411 Tests: forced extraction flags, null spectrum, FITS keywords. → T412 implementation.
- T413 Tests: decisions.yaml write/replay is bit-identical. → T414 `src/io/decisions.py`.
- T415 Headless viewer tests with synthetic mpl events. → T416 `TraceConfirmation` (replaces T057–T062; T066–T068 rewired).
- T417 Pipeline integration (order: calibrate → CR → sky → coadd → fit → extract → combine).
- T418 [later] A−B/3-lobe template. T419 [later] boresight calibration from standards. T420 Real-data validation notebook. T421 Docs.

---

## 7. Risks and weaknesses

- **Confirmation bias (top risk)**: a prior, or a hopeful human, can turn noise into a "trace" at the expected column. Mitigations:
  - the robust mixture prior;
  - TS from the likelihood alone is always reported alongside the posterior;
  - the dominance flag;
  - the viewer shows the likelihood before the prior;
  - PRIOR_CONFIRMED and USER labels propagate to the 1D product;
  - the target-free injection test (SC-US2-3) is a release gate.
- **Missing keywords**: no NODPOS, no guider centroid, no slit-PA keyword, boresight column unknown. The absolute pointing prior is therefore *not* MVP. MVP relies on user hints, reference stars and relative offsets. If a user supplies none of these, C degrades to "B on a coadd".
- **Reference shape mismatch**: DAR between a standard and the target (different airmass or PA), and shape differences between extended and point sources. Handled by the γ term and the width grid, but a strongly asymmetric LSB profile is still mis-modelled.
- **Registration errors** of ≥ 1 px blur the coadd. Transparency and seeing changes (0028 has about half the S/N of 0025) need weights.
- **Complexity**: more state (decisions, registrations) and more data requirements (a standard on the same night). Manual steps cost time in large batches.
- **No real nodded data** to validate §4.4's A−B path yet.

**Complementarity**:
- **A (PypeIt-aligned classical loop)**: provides the iterate-sky/re-trace/extract loop. C slots into A's object-finding step as `use_std_trace` + manual/forced extraction + coadd2d offsets.
- **B (detection theory / matched filter)**: provides the optimally calibrated blind statistic and null distribution. C's TS *is* B's matched filter restricted to a prior-informed, reference-aligned parameter space, so C should reuse B's noise calibration.
- **Recommended combination**: use B as the candidate proposer, C for adjudication, coadding and provenance, and A's loop for final sky and extraction.
