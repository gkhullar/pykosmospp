<!--
SYNC IMPACT REPORT
==================
Version Change: 1.2.0 → 1.2.1
Last Amendment: 2026-12-29

Changes in v1.2.1 (PATCH — corrected measurement, no principle changed):
- IV. KOSMOS Detector Conventions: spatial scale 0.29 → 0.259 arcsec/px (measured by matching
  slit profiles to survey images); slit length ≈6′ → ≈5.3′.
- Same constants (and gain, read noise, saturation) corrected in the 001 and 002 data models
  and contracts. Templates need no change.

---- Previous report (v1.1.0 → v1.2.0, 2026-12-29) ----

Changes in v1.2.0 (MINOR — principles expanded, one principle added):
- II. Spectroscopy Standards Alignment: added "Reference Versions & Upstream Check".
  Reference pipelines are pinned (PypeIt 3.0.x, pyKOSMOS 0.3.8 / specreduce 1.4.x).
  Every new feature must re-check upstream release notes BEFORE /speckit.plan.
  PypeIt 3.0 parameter vocabulary (FindObjPar / SkySubPar / ExtractionPar) is canonical.
- IV. Modular Pipeline Architecture: added "KOSMOS Detector Conventions" (axis order,
  wavelength direction, measured 2026-12-29 from arcs + night-sky lines). Added
  src/validation/ to the structure.
- V. Scientific Validation: injection-recovery is now the MANDATORY independent test
  for any detection or extraction feature. One canonical S/N definition (S/N_opt).
  Real-data fixtures must have human-marked ground truth.
- NEW VII. Test Integrity — No Skipped Tests: skip/skipif/xfail/importorskip and
  commented-out assertions are forbidden; enforced by tests/conftest.py.
- Development Workflow gates updated (upstream check, injection-recovery, no-skip,
  user-story checkpoint must pass its end-to-end test).

Templates Requiring Updates:
✅ plan-template.md - Constitution Check lists all v1.2.0 gates explicitly
✅ spec-template.md - Independent Test requires injection-recovery for detection/extraction
✅ tasks-template.md - Tests are mandatory (not optional); no skips; checkpoints gated
✅ specs/001-galaxy-spec-pipeline/* - US2, research §1/§2 superseded by 002
✅ specs/002-faint-trace-detection/* - created under v1.2.0
✅ .specify/memory/learning-resources-catalog.md - PypeIt 3.0 + pyKOSMOS 0.3.8 references

Follow-up TODOs:
- 001 debt: the 44 skip markers removed under VII surface as honest failures, tracked
  in KNOWN_ISSUES.md until fixed. No release until zero failures (Principle V).
- User to hand-mark ground-truth traces on real KOSMOS frames (002 task T012).

Commit Message:
docs: constitution v1.2.0 — upstream check, detector conventions, injection-recovery, no skipped tests

---- Previous report (v1.0.0 → v1.1.0, 2025-12-22) ----

Changes in v1.1.0 (MINOR):
- Added VI. Learning Resources & Reference Materials section
- Mandates consultation of notebooks/ and resources/ in parent directory
- Specifies when and how to use reference materials during development
- Reinforces physics-first approach with worked examples

Original Principles (unchanged):
- I. Physics-Validated Packages: Mandatory use of established astronomy/physics Python packages
- II. Spectroscopy Standards Alignment: Compliance with pyKOSMOS/PypeIt conventions
- III. Data Provenance & Reproducibility: Full pipeline traceability requirements
- IV. Modular Pipeline Architecture: Independent, testable reduction stages
- V. Scientific Validation: Unit tests must include physics validation cases

Templates Requiring Updates:
✅ plan-template.md - Constitution Check section references all principles
✅ spec-template.md - Functional requirements align with validation needs
✅ tasks-template.md - Task phases respect modular architecture
⚠️  research.md guidance - Should reference learning resources for algorithm selection

Follow-up TODOs:
- Developers should catalog available notebooks and create index if not present
- Consider adding constitution gate: "Consulted relevant notebooks/resources before implementation"

Commit Message:
docs: add Learning Resources section to constitution v1.1.0
-->

# pyKOSMOS Spectroscopic Reduction Pipeline Constitution

## Core Principles

### I. Physics-Validated Packages

All spectroscopic data processing MUST use established, peer-reviewed Python packages that implement validated physics and astronomy algorithms. This ensures scientific correctness and community alignment.

**Mandatory packages:**

- **astropy**: Fundamental astronomy data structures (FITS handling, coordinates, units, time)
- **specutils**: Spectroscopic data manipulation (Spectrum1D objects, line fitting, continuum normalization)
- **scipy**: Signal processing and optimization (filtering, interpolation, curve fitting)
- **numpy**: Numerical array operations (the foundation for all computation)
- **matplotlib**: Visualization following astronomical plotting conventions

**Rationale:** Spectroscopic reduction involves complex physics (wavelength calibration, flux conservation, error propagation). Using battle-tested packages prevents reinvention of validated algorithms and ensures results align with community standards established by pyKOSMOS, PypeIt, and similar pipelines.

**Forbidden:** Custom implementations of wavelength calibration, flux calibration, or cosmic ray rejection without explicit justification and validation against established methods.

### II. Spectroscopy Standards Alignment

Code patterns, terminology, and algorithms MUST align with established spectroscopic reduction pipelines, particularly pyKOSMOS and PypeIt.

**Requirements:**

- Use standard terminology (arc lamps, flat fields, bias frames, trace extraction, wavelength solution)
- Follow FITS header conventions from pyKOSMOS for metadata propagation
- Adopt reduction workflow patterns: calibration → extraction → wavelength → flux → combination
- Document deviations from reference pipelines with scientific justification

**Rationale:** Consistency with established pipelines enables cross-validation of results, simplifies code review by domain experts, and facilitates community adoption. Spectroscopy has well-established best practices that should be preserved.

**Reference Versions & Upstream Check (added v1.2.0):**

- Pinned reference versions: **PypeIt 3.0.x** (object finding, sky subtraction, extraction vocabulary and order of operations) and **pyKOSMOS 0.3.8** / **specreduce 1.4.x** (KOSMOS-specific conventions; `pk.trace` is a wrapper around `specreduce.tracing.FitTrace`).
- Parameter names MUST follow PypeIt 3.0 `FindObjPar`, `SkySubPar` and `ExtractionPar` where an equivalent exists (e.g. `snr_thresh`, `find_fwhm`, `find_trim_edge`, `find_min_max`, `find_negative`, `maxnumber_sci`, `skip_second_find`, `skip_final_global`, `trace_npoly`, `trace_maxdev`, `trace_maxshift`, `trace_min_max`, `use_std_trace`, `bspline_spacing`, `sky_sigrej`, `local_maskwidth`, `boxcar_radius`). KOSMOS-specific extensions MUST be documented as extensions in the feature's config contract.
- **Upstream check gate:** before `/speckit.plan` of any feature, read the release notes of the pinned reference pipelines since the last recorded check, record relevant changes in the feature's research.md ("Upstream Check" section with date and versions), and update `learning-resources-catalog.md`. KOSMOS is not a supported PypeIt instrument (as of 3.0.1); PypeIt is a reference and optional validation oracle, not a runtime dependency.
- Determinism (adopted from PypeIt 3.0): identical inputs, configuration and random seeds MUST give identical outputs (no thread-count or solver-dependent results).

### III. Data Provenance & Reproducibility

Every processed data product MUST carry complete provenance: input files, processing steps, software versions, and parameters. Any scientist must be able to reproduce results from raw data.

**Requirements:**

- Log all reduction parameters (extraction aperture, polynomial orders, sigma clipping thresholds)
- Record software versions (package versions via pip freeze or equivalent)
- Preserve input file paths and timestamps in output FITS headers
- Generate processing logs with timestamps for each reduction stage
- Store parameter files alongside outputs (JSON or YAML format)

**Rationale:** Scientific reproducibility is non-negotiable. Spectroscopic reductions involve subjective choices (polynomial orders, masking regions) that must be documented. Astronomy operates on decade timescales—data reduced today must be reproducible in 2035.

### IV. Modular Pipeline Architecture

The reduction pipeline MUST be decomposed into independent, single-responsibility modules that can be tested, debugged, and executed separately.

**Structure:**

```text
src/
├── calibration/        # Bias, dark, flat field processing
├── extraction/         # Trace identification, optimal extraction
├── wavelength/         # Arc line identification, wavelength solution
├── flux_calibration/   # Standard star flux calibration
├── combination/        # Multi-exposure combining, cosmic ray rejection
├── validation/         # Injection-recovery framework, synthetic KOSMOS frames (added v1.2.0)
└── io/                # FITS I/O, header management
```

**KOSMOS Detector Conventions (added v1.2.0; MUST be used by all modules):**

- Arrays are indexed `data[row, col]`. **Rows = spectral (dispersion) axis** (FITS NAXIS2, 4096 px). **Columns = spatial axis along the slit** (FITS NAXIS1, 2148 px). Dispersion is always vertical ("up–down", north–south on the displayed image).
- **Wavelength DECREASES with increasing row index.** Measured 2026-12-29 on `data_tests/arcs/arc.00{23,27,30}.fits` (red disperser, `SLIT='2.0-low'`): all three arcs cross-correlate with the pyKOSMOS `NeRed2.0-low` template at zero lag without flipping; row 0 ≈ 9030 Å, row 4095 ≈ 4950 Å, dispersion ≈ −1.03 Å/px. Confirmed independently with night-sky lines (5577, 5890, 6300, 6364, 6864, 7341 Å) on `science.0025.fits`. Displayed with `origin='lower'` (ds9 convention) blue is at the top, red at the bottom. Code MUST NOT assume wavelength increases with pixel index; the wavelength solution carries the sign.
- A trace is the spatial (column) position as a function of row: `x_trace(row)`. Trace coordinates are 0-based pixel centres in the untrimmed frame unless a module documents otherwise.
- Illuminated slit region is measured per night from the flat (2025-02-01 data: columns 446–1682, ≈1237 px ≈ 5.3′ at 0.259″/px, scale measured 2026-12-29 against survey images). It MUST NOT be hard-coded.
- Sky/arc lines are curved across the slit (measured 10–18 rows peak-to-peak "smile" across the slit on 2025-02-01). Any sky model that assumes lines are parallel to rows is invalid for single-frame reductions.
- Dither (A/B) offsets are along the spatial axis. KOSMOS headers contain `ARCOFFX/Y`, `BOREOFFX/Y` but no nod-position keyword (`NODPOS` is absent); pairing MUST NOT rely on it.

**Requirements:**

- Each module operates on standard data structures (astropy.nddata.CCDData, specutils.Spectrum1D)
- Modules accept explicit inputs, return outputs (no hidden state)
- Each module has unit tests with sample FITS files
- CLI entry points for each major module

**Rationale:** Spectroscopic reduction is complex (10+ stages). Monolithic scripts are undebuggable. Modular architecture enables incremental development, isolated testing, and allows users to run partial reductions (e.g., reprocess only wavelength calibration).

### V. Scientific Validation

Unit tests MUST include physics validation cases, not just code coverage. Tests verify scientific correctness, not just execution.

**Validation requirements:**

- Wavelength calibration: Synthetic arc lines → RMS residual < 0.1 Å
- Flux calibration: Known standard star → photometric accuracy within 5%
- Cosmic ray rejection: Injected cosmic rays → 95% recovery rate
- Error propagation: Poisson noise → variance matches expectation
- Continuum normalization: Synthetic spectrum → recover true continuum

**Test data:**

- Include minimal real FITS files from APO/KOSMOS (with permission)
- Generate synthetic spectra with known properties
- Test edge cases (faint sources, saturated lines, bad columns)

**Injection-recovery (added v1.2.0; MANDATORY for detection and extraction features):**

- Every user story that detects, traces or extracts sources MUST define its Independent Test as an injection-recovery experiment: synthetic sources with known properties are injected into (a) synthetic KOSMOS frames and (b) real KOSMOS frames at empty slit positions, in both single-frame and A/B-dithered configurations, and the pipeline's recovery is measured.
- Canonical signal-to-noise definition for injections: **S/N_opt = sqrt( Σ_i s_i² / V_i )**, summed over all pixels of ONE exposure, where s_i is the injected model signal (e⁻) and V_i the total pixel variance (sky + source + read noise²). This is the maximum achievable (matched-filter) S/N for that source in that exposure. All completeness thresholds are quoted in S/N_opt.
- Required outputs: completeness vs S/N_opt per source class, false positives per frame (measured on blank frames), position bias and scatter, trace RMS. Success criteria in the spec MUST be stated in these terms.
- Injection experiments MUST be deterministic (fixed seeds) and run in two tiers: a fast tier executed by pytest on every run, and a full grid executed by a CLI command whose results are committed as a report.
- Real-data fixtures used as ground truth MUST carry human-marked truth (positions, classes) recorded in a versioned file. Algorithm output MUST NOT be used as its own ground truth.

**Rationale:** Spectroscopy is physics, not just software. Tests must validate that wavelength solutions are accurate, flux is conserved, and errors are properly propagated. Code that executes without error but produces wrong wavelengths is worse than code that crashes.

## Learning Resources & Reference Materials

Developers implementing spectroscopic reduction features MUST consult the reference materials in the parent directory of the repository for physics background, algorithm details, and worked examples.

**Required reference materials:**

**Jupyter Notebooks:**

- Check `notebooks/` directory for interactive tutorials demonstrating:
  - Wavelength calibration workflows with arc lamp data
  - Flux calibration procedures using standard stars
  - Cosmic ray rejection algorithms with real examples
  - Error propagation through reduction pipeline stages
  - Comparison with pyKOSMOS and PypeIt reference outputs

**Resources Directory:**

- `resources/` contains essential reference materials:
  - Arc line atlases and wavelength calibration references
  - Standard star catalogs and flux calibration data
  - FITS header specifications for APO/KOSMOS
  - Algorithm documentation from published papers
  - Validation datasets with known ground truth

**Usage requirements:**

- BEFORE implementing wavelength calibration: Review notebook examples for algorithm selection and parameter tuning
- BEFORE implementing flux calibration: Consult standard star resources for photometric system details
- DURING testing: Compare outputs against validation datasets in resources
- WHEN debugging: Reference worked examples in notebooks to identify discrepancies
- FOR documentation: Cite specific notebooks/resources that guided implementation decisions

**Rationale:** Spectroscopic reduction is a mature field with established best practices. The notebooks and resources directory contains domain expertise accumulated from prior reductions, published algorithms, and community standards. Reinventing algorithms without consulting these materials risks producing incorrect results. The notebooks serve as living documentation showing how physics translates to code.

## Test Integrity

### VII. No Skipped Tests (added v1.2.0)

A test either runs and passes, or runs and fails visibly. Hiding failures is forbidden.

**Forbidden:** `@pytest.mark.skip`, `@pytest.mark.skipif`, `@pytest.mark.xfail`, runtime `pytest.skip()` / `pytest.xfail()`, `pytest.importorskip()`, `try/except` blocks that turn assertion or API errors into passes or skips, and commented-out assertions.

**Required:**

- `tests/conftest.py` enforces this rule: collection fails if any skip/xfail marker is present, and any runtime skip is reported as a failure.
- A test that cannot pass stays failing and is tracked in `KNOWN_ISSUES.md` with an owner and target task ID. A test may be deleted only when it tests superseded behaviour, and the deleting task MUST name the replacement test.
- Expensive validation (e.g. the full injection-recovery grid) is a CLI command, not a conditionally skipped pytest test.
- A user-story checkpoint in tasks.md is complete only when that story's end-to-end test passes.

**Rationale:** In v0.2.1, 44 skip markers turned 58 tests into silent skips, which hid that the end-to-end pipeline could not run trace detection at all. A skipped test is a false statement of health.

## Technology Stack Constraints

**Language:** Python 3.10+ (required for modern astropy/specutils)

**Core dependencies (MUST use these):**

- astropy >= 5.3
- specutils >= 1.10
- scipy >= 1.10
- numpy >= 1.23
- matplotlib >= 3.6

**Allowed for specific needs:**

- photutils (for aperture photometry, trace finding)
- ccdproc (for CCD image calibration workflows)
- pandas (for tabular data like line lists)
- pyyaml (for configuration files)

**Testing:** pytest with astropy-pytest-plugins

**Forbidden without justification:**

- Web frameworks (Flask, Django) — this is a reduction pipeline, not a web service
- Heavy ML frameworks (TensorFlow, PyTorch) — unless for specific feature extraction justified in research.md
- Custom FITS readers — use astropy.io.fits exclusively

## Development Workflow

### Constitution Gates

**Pre-implementation (during /speckit.plan):**

- [ ] All dependencies listed in plan.md are from approved package list
- [ ] No custom wavelength/flux algorithms without explicit justification
- [ ] Modular architecture matches principle IV structure
- [ ] Upstream check recorded in research.md (principle II; date + PypeIt/pyKOSMOS versions read)
- [ ] KOSMOS Detector Conventions restated in plan.md and respected by data-model.md (principle IV)
- [ ] Every detection/extraction user story has an injection-recovery Independent Test with S/N_opt-based success criteria (principle V)
- [ ] Real-data ground-truth fixtures identified and their human marking scheduled (principle V)
- [ ] Relevant notebooks/resources consulted and cited (principle VI)

**Pre-commit (during /speckit.implement):**

- [ ] Each module has physics validation tests (principle V)
- [ ] FITS headers include provenance fields (principle III)
- [ ] Code follows terminology from pyKOSMOS/PypeIt (principle II)
- [ ] Zero skipped/xfailed tests; full suite run before commit (principle VII)
- [ ] Fast injection-recovery tier passes for affected stories (principle V)
- [ ] Results deterministic for fixed inputs and seeds (principle II)

**Violation handling:**

- Minor violations (non-standard terminology): Document in code comments, fix in next refactor
- Major violations (custom wavelength calibration): BLOCK until justified in research.md with validation plan
- Critical violations (no provenance): BLOCK until corrected

### Simplicity Principle

Start with the simplest scientifically valid approach:

- Use specutils.fitting for line fitting (don't write custom Gaussian fitters)
- Use scipy.ndimage for image operations (don't implement custom convolutions)
- Use ccdproc for standard CCD reduction (don't reimplement bias subtraction)

Only add complexity when scientific requirements demand it, with explicit justification in plan.md Complexity Tracking section.

## Governance

This constitution supersedes all other development practices for the pyKOSMOS spectroscopic reduction pipeline.

**Amendment Process:**

1. Proposed changes documented with scientific rationale
2. Constitution version incremented per semantic versioning:
   - MAJOR: Remove/redefine core principles
   - MINOR: Add new principle or expand existing
   - PATCH: Clarify wording, fix ambiguities
3. All dependent templates (plan, spec, tasks) updated for consistency
4. Sync Impact Report generated documenting cascade effects

**Compliance Reviews:**

- `/speckit.analyze` verifies spec.md, plan.md, tasks.md against constitution
- Constitution violations flagged as CRITICAL require explicit justification or remediation
- Principle reinterpretation not permitted—amendments must be formal

**Runtime Guidance:**

- See `.github/copilot-instructions.md` for AI assistant guidance aligned with these principles
- Constitution principles take precedence over convenience or development speed
- When in doubt, reference pyKOSMOS or PypeIt as canonical examples

**Version**: 1.2.1 | **Ratified**: 2025-12-22 | **Last Amended**: 2026-12-29
