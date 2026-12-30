# Phase 1: Data Model — Faint Trace Detection (002)

All coordinates follow the KOSMOS Detector Conventions (constitution IV): `data[row, col]`, rows spectral (λ decreasing with row), columns spatial; 0-based pixel centres in the untrimmed frame. Fluxes in electrons.

## 1. SlitGeometry (`src/conventions.py`)

| Field | Type | Description |
|---|---|---|
| `col_min`, `col_max` | int | illuminated slit columns (inclusive), measured from flat |
| `n_rows`, `n_cols` | int | frame shape |
| `plate_scale` | float | arcsec/px along slit (0.259) |

Method: `SlitGeometry.from_flat(flat, frac=0.5)` (columns where median flat > frac × p95 of the central-rows profile; largest contiguous run).

## 2. TiltModel (`src/wavelength/tilt.py`)

| Field | Type | Description |
|---|---|---|
| `coeffs` | ndarray (order_spat+1, order_spec+1) | 2D Legendre coefficients of Δrow(x, y) |
| `x_domain`, `y_domain` | (float, float) | Legendre domains |
| `x_ref` | float | reference column (slit centre) where Δrow = 0 |
| `rms` | float | fit RMS (rows) |
| `n_lines`, `source` | int, str | lines used; "arc" or "sky" |

Methods: `delta(x, y)`; `tilt_coordinate(x, y) = y − delta(x, y)`; `identity(shape)` (no tilt, for tests).

## 3. SkyModel (`src/extraction/skymodel.py`)

| Field | Type | Description |
|---|---|---|
| `model` | ndarray (rows, cols) | sky (or residual sky) model, e⁻ |
| `mask_used` | ndarray bool | pixels excluded from the fit (objects, bad, outside slit) |
| `pass_index` | int | loop pass that produced it |
| `params` | dict | bspline_spacing, spatial order, n_iter, rejected fraction |

## 4. DetectionCandidate (`src/extraction/findobj_types.py`)

| Field | Type | Description |
|---|---|---|
| `cand_id` | int | unique within result |
| `sign` | +1 / −1 | negative = B-image trace in A−B |
| `channel` | "continuum" / "line" | detecting channel |
| `x_ref` | float | column at `y_ref` |
| `y_ref` | float | reference row (continuum: middle of `find_min_max`; line: blob centre) |
| `drift` | float | end-to-end drift of the detection track (px) |
| `fwhm` | float | best kernel FWHM (px) |
| `fwhm_spec` | float or None | best spectral FWHM (rows), line channel |
| `row_window` | (int, int) or None | line channel spectral window |
| `z` | float | significance in the latest pass |
| `z_history` | list[float] | z per pass |
| `z_pair` | float or None | combined A/B significance |
| `pair_id` | int or None | counterpart candidate id |
| `status` | "CONFIRMED" / "CANDIDATE" / "REJECTED" | after S6 |
| `flags` | list[str] | e.g. `blended`, `edge`, `pair_offslit`, `wide`, `cr_veto`, `z_scale_high` |

## 5. Trace (extends 001 `src/models.py: Trace`; backward compatible)

Existing fields kept: `trace_id`, `spatial_positions` (x for every row), `spectral_pixels` (row indices), `snr_estimate` (= z), `spatial_profile`, `wavelength_solution`, `user_selected`.

| New field | Type | Description |
|---|---|---|
| `sign` | +1/−1 | |
| `status` | str | CONFIRMED / CANDIDATE / MANUAL |
| `trace_method` | str | direct / std_crutch / bright_crutch / slit_parallel / manual |
| `legendre_coeffs`, `legendre_domain` | ndarray, (float, float) | x(row) fit |
| `rms` | float | weighted RMS of block centroids about the fit (px) |
| `n_blocks_used` | int | |
| `reference_trace_id` | int or None | crutch source |
| `offset` | float | crutch offset (px) |
| `fwhm` | float | spatial FWHM (px) |
| `channel`, `row_window` | str, tuple or None | from candidate |
| `candidate_id` | int | link to DetectionCandidate |

## 6. FindObjectsInput / FindObjectsResult (`src/extraction/findobj_types.py`)

**FindObjectsInput**: `data`, `variance`, `mask` (True = bad), `geometry: SlitGeometry`, `mode` ("single" | "ab"), `data_b`, `variance_b`, `mask_b` (A/B only), `tilt: TiltModel | None`, `reference_trace: Trace | None`, `readnoise` (e⁻), `config: FindObjConfig`, `seed`.

**FindObjectsResult**:

| Field | Type | Description |
|---|---|---|
| `candidates` | list[DetectionCandidate] | all, any status |
| `traces` | list[Trace] | CONFIRMED + MANUAL (+ CANDIDATE if `keep_candidates`) |
| `sky` | SkyModel | final |
| `residual` | ndarray | input − final sky |
| `variance` | ndarray | final variance used |
| `passes` | list[dict] | per pass: n candidates, ids, z, sky params, z_scale per width |
| `z_profiles` | dict | per pass: zero-drift z(x) for each width (QA) |
| `dither_offset` | float or None | used Δ and its source ("config" / "measured" / "header") |
| `status` | "DETECTED" / "NO_DETECTION" | |
| `best_z`, `best_x` | float | highest z (even if below threshold) |
| `config` | dict | snapshot |
| `log` | list[str] | human-readable step log |

Methods: `to_header_cards()`, `to_table()` (astropy Table of traces), `to_yaml(path)`.

## 7. FindObjConfig (`src/extraction/findobj_types.py`)

Dataclass mirroring contracts/findobj-config.yaml sections `findobj`, `trace`, `skysub`, `ab`; `FindObjConfig.from_dict(d)` handles deprecated 001 aliases.

## 8. Injection entities (`src/validation/injection.py`, `recovery.py`)

**SourceSpec**: `cls` ("continuum" | "line_blob"), `x0`, `fwhm`, `drift` (HALF excursion: x(y) = x0 + drift·u + curvature·u², u ∈ [−1, 1]; end-to-end = 2·drift, whereas `DetectionCandidate.drift` and `findobj.max_drift` are end-to-end), `curvature`, `snr_opt`, `y_line`, `fwhm_spec`, `cont_snr_opt` (line_blob continuum), `spectral_slope`.

**FrameSpec**: `shape`, `col_min`, `col_max`, `sky_level_scale`, `smile_rows`, `readnoise`, `gain`, `mode` ("single" | "ab"), `dither` (px), `sky_line_var` (fractional rms between A and B), `seed`.

**InjectedFrame**: `data`, `variance`, `mask`, (`data_b`, `variance_b`, `mask_b`), `sources` (list[SourceSpec] with realised amplitude and model trace x(y)), `tilt` (true TiltModel), `geometry`.

**InjectionRecord**: per source: spec fields + `recovered` (bool), `matched_cand_id`, `dx`, `dy`, `z`, `trace_rms`, `neg_found` (A/B).

**RecoveryTable**: rows of InjectionRecord + per-frame false-positive counts; methods `completeness(group_by)`, `false_positives_per_frame()`, `position_stats()`, `to_csv()`, `plot()`.
