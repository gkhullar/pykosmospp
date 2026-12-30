# Python API Contract — 002 Faint Trace Detection

Signatures are binding for tasks.md; docstrings carry units and conventions (constitution IV).

## src/conventions.py
```python
SPECTRAL_AXIS = 0; SPATIAL_AXIS = 1
WAVELENGTH_DECREASES_WITH_ROW = True
@dataclass class SlitGeometry: col_min: int; col_max: int; n_rows: int; n_cols: int; plate_scale: float = 0.259
    @classmethod def from_flat(cls, flat: np.ndarray, frac: float = 0.5) -> "SlitGeometry"
    @classmethod def full(cls, shape) -> "SlitGeometry"
    def slit_mask(self) -> np.ndarray   # True outside slit
```

## src/wavelength/tilt.py
```python
@dataclass class TiltModel: ...
    def delta(self, x, y) -> np.ndarray
    def tilt_coordinate(self, x, y) -> np.ndarray
    @classmethod def identity(cls, shape) -> "TiltModel"
def fit_tilt_model(frame: np.ndarray, geometry: SlitGeometry, mask=None, *, order_spat=3, order_spec=2,
                   nlines=25, bin_cols=20, source="arc") -> TiltModel
```

## src/extraction/skymodel.py
```python
def fit_global_sky(data, variance, mask, geometry, tilt=None, *, bspline_spacing=0.6, sky_sigrej=3.0,
                   no_poly=False, sky_spatial_order=2, sky_niter=3, superblock_rows=256,
                   pass_index=0) -> SkyModel
def object_mask(shape, traces_or_candidates, geometry, *, local_maskwidth=4.0, min_halfwidth=6) -> np.ndarray
```

## src/extraction/findobj.py
```python
def collapse_blocks(residual, variance, mask, geometry, *, n_blocks, find_min_max=None, clip_sigma=5.0)
    -> tuple[np.ndarray, np.ndarray, np.ndarray]     # N[b, x], W[b, x], block row centres
def continuum_statistic(N, W, block_rows, geometry, *, mode, widths, max_drift, n_rows, highpass_window,
                        exclude=None) -> ContinuumZ   # z cube (width, drift, x) + zero-drift profiles
def detect_continuum(residual, variance, mask, geometry, cfg, *, sign=+1, exclude=None) -> list[DetectionCandidate]
def detect_lines(residual, variance, mask, geometry, cfg, *, sign=+1) -> list[DetectionCandidate]
```

## src/extraction/tracefit.py
```python
def fit_trace(residual, variance, mask, geometry, cand: DetectionCandidate, cfg, *,
              reference: Trace | None = None) -> Trace
def crutch_trace(residual, variance, mask, geometry, cand, reference: Trace | None, cfg) -> Trace
def load_reference_trace(path) -> Trace; def save_trace_table(traces, path) -> None
```

## src/extraction/findobj_loop.py
```python
def find_objects(inp: FindObjectsInput) -> FindObjectsResult      # S0–S8
def find_objects_single(data, variance, mask=None, *, geometry=None, tilt=None, config=None,
                        reference_trace=None, readnoise=3.7) -> FindObjectsResult
def find_objects_ab(data_a, var_a, data_b, var_b, mask_a=None, mask_b=None, *, geometry=None, tilt=None,
                    config=None, reference_trace=None, readnoise=3.7) -> FindObjectsResult
def measure_dither(residual_ab, variance_ab, mask, geometry, cfg) -> float | None
```

## src/validation/injection.py
```python
def load_sky_template() -> np.ndarray      # 1D sky spectrum per row (e⁻ per px, 1800 s), from fixture
def make_blank_frame(spec: FrameSpec) -> InjectedFrame
def source_model(src: SourceSpec, shape, geometry) -> tuple[np.ndarray, np.ndarray]   # model image (unit amp), x_trace(y)
def scale_to_snr(model_unit, sky_var, target_snr) -> float
def inject(frame: InjectedFrame, sources: list[SourceSpec], seed) -> InjectedFrame
def make_injected_frame(frame_spec: FrameSpec, sources: list[SourceSpec]) -> InjectedFrame
def load_real_frame(path, *, gain=1.4, readnoise=3.7) -> tuple[np.ndarray, np.ndarray, np.ndarray]  # data e⁻, var, mask
def inject_into_real(data, variance, sources, geometry, seed, *, data_b=None, variance_b=None, dither=None) -> InjectedFrame
```

## src/validation/recovery.py
```python
def match(result: FindObjectsResult, frame: InjectedFrame) -> list[InjectionRecord]
def run_grid(grid: dict, detector: Callable[[InjectedFrame], FindObjectsResult], *, tier="fast", seed=0) -> RecoveryTable
def oracle_detector(frame) -> FindObjectsResult; def null_detector(frame) -> FindObjectsResult
FAST_GRID: dict; FULL_GRID: dict
```

## CLI (src/cli.py)
```
kosmos-reduce injection-test --grid {fast,full} --mode {single,ab,both} --detection-mode {pypeit,bank,both}
                             [--real-frame PATH [--real-frame-b PATH]] --output DIR [--seed N]
kosmos-reduce find-objects --input FILE [--input-b FILE] --arc FILE --flat FILE [--config YAML] --output DIR
```
