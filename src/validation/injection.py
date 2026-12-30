"""
Synthetic KOSMOS frames and source injection (002 User Story 1, tasks T016/T017).

Per specs/002-faint-trace-detection/research.md §8 (decision D9),
data-model.md §8 and contracts/python-api.md.

KOSMOS Detector Conventions (constitution IV, ``src/conventions.py``)
------------------------------------------------------------------------
* ``data[row, col]``; rows = spectral axis (wavelength DECREASES with row),
  columns = spatial axis along the slit.
* A trace is ``x_trace(row)`` (column as a function of row).
* All fluxes are electrons (e-) per pixel for one exposure.

Source strength
---------------
S/N_opt = sqrt( sum_i s_i^2 / V_i ) over all pixels of ONE exposure, with
s_i the injected model (e-) and V_i = sky_i + RN^2 + s_i the total variance in
the exposure where the source is positive (constitution V). The amplitude is
solved with Brent's method (:func:`scale_to_snr`).

Source models
-------------
* ``continuum``: Gaussian spatial profile of FWHM ``fwhm`` (integrated over
  pixels with a difference of erf), centred on
  x(y) = x0 + drift*u + curvature*u**2,  u = (y - n_rows/2) / (n_rows/2)
  (so ``drift`` is the HALF end-to-end excursion; end-to-end = 2*drift), with
  spectral shape (1 + spectral_slope*u) clipped at 0. Unit amplitude = 1 e- per
  row at u = 0.
* ``line_blob``: the same spatial profile times a Gaussian in rows centred on
  ``y_line`` with FWHM ``fwhm_spec`` (also pixel-integrated). Unit amplitude =
  1 e- total line flux. An optional continuum component (same trace and
  profile) is scaled separately to ``cont_snr_opt``; the line is then scaled to
  ``snr_opt`` with the continuum included in the background variance.

Sky model
---------
S(t) from the real KOSMOS sky template (``tests/fixtures/kosmos_sky_spectrum.npy``,
e-/px per row, 1800 s, row 0 = red), evaluated at the tilt coordinate t of each
pixel (true :class:`~src.wavelength.tilt.TiltModel`, parabolic smile), times
an illumination profile 1 - illum_amp*u_x**2 (u_x = (x - centre)/half-width),
zero outside the illuminated slit (read noise only there). In A/B mode the B
sky is continuum*(1+delta) + lines*(1+eps(t)), delta ~ N(0, sky_level_var),
eps a smooth random function of the template row (rms ``sky_line_var``).
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.optimize import brentq
from scipy.special import erf

from ..conventions import KOSMOS_GAIN, KOSMOS_READNOISE, KOSMOS_SHAPE, SlitGeometry
from ..wavelength.tilt import TiltModel

TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "kosmos_sky_spectrum.npy"
TEMPLATE_EXPTIME = 1800.0       # s, exposure time of the template frame (science.0025)
TEMPLATE_ROW_5577 = 3386        # template row of [O I] 5577 A at the slit centre
TEMPLATE_ROW_6300 = 2623        # template row of [O I] 6300 A at the slit centre
CONTINUUM_FILTER_ROWS = 51      # median filter size separating sky continuum from lines
SKY_LINE_CORR_ROWS = 200.0      # correlation length of the A/B sky-line variation

_SQRT2 = np.sqrt(2.0)
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# ---------------------------------------------------------------------------
# Specifications
# ---------------------------------------------------------------------------

@dataclass
class SourceSpec:
    """One injected source (data-model §8). Positions in px, rows/cols 0-based.

    Attributes
    ----------
    cls : str
        ``'continuum'`` or ``'line_blob'``.
    x0 : float
        Column of the trace at the frame's middle row (u = 0), A position.
    fwhm : float
        Spatial FWHM (px).
    drift, curvature : float
        Trace x(y) = x0 + drift*u + curvature*u**2, u = (y - n/2)/(n/2) (px).
        NOTE: ``drift`` is the HALF excursion; the end-to-end drift over the frame is 2*drift
        (DetectionCandidate.drift and findobj.max_drift are end-to-end).
    snr_opt : float
        Target S/N_opt in one exposure (line flux for ``line_blob``).
    y_line : float, optional
        Line-centre row (``line_blob``).
    fwhm_spec : float, optional
        Spectral FWHM in rows (``line_blob``).
    cont_snr_opt : float
        S/N_opt of the continuum component of a ``line_blob`` (0 = none).
    spectral_slope : float
        Continuum spectral shape (1 + slope*u).
    """

    cls: str
    x0: float
    fwhm: float
    snr_opt: float
    drift: float = 0.0
    curvature: float = 0.0
    y_line: Optional[float] = None
    fwhm_spec: Optional[float] = None
    cont_snr_opt: float = 0.0
    spectral_slope: float = 0.0

    def __post_init__(self):
        if self.cls not in ("continuum", "line_blob"):
            raise ValueError(f"Unknown source class '{self.cls}'")
        if self.cls == "line_blob" and (self.y_line is None or self.fwhm_spec is None):
            raise ValueError("line_blob sources need y_line and fwhm_spec")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class FrameSpec:
    """Synthetic KOSMOS frame configuration (data-model §8).

    ``row_offset`` is the template row mapped to frame row 0 (crops);
    ``exptime_scale`` scales the 1800 s template sky (data-model
    ``sky_level_scale``); ``smile_rows`` is the edge-to-centre parabolic smile;
    ``dither`` is the B position minus the A position (px, along the slit).
    ``variance_from='data'`` gives V = max(data, 0) + RN^2, ``'model'`` gives
    the noiseless sky + source + RN^2.
    """

    shape: Tuple[int, int] = KOSMOS_SHAPE
    col_min: int = 446
    col_max: int = 1682
    row_offset: int = 0
    exptime_scale: float = 1.0
    smile_rows: float = 8.0
    illum_amp: float = 0.1
    readnoise: float = KOSMOS_READNOISE
    gain: float = KOSMOS_GAIN
    mode: str = "single"
    dither: float = 0.0
    sky_line_var: float = 0.03
    sky_level_var: float = 0.01
    n_cosmic: int = 0
    mask_cosmics: bool = True
    variance_from: str = "data"
    seed: int = 0

    def __post_init__(self):
        self.shape = tuple(int(v) for v in self.shape)
        if self.mode not in ("single", "ab"):
            raise ValueError(f"mode must be 'single' or 'ab', got {self.mode!r}")
        if self.variance_from not in ("data", "model"):
            raise ValueError("variance_from must be 'data' or 'model'")

    def geometry(self) -> SlitGeometry:
        return SlitGeometry(int(self.col_min), int(self.col_max), self.shape[0], self.shape[1])

    def tilt(self) -> TiltModel:
        """True tilt model: Delta(x) = smile_rows * ((x - centre)/half_width)**2."""
        g = self.geometry()
        half = 0.5 * (g.col_max - g.col_min)
        return TiltModel.parabolic(self.shape, x_ref=g.center, half_width=half,
                                   edge_rows=float(self.smile_rows))

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["shape"] = list(self.shape)
        return d


@dataclass
class InjectedFrame:
    """A (possibly A/B) frame with injected sources (data-model §8).

    ``sources`` holds one dict per source: the SourceSpec fields plus the
    realised ``amplitude`` (unit-model multiplier for the line or continuum),
    ``cont_amplitude`` (line_blob continuum) and ``x_trace`` (column for every
    frame row, A position). ``known_sources`` lists (col_lo, col_hi) zones of
    real sources excluded from false-positive counting.
    """

    data: np.ndarray
    variance: np.ndarray
    mask: np.ndarray
    geometry: SlitGeometry
    tilt: Optional[TiltModel] = None
    mode: str = "single"
    data_b: Optional[np.ndarray] = None
    variance_b: Optional[np.ndarray] = None
    mask_b: Optional[np.ndarray] = None
    sources: List[dict] = field(default_factory=list)
    dither: float = 0.0
    readnoise: float = KOSMOS_READNOISE
    known_sources: List[Tuple[float, float]] = field(default_factory=list)
    cosmics: List[Tuple[int, int]] = field(default_factory=list)
    cosmics_b: List[Tuple[int, int]] = field(default_factory=list)
    seed: int = 0
    sky_model: Optional[np.ndarray] = None      # noiseless sky, A exposure (synthetic only)
    sky_model_b: Optional[np.ndarray] = None    # noiseless sky, B exposure (synthetic only)
    row_offset: int = 0
    variance_from: str = "data"
    spec: Optional[FrameSpec] = None

    @property
    def shape(self):
        return self.data.shape

    @property
    def n_rows(self) -> int:
        return int(self.data.shape[0])

    def to_findobj_input(self, config=None):
        """Build a :class:`~src.extraction.findobj_types.FindObjectsInput`.

        In A/B mode the true dither is passed as ``header_dither_px`` (what the
        telescope offsets would predict); ``config.ab.dither_offset_px`` is left
        untouched so the detector still measures it when it is ``None``.
        """
        from ..extraction.findobj_types import FindObjConfig, FindObjectsInput
        cfg = config if config is not None else FindObjConfig()
        ab = self.mode == "ab"
        return FindObjectsInput(
            data=self.data, variance=self.variance, mask=self.mask, geometry=self.geometry,
            mode=self.mode,
            data_b=self.data_b if ab else None,
            variance_b=self.variance_b if ab else None,
            mask_b=self.mask_b if ab else None,
            tilt=self.tilt, readnoise=float(self.readnoise), config=cfg,
            header_dither_px=float(self.dither) if ab else None,
            seed=int(self.seed),
        )

    def copy(self) -> "InjectedFrame":
        new = copy.copy(self)
        for name in ("data", "variance", "mask", "data_b", "variance_b", "mask_b"):
            arr = getattr(self, name)
            setattr(new, name, None if arr is None else arr.copy())
        new.sources = [dict(s) for s in self.sources]
        new.cosmics = list(self.cosmics)
        new.cosmics_b = list(self.cosmics_b)
        new.known_sources = list(self.known_sources)
        return new


# ---------------------------------------------------------------------------
# Sky template
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _template_cached() -> np.ndarray:
    arr = np.load(TEMPLATE_PATH).astype(float)
    arr.setflags(write=False)
    return arr


def load_sky_template() -> np.ndarray:
    """1D KOSMOS night-sky spectrum per row (e-/px, 1800 s, row 0 = red).

    Built by ``scripts/make_sky_template.py`` from ``science.0025`` (tilt
    corrected, source-free columns). Index = template row = full-frame row at
    the slit centre.
    """
    return _template_cached().copy()


@lru_cache(maxsize=1)
def _template_split() -> Tuple[np.ndarray, np.ndarray]:
    tpl = _template_cached()
    cont = ndimage.median_filter(tpl, size=CONTINUUM_FILTER_ROWS, mode="nearest")
    return cont, tpl - cont


def skyline_rows(row_offset: int, n_rows: int, *, top_frac: float = 0.01,
                 margin: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Rows (tilt coordinate, frame rows) on bright sky lines and on quiet sky.

    ``on``: rows whose high-passed template (template - median filter 51) is in
    its top ``top_frac`` within the crop. ``off``: rows with absolute high-pass value below
    its median and farther than 10 rows from any top-5% row. Rows within
    ``margin`` of the frame ends are excluded.
    """
    tpl = _template_cached()
    idx = np.arange(row_offset, row_offset + n_rows)
    idx_c = np.clip(idx, 0, tpl.size - 1)
    _, lines = _template_split()
    hp = lines[idx_c]
    rows = np.arange(n_rows)
    inside = (rows >= margin) & (rows < n_rows - margin)
    thr_on = np.quantile(hp[inside], 1.0 - top_frac)
    on = rows[inside & (hp >= thr_on)]
    bright = rows[hp >= np.quantile(hp, 0.95)]
    near_bright = np.zeros(n_rows, dtype=bool)
    for r in bright:
        near_bright[max(r - 10, 0):r + 11] = True
    quiet = np.abs(hp) <= np.median(np.abs(hp))
    off = rows[inside & quiet & ~near_bright]
    return on, off


# ---------------------------------------------------------------------------
# Blank frames
# ---------------------------------------------------------------------------

def _slit_coords(geom: SlitGeometry, tilt: TiltModel, n_rows: int):
    cols = np.arange(geom.col_min, geom.col_max + 1, dtype=float)
    rows = np.arange(n_rows, dtype=float)
    R, C = np.meshgrid(rows, cols, indexing="ij")
    t = tilt.tilt_coordinate(C, R)
    half = max(0.5 * (geom.col_max - geom.col_min), 1.0)
    u = (cols - geom.center) / half
    return t, u


def _sky_image(template_1d: np.ndarray, t: np.ndarray, illum: np.ndarray, geom: SlitGeometry,
               row_offset: int, scale: float) -> np.ndarray:
    idx = np.arange(template_1d.size, dtype=float)
    s = np.interp(row_offset + t, idx, template_1d) * illum[None, :] * scale
    img = np.zeros(geom.shape)
    img[:, geom.col_min:geom.col_max + 1] = s
    return img


def _add_cosmics(data: np.ndarray, mask: np.ndarray, geom: SlitGeometry, n: int,
                 rng: np.random.Generator, flag: bool) -> List[Tuple[int, int]]:
    """Add ``n`` cosmic-ray hits of 1-3 px with 300-3000 e- per pixel."""
    hits: List[Tuple[int, int]] = []
    n_rows, n_cols = data.shape
    shapes = [[(0, 0)], [(0, 0), (0, 1)], [(0, 0), (1, 0)], [(0, 0), (1, 0), (1, 1)],
              [(0, 0), (0, 1), (1, 1)]]
    for _ in range(int(n)):
        r = int(rng.integers(0, n_rows - 1))
        c = int(rng.integers(geom.col_min, max(geom.col_max, geom.col_min + 1)))
        pat = shapes[int(rng.integers(0, len(shapes)))]
        for dr, dc in pat:
            rr, cc = min(r + dr, n_rows - 1), min(c + dc, n_cols - 1)
            data[rr, cc] += float(rng.uniform(300.0, 3000.0))
            if flag:
                mask[rr, cc] = True
            hits.append((rr, cc))
    return hits


def _noisy(sky: np.ndarray, rn: float, rng: np.random.Generator) -> np.ndarray:
    return rng.poisson(np.clip(sky, 0, None)).astype(float) + rng.normal(0.0, rn, sky.shape)


def _variance(data: np.ndarray, model: np.ndarray, rn: float, how: str) -> np.ndarray:
    if how == "model":
        return np.clip(model, 0, None) + rn ** 2
    return np.clip(data, 0, None) + rn ** 2


def make_blank_frame(spec: FrameSpec) -> InjectedFrame:
    """Synthetic sky-only KOSMOS frame (single or A/B) following ``spec``.

    Deterministic for a given ``spec.seed`` (independent child streams for
    the A noise, A cosmics, B sky variability, B noise, B cosmics).
    """
    geom = spec.geometry()
    tilt = spec.tilt()
    n_rows = spec.shape[0]
    ss = np.random.SeedSequence(int(spec.seed))
    rng_a, rng_cr_a, rng_skyb, rng_b, rng_cr_b = [np.random.default_rng(s) for s in ss.spawn(5)]

    tpl = _template_cached()
    t, u = _slit_coords(geom, tilt, n_rows)
    illum = 1.0 - spec.illum_amp * u ** 2
    sky_a = _sky_image(tpl, t, illum, geom, spec.row_offset, spec.exptime_scale)
    rn = float(spec.readnoise)

    data_a = _noisy(sky_a, rn, rng_a)
    mask_a = np.zeros(spec.shape, dtype=bool)
    cr_a = _add_cosmics(data_a, mask_a, geom, spec.n_cosmic, rng_cr_a, spec.mask_cosmics)
    var_a = _variance(data_a, sky_a, rn, spec.variance_from)

    frame = InjectedFrame(data=data_a, variance=var_a, mask=mask_a, geometry=geom, tilt=tilt,
                          mode=spec.mode, dither=float(spec.dither) if spec.mode == "ab" else 0.0,
                          readnoise=rn, cosmics=cr_a, seed=int(spec.seed), sky_model=sky_a,
                          row_offset=int(spec.row_offset), variance_from=spec.variance_from,
                          spec=spec)
    if spec.mode == "ab":
        cont, lines = _template_split()
        delta = rng_skyb.normal(0.0, spec.sky_level_var) if spec.sky_level_var > 0 else 0.0
        eps = ndimage.gaussian_filter1d(rng_skyb.normal(size=tpl.size), SKY_LINE_CORR_ROWS / 2.0,
                                        mode="reflect")
        eps = eps / (eps.std() + 1e-30) * spec.sky_line_var
        tpl_b = cont * (1.0 + delta) + lines * (1.0 + eps)
        sky_b = _sky_image(tpl_b, t, illum, geom, spec.row_offset, spec.exptime_scale)
        data_b = _noisy(sky_b, rn, rng_b)
        mask_b = np.zeros(spec.shape, dtype=bool)
        frame.cosmics_b = _add_cosmics(data_b, mask_b, geom, spec.n_cosmic, rng_cr_b, spec.mask_cosmics)
        frame.data_b, frame.mask_b, frame.sky_model_b = data_b, mask_b, sky_b
        frame.variance_b = _variance(data_b, sky_b, rn, spec.variance_from)
    return frame


# ---------------------------------------------------------------------------
# Source models
# ---------------------------------------------------------------------------

def trace_positions(src: SourceSpec, n_rows: int, rows=None) -> np.ndarray:
    """x(y) = x0 + drift*u + curvature*u**2 with u = (y - n_rows/2)/(n_rows/2)."""
    y = np.arange(n_rows, dtype=float) if rows is None else np.asarray(rows, dtype=float)
    u = (y - 0.5 * n_rows) / (0.5 * n_rows)
    return src.x0 + src.drift * u + src.curvature * u ** 2


def _pixel_gauss(lo_edges: np.ndarray, centre, sigma: float) -> np.ndarray:
    """Integral of a unit-area Gaussian over [lo, lo+1)."""
    a = (lo_edges - centre) / (_SQRT2 * sigma)
    b = (lo_edges + 1.0 - centre) / (_SQRT2 * sigma)
    return 0.5 * (erf(b) - erf(a))


def _source_band(src: SourceSpec, shape, component: str):
    """Unit-amplitude model on a sub-array.

    Returns (r0, r1, c0, c1, band, x_trace) with ``band`` of shape
    (r1 - r0, c1 - c0); ``component`` is 'continuum' or 'line'.
    """
    n_rows, n_cols = shape
    x_tr = trace_positions(src, n_rows)
    sig = float(src.fwhm) * _FWHM_TO_SIGMA
    pad = 6.0 * sig + 2.0
    c0 = int(max(np.floor(x_tr.min() - pad), 0))
    c1 = int(min(np.ceil(x_tr.max() + pad) + 1, n_cols))
    if component == "line":
        sig_y = float(src.fwhm_spec) * _FWHM_TO_SIGMA
        r0 = int(max(np.floor(src.y_line - 6.0 * sig_y - 2.0), 0))
        r1 = int(min(np.ceil(src.y_line + 6.0 * sig_y + 2.0) + 1, n_rows))
    else:
        r0, r1 = 0, n_rows
    if c1 <= c0 or r1 <= r0:
        return r0, r0, c0, c0, np.zeros((0, 0)), x_tr
    rows = np.arange(r0, r1, dtype=float)
    cols = np.arange(c0, c1, dtype=float)
    # pixel centres at integer coordinates: pixel c spans [c - 0.5, c + 0.5)
    spat = _pixel_gauss(cols[None, :] - 0.5, x_tr[r0:r1, None], sig)
    if component == "line":
        spec = _pixel_gauss(rows - 0.5, float(src.y_line), sig_y)
    else:
        u = (rows - 0.5 * n_rows) / (0.5 * n_rows)
        spec = np.clip(1.0 + src.spectral_slope * u, 0.0, None)
    return r0, r1, c0, c1, spat * spec[:, None], x_tr


def _embed(shape, r0, r1, c0, c1, band) -> np.ndarray:
    img = np.zeros(shape)
    img[r0:r1, c0:c1] = band
    return img


def source_model(src: SourceSpec, shape, geometry: Optional[SlitGeometry] = None,
                 component: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Unit-amplitude model image and trace x(y) for every row.

    For ``continuum`` the unit model has 1 e- per row at u = 0 (times the
    spectral shape). For ``line_blob`` the default component is the line
    (unit total flux); pass ``component='continuum'`` for its continuum
    component. ``geometry`` is accepted for API symmetry; the model is not
    truncated at the slit edges (sources are placed inside the slit).
    """
    comp = component or ("line" if src.cls == "line_blob" else "continuum")
    r0, r1, c0, c1, band, x_tr = _source_band(src, tuple(shape), comp)
    return _embed(tuple(shape), r0, r1, c0, c1, band), x_tr


def snr_opt(model: np.ndarray, bg_var: np.ndarray) -> float:
    """S/N_opt = sqrt(sum s^2 / (bg_var + s)) for a model ``s`` in e-."""
    s = np.asarray(model, dtype=float)
    v = np.asarray(bg_var, dtype=float) + np.clip(s, 0, None)
    good = (s != 0) & (v > 0)
    return float(np.sqrt(np.sum(s[good] ** 2 / v[good])))


def scale_to_snr(model_unit: np.ndarray, sky_var: np.ndarray, target_snr: float) -> float:
    """Amplitude A with sqrt(sum A^2 s^2 / (sky_var + A s)) = target_snr.

    Parameters
    ----------
    model_unit : ndarray
        Unit-amplitude model s (e-), any shape.
    sky_var : ndarray or float
        Background variance (noiseless sky + RN^2) of the exposure in which the
        source is positive, broadcastable to ``model_unit``.
    target_snr : float
        Requested S/N_opt.
    """
    s = np.asarray(model_unit, dtype=float)
    bg = np.broadcast_to(np.asarray(sky_var, dtype=float), s.shape)
    if target_snr <= 0:
        return 0.0
    sel = s > 1e-12 * max(s.max(), 1e-300)
    s, bg = s[sel], np.clip(bg[sel], 1e-12, None)
    if s.size == 0:
        raise ValueError("Source model has no positive pixels")

    def f(a):
        return np.sqrt(np.sum(a * a * s * s / (bg + a * s))) - target_snr

    hi = target_snr / np.sqrt(np.sum(s * s / bg))
    while f(hi) < 0:
        hi *= 2.0
    lo = 0.0
    return float(brentq(f, lo, hi, xtol=1e-12 * hi, rtol=1e-12, maxiter=200))


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------

def _bg_var(frame: InjectedFrame, which: str) -> np.ndarray:
    """Background variance for amplitude scaling (noiseless sky + RN^2)."""
    sky = frame.sky_model if which == "a" else frame.sky_model_b
    if sky is not None:
        return np.clip(sky, 0, None) + frame.readnoise ** 2
    var = frame.variance if which == "a" else frame.variance_b
    return np.clip(var, frame.readnoise ** 2, None)


def _add_band(data, variance, r0, r1, c0, c1, expected, rng, rn, how):
    sl = (slice(r0, r1), slice(c0, c1))
    data[sl] += rng.poisson(np.clip(expected, 0, None)).astype(float)
    if how == "data":
        variance[sl] = np.clip(data[sl], 0, None) + rn ** 2
    else:  # 'model' (synthetic) or 'real': add the expected Poisson variance of the source
        variance[sl] += np.clip(expected, 0, None)


def _inject_sources(frame: InjectedFrame, sources: Sequence[SourceSpec], rng: np.random.Generator,
                    how: str) -> None:
    shape = frame.data.shape
    ab = frame.mode == "ab" and frame.data_b is not None
    bg_a = _bg_var(frame, "a")
    for src in sources:
        rec = src.to_dict()
        comps = []
        if src.cls == "continuum":
            comps.append(("continuum", src.snr_opt))
        else:
            if src.cont_snr_opt and src.cont_snr_opt > 0:
                comps.append(("continuum", src.cont_snr_opt))
            comps.append(("line", src.snr_opt))
        amps = {"continuum": 0.0, "line": 0.0}
        extra_a = None   # continuum expected flux (A) included in the line's background
        bands = []
        for comp, target in comps:
            r0, r1, c0, c1, band, x_tr = _source_band(src, shape, comp)
            bg = bg_a[r0:r1, c0:c1]
            if extra_a is not None:
                bg = bg + extra_a[r0:r1, c0:c1]
            amp = scale_to_snr(band, bg, target)
            amps[comp] = amp
            if comp == "continuum" and src.cls == "line_blob":
                extra_a = _embed(shape, r0, r1, c0, c1, amp * band)
            bands.append((comp, amp, r0, r1, c0, c1, band))
        for comp, amp, r0, r1, c0, c1, band in bands:
            _add_band(frame.data, frame.variance, r0, r1, c0, c1, amp * band, rng,
                      frame.readnoise, how)
        if ab:
            src_b = dataclasses.replace(src, x0=src.x0 + frame.dither)
            for comp, amp, *_ in bands:
                r0, r1, c0, c1, band, _ = _source_band(src_b, shape, comp)
                _add_band(frame.data_b, frame.variance_b, r0, r1, c0, c1, amp * band, rng,
                          frame.readnoise, how)
        rec["amplitude"] = amps["line"] if src.cls == "line_blob" else amps["continuum"]
        rec["cont_amplitude"] = amps["continuum"] if src.cls == "line_blob" else 0.0
        rec["x_trace"] = trace_positions(src, shape[0])
        if ab:
            rec["x_trace_b"] = rec["x_trace"] + frame.dither
        frame.sources.append(rec)


def inject(frame: InjectedFrame, sources: Sequence[SourceSpec], seed, *, copy: bool = True) -> InjectedFrame:
    """Inject ``sources`` (Poisson realisations) into a (synthetic) frame.

    Amplitudes are solved so that each source has its requested S/N_opt in the
    A exposure; in A/B mode the same amplitude is added at x0 + dither in B
    with independent Poisson noise. Variance is updated according to
    ``frame.variance_from``. Returns a new frame unless ``copy=False``.
    """
    out = frame.copy() if copy else frame
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5EED]))
    _inject_sources(out, list(sources), rng, out.variance_from)
    return out


def make_injected_frame(frame_spec: FrameSpec, sources: Sequence[SourceSpec]) -> InjectedFrame:
    """Blank synthetic frame from ``frame_spec`` plus injected ``sources``."""
    frame = make_blank_frame(frame_spec)
    return inject(frame, sources, frame_spec.seed, copy=False)


# ---------------------------------------------------------------------------
# Real frames
# ---------------------------------------------------------------------------

def _estimate_geometry_raw(raw: np.ndarray) -> SlitGeometry:
    """Rough illuminated slit from the sky in a raw science frame (fallback only)."""
    n_rows = raw.shape[0]
    prof = np.median(raw[int(0.25 * n_rows):int(0.75 * n_rows)], axis=0)
    base = np.percentile(prof, 10)
    return SlitGeometry.from_flat(np.broadcast_to(prof - base, raw.shape))


def load_real_frame(path, bias_frames=None, *, gain: float = KOSMOS_GAIN,
                    readnoise: float = KOSMOS_READNOISE,
                    geometry: Optional[SlitGeometry] = None,
                    saturation_adu: float = 65000.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw KOSMOS FITS -> (data e-, variance e-^2, mask True=bad).

    Bias: median of ``bias_frames`` (paths or arrays) if given, else the
    per-row median of columns well outside the illuminated slit (>= 100 px
    from the slit, excluding 5 px at the detector edges). Variance =
    max(data, 0) + RN^2. Mask: non-finite or saturated (raw >= saturation_adu).
    """
    from astropy.io import fits
    raw = fits.getdata(path).astype(float)
    if bias_frames is not None and len(bias_frames) > 0:
        stack = [np.asarray(fits.getdata(b) if isinstance(b, (str, Path)) else b, dtype=float)
                 for b in bias_frames]
        bias = np.median(stack, axis=0)
    else:
        geom = geometry if geometry is not None else _estimate_geometry_raw(raw)
        n_cols = raw.shape[1]
        cols = np.arange(n_cols)
        out = ((cols < geom.col_min - 100) | (cols > geom.col_max + 100)) & (cols >= 5) & (cols < n_cols - 5)
        if out.sum() < 10:
            raise ValueError("Not enough columns outside the slit to estimate the bias")
        bias = np.median(raw[:, out], axis=1)[:, None]
    mask = ~np.isfinite(raw) | (raw >= saturation_adu)
    data = (raw - bias) * gain
    data[mask] = 0.0
    variance = np.clip(data, 0, None) + readnoise ** 2
    return data, variance, mask


def inject_into_real(data, variance, sources: Sequence[SourceSpec], geometry: SlitGeometry, seed, *,
                     data_b=None, variance_b=None, dither=None, known_sources=None, mask=None,
                     mask_b=None, readnoise: float = KOSMOS_READNOISE) -> InjectedFrame:
    """Inject sources into a real frame (or real A/B pair) in electrons.

    The amplitude is scaled with the real variance (clipped at RN^2) as the
    background; a Poisson realisation of the source model is added and its
    expected value added to the variance. Inputs are not modified. Returns an
    :class:`InjectedFrame` with ``tilt=None``.
    """
    data = np.array(data, dtype=float, copy=True)
    variance = np.array(variance, dtype=float, copy=True)
    m = np.zeros(data.shape, dtype=bool) if mask is None else np.array(mask, dtype=bool, copy=True)
    ab = data_b is not None
    frame = InjectedFrame(data=data, variance=variance, mask=m, geometry=geometry, tilt=None,
                          mode="ab" if ab else "single", readnoise=float(readnoise),
                          known_sources=list(known_sources or []), seed=int(seed),
                          variance_from="real")
    if ab:
        if dither is None:
            raise ValueError("A/B injection into real frames needs a dither offset")
        frame.data_b = np.array(data_b, dtype=float, copy=True)
        frame.variance_b = np.array(variance_b if variance_b is not None
                                    else np.clip(data_b, 0, None) + readnoise ** 2, dtype=float, copy=True)
        frame.mask_b = (np.zeros(data.shape, dtype=bool) if mask_b is None
                        else np.array(mask_b, dtype=bool, copy=True))
        frame.dither = float(dither)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5EED]))
    _inject_sources(frame, list(sources), rng, "real")
    return frame
