"""
Detection statistics for 002 object finding.

Continuum channel (research.md §3, decisions D2-D3): one statistic family with
two configurations, selected by ``findobj.detection_mode``:

* ``pypeit`` — PypeIt-3.0-style: one spectral block, formal S/N of the
  inverse-variance collapse s(x) = N(x)/sqrt(W(x)), smoothed with a unit-sum
  Gaussian of ``pypeit_fwhm``.
* ``bank`` — matched filter: per spectral block b, F_b = P * N_b and
  G_b = P^2 * W_b; along a straight drift track x_b = x0 + s (y_b - y_ref)/n_rows,
  Z = sum_b F_b(x_b) / sqrt(sum_b G_b(x_b)), for a bank of widths and drifts.

Both modes: inverse-variance weights with ``|R|/sqrt(V) > clip_sigma`` rejected
(PypeIt sigma-clip analogue), a running-median high-pass along the slit, and
optional renormalisation of z by the robust off-source scatter.

Line channel (research.md §4, D5): 2D matched filter over (spatial x spectral)
Gaussian kernels on the residual after removing a slow spectral trend per
column and a constant per row, with cosmic-ray vetoes.

Conventions: data[row, col]; rows = spectral, cols = spatial (constitution IV).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, signal
from scipy.special import erf

from .findobj_types import DetectionCandidate, FindObjConfig

FWHM2SIG = 1.0 / 2.354820045


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def gaussian_kernel_pixels(fwhm: float, half: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Pixel-integrated Gaussian profile (peak-normalisation irrelevant) and offsets."""
    sig = fwhm * FWHM2SIG
    half = int(np.ceil(3.0 * sig)) if half is None else half
    off = np.arange(-half, half + 1, dtype=float)
    prof = 0.5 * (erf((off + 0.5) / (np.sqrt(2) * sig)) - erf((off - 0.5) / (np.sqrt(2) * sig)))
    return prof / prof.max(), off


def _robust_scale(v: np.ndarray, clip: float = 3.0, n_iter: int = 5) -> float:
    """Robust (MAD-based, iteratively clipped) scale of a z profile; sources are clipped."""
    v = v[np.isfinite(v)]
    if v.size < 10:
        return 1.0
    keep = np.ones(v.size, dtype=bool)
    s = 1.0
    for _ in range(n_iter):
        med = np.median(v[keep])
        s = 1.4826 * np.median(np.abs(v[keep] - med))
        if s <= 0:
            return 1.0
        new = np.abs(v - med) < clip * s
        if new.sum() < 10 or np.array_equal(new, keep):
            break
        keep = new
    return float(s)


def _valid_columns(geometry, trim: Sequence[int]) -> np.ndarray:
    ok = np.zeros(geometry.n_cols, dtype=bool)
    lo = geometry.col_min + int(trim[0])
    hi = geometry.col_max - int(trim[1])
    ok[max(lo, 0):max(hi + 1, 0)] = True
    return ok


def _exclusion_columns(n_cols: int, exclude, n_rows: int, y_ref: float, scale: float = 3.0) -> np.ndarray:
    """Columns near previously found candidates (for robust scale / high-pass)."""
    m = np.zeros(n_cols, dtype=bool)
    if not exclude:
        return m
    cols = np.arange(n_cols)
    for c in exclude:
        if getattr(c, "channel", "continuum") != "continuum":
            continue
        x = c.x_track(y_ref, n_rows) if hasattr(c, "x_track") else c.x_at(y_ref)
        hw = max(6.0, scale * float(c.fwhm))
        m |= np.abs(cols - float(x)) <= hw + abs(getattr(c, "drift", 0.0)) / 2.0
    return m


# ---------------------------------------------------------------------------
# continuum channel
# ---------------------------------------------------------------------------

def collapse_blocks(residual: np.ndarray, variance: np.ndarray, mask: Optional[np.ndarray], geometry, *,
                    n_blocks: int, find_min_max=None, clip_sigma: float = 5.0):
    """Inverse-variance collapse of the residual in spectral blocks.

    Returns
    -------
    N : ndarray (n_blocks, n_cols)   sum_y R / V
    W : ndarray (n_blocks, n_cols)   sum_y 1 / V
    block_rows : ndarray (n_blocks,) block centre rows
    """
    n_rows, n_cols = residual.shape
    r0, r1 = (0, n_rows) if find_min_max is None else (max(int(find_min_max[0]), 0),
                                                       min(int(find_min_max[1]) + 1, n_rows))
    R = residual[r0:r1]
    V = variance[r0:r1]
    good = np.isfinite(R) & np.isfinite(V) & (V > 0)
    if mask is not None:
        good &= ~mask[r0:r1]
    good &= ~geometry.slit_mask()[r0:r1]
    with np.errstate(divide="ignore", invalid="ignore"):
        chi = np.where(good, R / np.sqrt(np.where(good, V, 1.0)), 0.0)
    good &= np.abs(chi) <= clip_sigma
    w = np.where(good, 1.0 / np.where(good, V, 1.0), 0.0)
    Rw = np.where(good, R, 0.0) * w
    edges = np.linspace(0, r1 - r0, n_blocks + 1).astype(int)
    N = np.add.reduceat(Rw, edges[:-1], axis=0)
    W = np.add.reduceat(w, edges[:-1], axis=0)
    block_rows = r0 + 0.5 * (edges[:-1] + edges[1:] - 1)
    return N, W, block_rows


@dataclass
class ContinuumZ:
    """Continuum statistic cube and metadata."""

    z: np.ndarray            # (n_widths, n_drifts, n_cols)
    widths: List[float]
    drifts: np.ndarray
    y_ref: float
    scales: Dict[float, float]
    valid: np.ndarray        # (n_cols,) bool

    def zero_drift_profiles(self) -> Dict[float, np.ndarray]:
        j0 = int(np.argmin(np.abs(self.drifts)))
        return {w: self.z[i, j0].copy() for i, w in enumerate(self.widths)}


def continuum_statistic(N: np.ndarray, W: np.ndarray, block_rows: np.ndarray, geometry, cfg: FindObjConfig,
                        *, n_rows: int, exclude=None) -> ContinuumZ:
    """Compute the continuum z cube for the configured detection mode."""
    f = cfg.findobj
    mode = f["detection_mode"]
    n_cols = N.shape[1]
    y_ref = float(np.mean(block_rows)) if block_rows.size else n_rows / 2.0
    valid = _valid_columns(geometry, f["find_trim_edge"])
    Wtot = W.sum(axis=0)
    valid &= Wtot > 0
    excl = _exclusion_columns(n_cols, exclude, n_rows, y_ref)

    # high-pass along the slit: running median of the collapsed mean, candidates excluded
    with np.errstate(divide="ignore", invalid="ignore"):
        m_tot = np.where(Wtot > 0, N.sum(axis=0) / np.where(Wtot > 0, Wtot, 1.0), np.nan)
    hp_win = int(f["highpass_window"])
    base = np.zeros(n_cols)
    if hp_win and hp_win > 1:
        ok = valid & ~excl & np.isfinite(m_tot)
        if ok.sum() > 10:
            # running median over the in-slit, non-excluded columns only (mirrored at the slit
            # edges), interpolated back: padding with a constant edge value created z ~ 3-4
            # structure near the slit edges in injection tests.
            idx = np.where(ok)[0]
            win = int(min(hp_win, 2 * (idx.size // 2) - 1))
            comp = ndimage.median_filter(m_tot[idx], size=max(win, 1), mode="mirror")
            base = np.interp(np.arange(n_cols), idx, comp)
            base[~(Wtot > 0)] = 0.0
    Nhp = N - base[None, :] * W

    widths = cfg.widths()
    scales: Dict[float, float] = {}
    if mode == "pypeit":
        Ns, Ws = Nhp.sum(axis=0), W.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(Ws > 0, Ns / np.sqrt(np.where(Ws > 0, Ws, 1.0)), 0.0)
        prof, _ = gaussian_kernel_pixels(widths[0])
        g = prof / prof.sum()
        z = ndimage.correlate1d(s, g, mode="constant")[None, None, :]
        drifts = np.array([0.0])
    elif mode == "bank":
        max_drift = float(f["max_drift"])
        step = max(min(widths) / 2.0, 0.5)
        n_half = int(np.ceil(max_drift / step)) if max_drift > 0 else 0
        drifts = np.arange(-n_half, n_half + 1) * step
        rel = (block_rows - y_ref) / float(n_rows)               # (n_blocks,)
        cols = np.arange(n_cols, dtype=float)
        z = np.zeros((len(widths), drifts.size, n_cols))
        for i, wd in enumerate(widths):
            prof, _ = gaussian_kernel_pixels(wd)
            F = ndimage.correlate1d(Nhp, prof, axis=1, mode="constant")
            G = ndimage.correlate1d(W, prof ** 2, axis=1, mode="constant")
            for j, s in enumerate(drifts):
                num = np.zeros(n_cols)
                den = np.zeros(n_cols)
                for b in range(F.shape[0]):
                    shift = s * rel[b]
                    if shift == 0.0:
                        num += F[b]
                        den += G[b]
                    else:
                        num += np.interp(cols + shift, cols, F[b], left=0.0, right=0.0)
                        den += np.interp(cols + shift, cols, G[b], left=0.0, right=0.0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    z[i, j] = np.where(den > 0, num / np.sqrt(np.where(den > 0, den, 1.0)), 0.0)
    else:
        raise ValueError(f"Unknown detection_mode '{mode}'")

    # renormalise by the robust off-source scatter of the zero-drift profile. The scale is
    # measured per width (recorded for QA flags) but the NARROWEST width's scale is applied to
    # all widths: a variance mis-scaling is width independent, and the narrowest profile has
    # the most independent samples (wide kernels on a 600-px slit give ~±15% scale noise).
    j0 = int(np.argmin(np.abs(drifts)))
    sel = valid & ~excl
    # also exclude columns near preliminary peaks (sources not yet in `exclude`, e.g. pass 1)
    zpre = z.reshape(-1, n_cols).max(axis=0)
    pk, _ = signal.find_peaks(np.where(valid, zpre, 0.0), height=f["candidate_thresh"])
    if pk.size:
        cols_i = np.arange(n_cols)
        hw = 3.0 * max(widths) + 0.5 * float(f.get("max_drift", 0.0))
        near = np.zeros(n_cols, dtype=bool)
        for p in pk:
            near |= np.abs(cols_i - p) <= hw
        if (sel & ~near).sum() > 50:
            sel &= ~near
    for i, wd in enumerate(widths):
        scales[wd] = _robust_scale(z[i, j0, sel]) if f["z_renormalize"] else 1.0
    applied = 1.0
    if f["z_renormalize"]:
        sc0 = scales[widths[0]]
        # pypeit mode: the smoothed formal S/N is not unit-variance by construction, always rescale.
        # bank mode: z is unit-variance for a correct noise model; rescale only on clear evidence
        # of an underestimated variance (scale > z_renorm_min), since MAD noise costs ~3% S/N.
        if mode == "pypeit" or sc0 > f.get("z_renorm_min", 1.1):
            applied = sc0
    z /= applied
    scales["applied"] = applied
    z[:, :, ~valid] = 0.0
    # a kernel that extends past the slit edge is not measurable: trim one FWHM per width
    for i, wd in enumerate(widths):
        e = int(np.ceil(wd))
        z[i, :, : geometry.col_min + int(f["find_trim_edge"][0]) + e] = 0.0
        z[i, :, geometry.col_max - int(f["find_trim_edge"][1]) - e + 1:] = 0.0
    return ContinuumZ(z, widths, drifts, y_ref, scales, valid)


def _parabolic_peak(y: np.ndarray, k: int) -> float:
    if 0 < k < y.size - 1:
        a, b, c = y[k - 1], y[k], y[k + 1]
        den = a - 2 * b + c
        if den < 0:
            return k + 0.5 * (a - c) / den
    return float(k)


def detect_continuum(residual: np.ndarray, variance: np.ndarray, mask: Optional[np.ndarray], geometry,
                     cfg: FindObjConfig, *, sign: int = 1, exclude=None, threshold: Optional[float] = None,
                     id_start: int = 0) -> Tuple[List[DetectionCandidate], ContinuumZ]:
    """Continuum-channel candidates above ``threshold`` (default candidate_thresh)."""
    f = cfg.findobj
    n_rows = residual.shape[0]
    thr = f["candidate_thresh"] if threshold is None else threshold
    R = residual if sign > 0 else -residual
    n_blocks = 1 if f["detection_mode"] == "pypeit" else int(f["n_spec_blocks"])
    N, W, block_rows = collapse_blocks(R, variance, mask, geometry, n_blocks=n_blocks,
                                       find_min_max=f["find_min_max"], clip_sigma=f["clip_sigma"])
    cz = continuum_statistic(N, W, block_rows, geometry, cfg, n_rows=n_rows, exclude=exclude)
    zf = cz.z.reshape(-1, cz.z.shape[-1])
    zmax = zf.max(axis=0)
    arg = zf.argmax(axis=0)
    peaks, _ = signal.find_peaks(zmax, height=thr, distance=2)
    order = np.argsort(zmax[peaks])[::-1]
    accepted: List[DetectionCandidate] = []
    nd = cz.drifts.size
    for k in peaks[order]:
        iw, js = divmod(int(arg[k]), nd)
        wd = cz.widths[iw]
        xk = _parabolic_peak(zmax, int(k))
        blended = False
        for a in accepted:
            if abs(a.x_ref - xk) < f["blend_sep_fwhm"] * max(min(a.fwhm, wd), 2.0):
                blended = True
                a.flags.append("blended") if "blended" not in a.flags else None
                break
        if blended:
            continue
        cand = DetectionCandidate(cand_id=id_start + len(accepted), sign=sign, channel="continuum",
                                  x_ref=float(xk), y_ref=cz.y_ref, fwhm=float(wd), z=float(zmax[k]),
                                  drift=float(cz.drifts[js]), z_history=[float(zmax[k])])
        if wd > f["wide_flag_frac"] * geometry.length:
            cand.flags.append("wide")
        accepted.append(cand)
    if f["maxnumber_sci"] is not None:
        accepted = accepted[: int(f["maxnumber_sci"])]
    for i, c in enumerate(accepted):
        c.cand_id = id_start + i
    return accepted, cz


# ---------------------------------------------------------------------------
# line channel
# ---------------------------------------------------------------------------

def _spectral_trend(R: np.ndarray, w: np.ndarray, block: int = 64) -> np.ndarray:
    """Slow trend along rows per column (block medians, linearly interpolated)."""
    n_rows, n_cols = R.shape
    edges = np.arange(0, n_rows + block, block)
    edges[-1] = n_rows
    edges = np.unique(edges)
    centres, meds = [], []
    Rm = np.where(w > 0, R, np.nan)
    for a, b in zip(edges[:-1], edges[1:]):
        centres.append(0.5 * (a + b - 1))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            meds.append(np.nanmedian(Rm[a:b], axis=0))
    meds = np.nan_to_num(np.asarray(meds), nan=0.0)          # (n_blk, n_cols)
    centres = np.asarray(centres)
    rows = np.arange(n_rows)
    idx = np.clip(np.searchsorted(centres, rows) - 1, 0, max(centres.size - 2, 0))
    if centres.size < 2:
        return np.broadcast_to(meds[0], R.shape).copy()
    t = np.clip((rows - centres[idx]) / (centres[idx + 1] - centres[idx]), 0.0, 1.0)
    return meds[idx] * (1 - t)[:, None] + meds[idx + 1] * t[:, None]


def _slit_background(R: np.ndarray, good: np.ndarray, geometry, window: int, binw: int = 4) -> np.ndarray:
    """Running median along the slit (columns) per row, on ``binw``-px bins, interpolated back."""
    n_rows, n_cols = R.shape
    c0, c1 = geometry.col_min, geometry.col_max + 1
    nb = (c1 - c0) // binw
    if nb < 3:
        return np.zeros_like(R)
    sub = R[:, c0:c0 + nb * binw].reshape(n_rows, nb, binw)
    g = good[:, c0:c0 + nb * binw].reshape(n_rows, nb, binw)
    cnt = g.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = np.where(cnt > 0, (sub * g).sum(axis=2) / np.maximum(cnt, 1), np.nan)
    # fill empty bins by row median so the filter is defined
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rowmed = np.nanmedian(bm, axis=1)
    bm = np.where(np.isfinite(bm), bm, np.nan_to_num(rowmed, nan=0.0)[:, None])
    k = max(3, (window // binw) | 1)
    med = ndimage.median_filter(bm, size=(1, k), mode="mirror")
    centres = c0 + binw * (np.arange(nb) + 0.5) - 0.5
    out = np.zeros_like(R)
    cols = np.arange(c0, c1)
    # linear interpolation along columns, row by row (vectorised via index arithmetic)
    pos = np.clip((cols - centres[0]) / binw, 0, nb - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, nb - 1)
    t = pos - i0
    out[:, c0:c1] = med[:, i0] * (1 - t) + med[:, i1] * t
    return out


def line_statistic(residual: np.ndarray, variance: np.ndarray, mask: Optional[np.ndarray], geometry,
                   cfg: FindObjConfig, *, sign: int = 1):
    """2D matched-filter z map for compact blobs. Returns (zmax, iw, ispec, Rhp, w)."""
    f = cfg.findobj
    R = (residual if sign > 0 else -residual).astype(float)
    V = variance
    good = np.isfinite(R) & np.isfinite(V) & (V > 0) & ~geometry.slit_mask()
    if mask is not None:
        good &= ~mask
    w = np.where(good, 1.0 / np.where(good, V, 1.0), 0.0)
    R = np.where(good, R, 0.0)
    # remove slow spectral trend (continuum) per column, then a constant per row (sky-line residual)
    R = R - _spectral_trend(R, w)
    R = np.where(good, R, 0.0)
    # remove residuals extended ALONG THE SLIT (sky-line residuals from tilt/flexure/illumination
    # errors): running median along columns over ~line_bg_window px, computed on 4-px bins and
    # interpolated back. Compact blobs (<= 12 px FWHM) are preserved. A row-constant removal alone
    # left z ~ 100 sky-line residuals on real KOSMOS frames.
    R = R - _slit_background(R, good, geometry, int(f.get("line_bg_window", 61)))
    R = np.where(good, R, 0.0)
    Rw = R * w
    best = np.full(R.shape, -np.inf)
    iw_best = np.zeros(R.shape, dtype=np.int16)
    is_best = np.zeros(R.shape, dtype=np.int16)
    valid = good.copy()
    for iw, fx in enumerate(f["line_fwhm_spat"]):
        sx = fx * FWHM2SIG
        num_x = ndimage.gaussian_filter1d(Rw, sx, axis=1, mode="constant", truncate=3.0)
        den_x = ndimage.gaussian_filter1d(w, sx / np.sqrt(2), axis=1, mode="constant", truncate=3.0)
        for js, fy in enumerate(f["line_fwhm_spec"]):
            sy = fy * FWHM2SIG
            num = ndimage.gaussian_filter1d(num_x, sy, axis=0, mode="constant", truncate=3.0)
            den = ndimage.gaussian_filter1d(den_x, sy / np.sqrt(2), axis=0, mode="constant", truncate=3.0)
            # K*f = 2 pi sx sy G*f ; K^2*f = pi sx sy G'*f
            with np.errstate(divide="ignore", invalid="ignore"):
                z = np.where(den > 0, (2.0 * np.pi * sx * sy * num) / np.sqrt(np.pi * sx * sy * np.where(den > 0, den, 1.0)), 0.0)
            if f["z_renormalize"]:
                zv = z[valid]
                sc = _robust_scale(zv[:: max(1, zv.size // 20000)])
                if sc > f.get("z_renorm_min", 1.1):
                    z /= sc
            upd = z > best
            best[upd] = z[upd]
            iw_best[upd] = iw
            is_best[upd] = js
    best[~valid] = 0.0
    return best, iw_best, is_best, R, w


def detect_lines(residual: np.ndarray, variance: np.ndarray, mask: Optional[np.ndarray], geometry,
                 cfg: FindObjConfig, *, sign: int = 1, threshold: Optional[float] = None,
                 id_start: int = 0, continuum: Optional[List[DetectionCandidate]] = None
                 ) -> List[DetectionCandidate]:
    """Line-channel (compact blob) candidates above ``threshold``."""
    f = cfg.findobj
    thr = f["line_snr_thresh"] if threshold is None else threshold
    n_rows, n_cols = residual.shape
    zmax, iw, js, Rhp, w = line_statistic(residual, variance, mask, geometry, cfg, sign=sign)
    fx_max = max(f["line_fwhm_spat"])
    fy_max = max(f["line_fwhm_spec"])
    size = (int(2 * fy_max) | 1, int(2 * fx_max) | 1)
    locmax = (zmax == ndimage.maximum_filter(zmax, size=size, mode="constant")) & (zmax >= thr)
    valid_cols = _valid_columns(geometry, f["find_trim_edge"])
    locmax &= valid_cols[None, :]
    ys, xs = np.nonzero(locmax)
    order = np.argsort(zmax[ys, xs])[::-1]
    out: List[DetectionCandidate] = []
    for k in order:
        y0, x0 = int(ys[k]), int(xs[k])
        fx = f["line_fwhm_spat"][iw[y0, x0]]
        fy = f["line_fwhm_spec"][js[y0, x0]]
        sx, sy = fx * FWHM2SIG, fy * FWHM2SIG
        flags = []
        # cosmic-ray veto: single-pixel dominance of the matched-filter numerator
        hy, hx = int(np.ceil(2 * sy)), int(np.ceil(2 * sx))
        ya, yb = max(y0 - hy, 0), min(y0 + hy + 1, n_rows)
        xa, xb = max(x0 - hx, 0), min(x0 + hx + 1, n_cols)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        K = np.exp(-0.5 * (((yy - y0) / sy) ** 2 + ((xx - x0) / sx) ** 2))
        contrib = K * Rhp[ya:yb, xa:xb] * w[ya:yb, xa:xb]
        pos_c = np.sort(contrib[contrib > 0].ravel())[::-1]
        tot = pos_c.sum()
        # cosmic-ray veto: 1-3 px hits put most of the matched-filter numerator in <= 3 pixels;
        # a PSF-sized blob (>= 3 px x 2 rows FWHM) spreads it over many more
        if tot <= 0 or pos_c[:3].sum() / tot > f["line_cr_dominance"]:
            continue
        if (w[ya:yb, xa:xb] == 0).mean() > 0.5:
            continue
        # blobs on a continuum candidate's track are kept (a bright line also leaks into the
        # continuum collapse; dropping it lost bright line-only sources in A/B injection tests)
        # but flagged; no separate trace is made for them when that continuum trace exists.
        if continuum:
            for c in continuum:
                if c.sign == sign and abs(c.x_track(y0, n_rows) - x0) < max(2.0, c.fwhm):
                    flags.append(f"on_continuum:{c.cand_id}")
                    break
        # sub-pixel refinement
        xr = x0 + (_parabolic_peak(zmax[y0], x0) - x0)
        yr = y0 + (_parabolic_peak(zmax[:, x0], y0) - y0)
        half = max(int(np.ceil(2 * fy)), 5)
        cand = DetectionCandidate(cand_id=id_start + len(out), sign=sign, channel="line",
                                  x_ref=float(xr), y_ref=float(yr), fwhm=float(fx), z=float(zmax[y0, x0]),
                                  fwhm_spec=float(fy), row_window=(max(y0 - half, 0), min(y0 + half, n_rows - 1)),
                                  z_history=[float(zmax[y0, x0])], flags=flags)
        out.append(cand)
        if f["maxnumber_sci"] is not None and len(out) >= 3 * int(f["maxnumber_sci"]):
            break
    return out
