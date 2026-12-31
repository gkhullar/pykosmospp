"""
Global sky model for KOSMOS long-slit frames (002 research.md §6, decision D7).

PypeIt-style global sky, simplified:

    M(x, y) = S(t) * (1 + p(x)) + q(x, y)

* t = tilt-corrected spectral coordinate (row at the slit-centre column of the
  constant-wavelength curve through the pixel; TiltModel). Curved sky lines
  (10-18 rows peak-to-peak on KOSMOS) are therefore modelled correctly.
* S = cubic least-squares b-spline in t, knots every ``bspline_spacing`` rows
  (PypeIt SkySubPar.bspline_spacing, PypeIt default 0.6; KOSMOS default 0.3 because the
  wide-slit sky lines are flat-topped with steep edges — 0.6 left sky-line residuals that
  produced false line blobs in injection tests, 0.3 matches the true-sky result).
* p = slit-illumination polynomial in column (no constant term), order
  ``sky_spatial_order``; disabled by ``no_poly`` (PypeIt semantics).
* q = additive low-order polynomial in column (no constant term) per
  ``superblock_rows`` block, linearly interpolated in row; disabled by no_poly.
* Weighted by 1/V with iterative two-sided rejection at ``sky_sigrej``.

The same routine fits residual sky in A-B difference frames (FR-002).
Conventions: rows = spectral, columns = spatial (constitution IV).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
from numpy.polynomial import legendre as L
from scipy.interpolate import BSpline
from scipy.linalg import solveh_banded
from scipy.ndimage import median_filter as _median_filter


def ndimage_median(v, k):
    return _median_filter(v, size=int(k), mode="nearest")


@dataclass
class SkyModel:
    """Sky (or residual-sky) model image and fit metadata (data-model §3)."""

    model: np.ndarray
    mask_used: np.ndarray
    pass_index: int = 0
    params: dict = field(default_factory=dict)
    illum_term: Optional[np.ndarray] = None   # part of ``model`` from the per-column illumination
    bridge_term: Optional[np.ndarray] = None  # to add under masked objects for extraction; not in ``model``, so that lists stay as marked

    @property
    def for_extraction(self) -> np.ndarray:
        return self.model if self.bridge_term is None else self.model + self.bridge_term


def _knots(t: np.ndarray, spacing: float, k: int = 3, min_per_span: int = 4) -> np.ndarray:
    """Full knot vector with interior knots every ``spacing``; knots are dropped where a span
    would hold fewer than ``min_per_span`` data points (Schoenberg-Whitney safety).
    ``t`` need not be sorted."""
    tmin, tmax = float(np.min(t)), float(np.max(t))
    cand = np.arange(tmin + spacing, tmax - 0.5 * spacing, spacing)
    if cand.size:
        edges = np.concatenate([[tmin], cand, [tmax + 1e-9]])
        counts, _ = np.histogram(t, bins=edges)
        cum = np.cumsum(counts)
        keep, last = [], 0
        total = cum[-1]
        for j, kn in enumerate(cand):
            if cum[j] - last >= min_per_span and total - cum[j] >= min_per_span:
                keep.append(kn)
                last = cum[j]
        cand = np.asarray(keep)
    return np.concatenate([[tmin] * (k + 1), cand, [tmax] * (k + 1)])


def _lsq_bspline(t: np.ndarray, y: np.ndarray, w: np.ndarray, knots: np.ndarray, k: int = 3) -> BSpline:
    """Weighted least-squares B-spline via a sparse design matrix and banded normal equations
    (scipy's make_lsq_spline is ~100x slower at 5e6 points)."""
    tt = np.clip(t, knots[0], np.nextafter(knots[-1], -np.inf))
    B = BSpline.design_matrix(tt, knots, k).tocsr()
    Bw = B.multiply(w[:, None]).tocsr()
    N = (Bw.T @ Bw).tocsr()
    rhs = np.asarray(Bw.T @ (y * w)).ravel()
    m = N.shape[0]
    ab = np.zeros((k + 1, m))
    for d in range(k + 1):
        ab[k - d, d:] = N.diagonal(d)
    ab[k] += 1e-10 * max(ab[k].max(), 1e-30)        # tiny ridge for empty-edge stability
    c = solveh_banded(ab, rhs, lower=False)
    return BSpline(knots, c, k, extrapolate=True)


def _distinct_fraction(t: np.ndarray) -> float:
    frac = np.abs(t - np.round(t))
    return float(np.mean(frac > 1e-3))


def _bridge(values: np.ndarray, good: np.ndarray, reach: int = 15) -> np.ndarray:
    """Fill the gaps between the indices ``good`` with a straight line between the means of up to ``reach`` good columns on each side.

    A line between the two columns next to the gap would carry their noise over the whole width of a masked object.
    """
    out = np.interp(np.arange(values.size), good, values[good])
    for k in np.flatnonzero(np.diff(good) > 1):
        left, right = good[max(k - reach + 1, 0):k + 1], good[k + 1:k + 1 + reach]
        gap = np.arange(good[k] + 1, good[k + 1])
        out[gap] = np.interp(gap, [left.mean(), right.mean()], [values[left].mean(), values[right].mean()])
    return out


def fit_global_sky(data: np.ndarray, variance: np.ndarray, mask: Optional[np.ndarray], geometry,
                   tilt=None, *, bspline_spacing: float = 0.3, sky_sigrej: float = 3.0,
                   no_poly: bool = False, sky_spatial_order: int = 2, sky_niter: int = 3,
                   superblock_rows: int = 256, max_mask_frac: float = 0.8,
                   pass_index: int = 0, t_image: Optional[np.ndarray] = None,
                   illum_columns: bool = False, illum_smooth: int = 3) -> SkyModel:
    """Fit the global sky model.

    Parameters
    ----------
    data, variance : ndarray (rows, cols)
        Frame (or A-B difference) in electrons and its variance.
    mask : ndarray of bool or None
        True = exclude (bad pixels, cosmic rays, objects).
    geometry : SlitGeometry
        Illuminated slit; pixels outside are excluded and get model 0.
    tilt : TiltModel or None
        Spectral tilt; None = sky lines parallel to rows.
    t_image : ndarray, optional
        Precomputed tilt coordinate image (saves time across loop passes).

    Returns
    -------
    SkyModel
    """
    data = np.asarray(data, dtype=float)
    variance = np.asarray(variance, dtype=float)
    n_rows, n_cols = data.shape
    inslit = ~geometry.slit_mask()
    good = inslit & np.isfinite(data) & np.isfinite(variance) & (variance > 0)
    if mask is not None:
        good &= ~mask
    params = dict(bspline_spacing=bspline_spacing, sky_sigrej=sky_sigrej, no_poly=no_poly,
                  sky_spatial_order=sky_spatial_order, sky_niter=sky_niter,
                  superblock_rows=superblock_rows, flags=[])

    masked_frac = 1.0 - good.sum() / max(inslit.sum(), 1)
    if masked_frac > max_mask_frac:
        warnings.warn(f"Sky fit: {masked_frac:.2f} of slit masked (> max_mask_frac={max_mask_frac}); "
                      "returning zero sky")
        params["flags"].append("max_mask_frac")
        return SkyModel(np.zeros_like(data), ~good, pass_index, params)

    if t_image is None:
        if tilt is None:
            t_image = np.broadcast_to(np.arange(n_rows, dtype=float)[:, None], data.shape)
        else:
            t_image = tilt.tilt_image(data.shape)

    rows_img = np.broadcast_to(np.arange(n_rows, dtype=float)[:, None], data.shape)
    cols = np.arange(n_cols, dtype=float)
    u_cols = 2.0 * (cols - geometry.col_min) / max(geometry.col_max - geometry.col_min, 1) - 1.0

    # spatial bases (no constant term)
    order = int(sky_spatial_order)
    use_poly = (not no_poly) and order >= 1
    if use_poly:
        V = L.legvander(u_cols, order)[:, 1:]          # (n_cols, order)
    p_cols = np.zeros(n_cols)
    q_img = np.zeros_like(data)

    # integer-valued t (no tilt): use per-row weighted means instead of a spline
    sel_all = np.where(good.ravel())[0]
    t_flat_all = t_image.ravel()
    use_rows_only = _distinct_fraction(t_flat_all[sel_all[:: max(1, sel_all.size // 20000)]]) < 0.05
    if use_rows_only:
        params["flags"].append("row_means_no_tilt")

    S_img = np.zeros_like(data)
    fit_mask = good.copy()
    n_rej = 0
    for it in range(max(1, sky_niter)):
        sel = np.where(fit_mask.ravel())[0]
        gain_x = (1.0 + p_cols)[None, :]
        y_fit = ((data - q_img) / gain_x).ravel()[sel]
        w = (gain_x / np.sqrt(variance)).ravel()[sel]
        if use_rows_only:
            r_sel = (sel // n_cols)
            wsum = np.bincount(r_sel, weights=w ** 2, minlength=n_rows)
            ysum = np.bincount(r_sel, weights=w ** 2 * y_fit, minlength=n_rows)
            S_rows = np.where(wsum > 0, ysum / np.maximum(wsum, 1e-30), np.nan)
            ok = np.isfinite(S_rows)
            S_rows = np.interp(np.arange(n_rows), np.where(ok)[0], S_rows[ok])
            S_img = np.broadcast_to(S_rows[:, None], data.shape).copy()
        else:
            t_sel = t_flat_all[sel]
            knots = _knots(t_sel, bspline_spacing)
            spl = _lsq_bspline(t_sel, y_fit, w, knots)
            tt = np.clip(t_image, knots[0], knots[-1])
            S_img = spl(tt.ravel()).reshape(data.shape)

        if use_poly:
            # illumination p(x): fit (data - q)/S - 1 with weights S^2/V
            S_safe = np.where(np.abs(S_img) > 1e-6, S_img, 1e-6)
            ratio = (data - q_img) / S_safe - 1.0
            wr = (S_img ** 2 / variance) * fit_mask
            col_w = wr.sum(axis=0)
            col_r = np.where(col_w > 0, (wr * ratio).sum(axis=0) / np.maximum(col_w, 1e-30), 0.0)
            ok = col_w > 0
            if ok.sum() > order + 2 and np.median(S_img[fit_mask]) > 0:
                coef, *_ = np.linalg.lstsq(V[ok] * np.sqrt(col_w[ok])[:, None],
                                           col_r[ok] * np.sqrt(col_w[ok]), rcond=None)
                p_cols = V @ coef
                p_cols = np.clip(p_cols, -0.9, 10.0)
            # additive q(x, y) per superblock
            resid = data - S_img * (1.0 + p_cols)[None, :]
            wq = fit_mask / variance
            centres, coefs = [], []
            for r0 in range(0, n_rows, superblock_rows):
                r1 = min(r0 + superblock_rows, n_rows)
                cw = wq[r0:r1].sum(axis=0)
                cr = np.where(cw > 0, (wq[r0:r1] * resid[r0:r1]).sum(axis=0) / np.maximum(cw, 1e-30), 0.0)
                ok = cw > 0
                if ok.sum() > order + 2:
                    c, *_ = np.linalg.lstsq(V[ok] * np.sqrt(cw[ok])[:, None], cr[ok] * np.sqrt(cw[ok]), rcond=None)
                else:
                    c = np.zeros(order)
                centres.append(0.5 * (r0 + r1 - 1))
                coefs.append(c)
            centres = np.asarray(centres)
            coefs = np.asarray(coefs)               # (n_blocks, order)
            rows = np.arange(n_rows)
            coef_rows = np.stack([np.interp(rows, centres, coefs[:, j]) for j in range(order)], axis=1)
            q_img = coef_rows @ V.T                 # (n_rows, n_cols)

        model = S_img * (1.0 + p_cols)[None, :] + q_img
        if it < sky_niter - 1:
            chi = (data - model) / np.sqrt(variance)
            new_mask = good & (np.abs(chi) < sky_sigrej)
            n_rej = int(good.sum() - new_mask.sum())
            fit_mask = new_mask

    model = S_img * (1.0 + p_cols)[None, :] + q_img
    illum_term = bridge_term = None
    if illum_columns:
        # Non-parametric slit-illumination function: per-column multiplicative factor estimated
        # with weights S^2/V, i.e. dominated by bright sky lines, so continuum of a
        # source that drifts across columns leaks only weakly. A source parallel to the columns is
        # degenerate with this term; the loop reports those (``straight_trace``). Masked columns (objects) are interpolated. On real KOSMOS frames the
        # slit function has ~2.8% rms column-scale structure that a smooth polynomial cannot
        # follow; it raised the off-source z scatter of the continuum collapse 16x -> 5x after
        # this term (research 002 §6).
        resid = data - model
        wq = fit_mask / variance
        num = (wq * S_img * resid).sum(axis=0)
        den = (wq * S_img * S_img).sum(axis=0)
        okc = inslit[0] & (den > 0) & (fit_mask.sum(axis=0) > 0.5 * n_rows)
        if okc.sum() > 10:
            pc = np.zeros(n_cols)
            pc[okc] = num[okc] / den[okc]
            idx = np.where(okc)[0]
            steady = _bridge(pc, idx)
            pc = np.interp(np.arange(n_cols), idx, pc[idx])
            if illum_smooth and illum_smooth > 1:
                pc, steady = ndimage_median(pc, illum_smooth), ndimage_median(steady, illum_smooth)
            illum_term, bridge_term = S_img * pc[None, :], S_img * (steady - pc)[None, :]
            illum_term[~inslit] = bridge_term[~inslit] = 0.0
            model = model + illum_term
            params["illum_columns_rms"] = float(np.std(pc[geometry.col_min:geometry.col_max + 1]))
    model[~inslit] = 0.0
    params["rejected_frac"] = n_rej / max(good.sum(), 1)
    params["illum_poly"] = p_cols[geometry.col_min:geometry.col_max + 1:max(1, geometry.length // 8)].tolist()
    return SkyModel(model, ~fit_mask, pass_index, params, illum_term, bridge_term)


def object_mask(shape, items: Iterable, geometry=None, *, local_maskwidth: float = 4.0,
                min_halfwidth: float = 6.0, row_pad_fwhm: float = 2.0) -> np.ndarray:
    """Mask (True) around detected objects for the masked sky fit (step S3).

    Half-width = max(min_halfwidth, local_maskwidth * FWHM / 2) (PypeIt local_maskwidth is in
    FWHM units). Continuum candidates/traces are masked on every row; line candidates only
    inside their row window, padded by ``row_pad_fwhm`` x spectral FWHM.
    """
    n_rows, n_cols = shape
    m = np.zeros(shape, dtype=bool)
    rows = np.arange(n_rows)
    cols = np.arange(n_cols)[None, :]
    for it in items:
        fwhm = float(getattr(it, "fwhm", 5.0) or 5.0)
        if not np.isfinite(fwhm):
            fwhm = 5.0
        hw = max(min_halfwidth, local_maskwidth * fwhm / 2.0)
        if hasattr(it, "x_track"):
            x = it.x_track(rows, n_rows)
        else:
            x = it.x_at(rows)
        rw = getattr(it, "row_window", None)
        if getattr(it, "channel", "continuum") == "line" and rw is not None:
            pad = row_pad_fwhm * float(getattr(it, "fwhm_spec", 0) or 0)
            r_lo, r_hi = max(int(rw[0] - pad), 0), min(int(rw[1] + pad) + 1, n_rows)
        else:
            r_lo, r_hi = 0, n_rows
        sub = np.abs(cols - x[r_lo:r_hi, None]) <= hw
        m[r_lo:r_hi] |= sub
    return m
