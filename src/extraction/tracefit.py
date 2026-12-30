"""
Trace fitting for 002 object finding (research.md §5, decision D6; FR-010).

Direct trace: matched-filter centroids in spectral blocks (number of blocks set
so each has z ~ block_z_min), Legendre fit of column vs row with PypeIt-style
``trace_npoly`` (reduced automatically when few blocks are usable),
``trace_maxdev`` rejection, ``trace_maxshift`` re-centring and ``trace_min_max``.
This is the block-centroid + smooth-model approach of pyKOSMOS/specreduce
``FitTrace`` with PypeIt's parameters.

Crutch trace (when direct tracing fails, or for line-only sources): the shape of
a reference trace (standard star — PypeIt ``use_std_trace`` — or the brightest
direct-traced source in the frame) shifted by a fitted OFFSET ONLY. No
differential-refraction slope is fitted (neither pyKOSMOS nor PypeIt does; D6);
a residual-slope diagnostic is recorded instead. Without a reference the trace is
slit-parallel (flagged).

Conventions: rows = spectral, columns = spatial (constitution IV).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from numpy.polynomial import legendre as L
from scipy import ndimage

from ..models import Trace
from .findobj import collapse_blocks, gaussian_kernel_pixels, FWHM2SIG
from .findobj_types import DetectionCandidate, FindObjConfig


def _row_range(n_rows: int, trace_min_max) -> tuple:
    if trace_min_max is None:
        return 0, n_rows - 1
    return max(int(trace_min_max[0]), 0), min(int(trace_min_max[1]), n_rows - 1)


def _legendre_fit(y, x, w, order, domain):
    lo, hi = domain
    u = 2.0 * (y - lo) / (hi - lo) - 1.0
    return L.legfit(u, x, order, w=w)


def _legendre_eval(coeffs, rows, domain):
    lo, hi = domain
    return L.legval(2.0 * (np.asarray(rows, float) - lo) / (hi - lo) - 1.0, coeffs)


def _block_profiles(R, V, mask, geometry, n_blocks, fwhm, row_range, clip_sigma):
    N, W, rows = collapse_blocks(R, V, mask, geometry, n_blocks=n_blocks,
                                 find_min_max=row_range, clip_sigma=clip_sigma)
    prof, _ = gaussian_kernel_pixels(fwhm)
    F = ndimage.correlate1d(N, prof, axis=1, mode="constant")
    G = ndimage.correlate1d(W, prof ** 2, axis=1, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        zb = np.where(G > 0, F / np.sqrt(np.where(G > 0, G, 1.0)), 0.0)
    return F, G, zb, rows


def _peak_near(zrow: np.ndarray, x_pred: float, half: float):
    n = zrow.size
    lo, hi = max(int(np.floor(x_pred - half)), 1), min(int(np.ceil(x_pred + half)), n - 2)
    if hi <= lo:
        return None, 0.0
    k = lo + int(np.argmax(zrow[lo:hi + 1]))
    a, b, c = zrow[k - 1], zrow[k], zrow[k + 1]
    den = a - 2 * b + c
    xk = k + (0.5 * (a - c) / den if den < 0 else 0.0)
    return float(xk), float(b)


def fit_trace(residual: np.ndarray, variance: np.ndarray, mask: Optional[np.ndarray], geometry,
              cand: DetectionCandidate, cfg: FindObjConfig, *, reference: Optional[Trace] = None,
              reference_method: str = "std_crutch", trace_id: int = 0) -> Trace:
    """Fit a trace for a candidate; falls back to a crutch when direct tracing fails."""
    if cand.channel == "line":
        return crutch_trace(residual, variance, mask, geometry, cand, reference, cfg,
                            reference_method=reference_method, trace_id=trace_id)
    tc = cfg.trace
    n_rows = residual.shape[0]
    R = residual if cand.sign > 0 else -residual
    r_lo, r_hi = _row_range(n_rows, tc["trace_min_max"])
    domain = (0.0, float(n_rows - 1))
    n_blocks = int(np.clip(np.floor((max(cand.z, 0.0) / tc["block_z_min"]) ** 2),
                           tc["min_trace_blocks"], tc["max_trace_blocks"]))
    F, G, zb, brows = _block_profiles(R, variance, mask, geometry, n_blocks, cand.fwhm,
                                      (r_lo, r_hi), cfg.findobj["clip_sigma"])
    sig = cand.fwhm * FWHM2SIG
    half0 = max(2.0 * sig, 3.0)
    x_pred = cand.x_track(brows, n_rows)
    xs = np.full(n_blocks, np.nan)
    es = np.full(n_blocks, np.nan)
    zs = np.zeros(n_blocks)
    coeffs = None
    good = np.zeros(n_blocks, dtype=bool)
    n_iter = max(1, min(int(tc["find_numiterfit"]), 4))
    for it in range(n_iter):
        half = half0 if it == 0 else max(float(tc["trace_maxshift"]) * 2.0, 1.5 * sig)
        for b in range(n_blocks):
            xk, zk = _peak_near(zb[b], x_pred[b], half)
            if xk is None:
                continue
            xs[b], zs[b] = xk, zk
            es[b] = max(sig * np.sqrt(2.0) / max(zk, 0.5), 0.05)
        good = np.isfinite(xs) & (zs >= 1.5)
        if it > 0:
            good &= np.abs(xs - x_pred) <= max(float(tc["trace_maxshift"]) * 3.0, half)
        if good.sum() < tc["min_trace_blocks"]:
            break
        order = int(min(tc["trace_npoly"], max(1, good.sum() // 4)))
        sel = good.copy()
        for _ in range(5):
            coeffs = _legendre_fit(brows[sel], xs[sel], 1.0 / es[sel], order, domain)
            res = xs - _legendre_eval(coeffs, brows, domain)
            new = good & (np.abs(res) <= max(float(tc["trace_maxdev"]), 0.0) + 2.0 * es)
            if new.sum() < tc["min_trace_blocks"] or np.array_equal(new, sel):
                break
            sel = new
        good = sel
        x_pred = _legendre_eval(coeffs, brows, domain)

    rows = np.arange(n_rows)
    if coeffs is not None and good.sum() >= tc["min_trace_blocks"]:
        res = xs[good] - _legendre_eval(coeffs, brows[good], domain)
        dof = max(good.sum() - (len(coeffs)), 1)
        redchi2 = float(np.sum((res / es[good]) ** 2) / dof)
        x_all = _legendre_eval(coeffs, rows, domain)
        inside = (x_all.min() >= geometry.col_min) and (x_all.max() <= geometry.col_max)
        if redchi2 <= tc["max_redchi2"] and inside:
            rms = float(np.sqrt(np.average(res ** 2, weights=1.0 / es[good] ** 2)))
            flags = []
            slope = np.polyfit(brows[good], res, 1, w=1.0 / es[good])[0] * n_rows
            if abs(slope) > 1.0:
                flags.append(f"resid_slope={slope:.2f}px")
            return Trace(trace_id, x_all, rows, cand.z, sign=cand.sign, status=cand.status,
                         trace_method="direct", legendre_coeffs=coeffs, legendre_domain=domain, rms=rms,
                         n_blocks_used=int(good.sum()), fwhm=cand.fwhm, channel="continuum",
                         candidate_id=cand.cand_id, flags=flags)
    return crutch_trace(residual, variance, mask, geometry, cand, reference, cfg,
                        reference_method=reference_method, trace_id=trace_id)


def crutch_trace(residual: np.ndarray, variance: np.ndarray, mask: Optional[np.ndarray], geometry,
                 cand: DetectionCandidate, reference: Optional[Trace], cfg: FindObjConfig, *,
                 reference_method: str = "std_crutch", trace_id: int = 0) -> Trace:
    """Reference-shape trace shifted by a fitted offset (or slit-parallel without reference)."""
    n_rows = residual.shape[0]
    rows = np.arange(n_rows)
    domain = (0.0, float(n_rows - 1))
    flags = []
    if reference is None:
        x0 = float(cand.x_track(cand.y_ref, n_rows))
        x_all = np.full(n_rows, x0)
        flags.append("no_reference")
        return Trace(trace_id, x_all, rows, cand.z, sign=cand.sign, status=cand.status,
                     trace_method="slit_parallel", legendre_coeffs=np.array([x0]), legendre_domain=domain,
                     fwhm=cand.fwhm, channel=cand.channel, row_window=cand.row_window,
                     candidate_id=cand.cand_id, flags=flags)
    shape = reference.x_at(rows)
    if cand.channel == "line":
        offset = float(cand.x_ref - reference.x_at(cand.y_ref))
    else:
        R = residual if cand.sign > 0 else -residual
        n_blocks = int(cfg.findobj["n_spec_blocks"])
        F, G, _, brows = _block_profiles(R, variance, mask, geometry, n_blocks, cand.fwhm,
                                         _row_range(n_rows, cfg.trace["trace_min_max"]),
                                         cfg.findobj["clip_sigma"])
        cols = np.arange(F.shape[1], dtype=float)
        ref_b = reference.x_at(brows)
        d0 = float(cand.x_track(cand.y_ref, n_rows) - reference.x_at(cand.y_ref))
        grid = d0 + np.arange(-2.0 * cand.fwhm, 2.0 * cand.fwhm + 0.05, 0.1)
        best, best_z = d0, -np.inf
        for d in grid:
            num = sum(np.interp(ref_b[b] + d, cols, F[b]) for b in range(F.shape[0]))
            den = sum(np.interp(ref_b[b] + d, cols, G[b]) for b in range(G.shape[0]))
            zz = num / np.sqrt(den) if den > 0 else -np.inf
            if zz > best_z:
                best, best_z = d, zz
        offset = float(best)
    x_all = shape + offset
    coeffs = None
    if reference.legendre_coeffs is not None:
        coeffs = np.array(reference.legendre_coeffs, dtype=float)
        # reference domain may differ; refit on our domain for a self-contained record
    coeffs = _legendre_fit(rows[::16].astype(float), x_all[::16], None, 5, domain)
    return Trace(trace_id, x_all, rows, cand.z, sign=cand.sign, status=cand.status,
                 trace_method=reference_method, legendre_coeffs=coeffs, legendre_domain=domain,
                 reference_trace_id=reference.trace_id, offset=offset, fwhm=cand.fwhm,
                 channel=cand.channel, row_window=cand.row_window, candidate_id=cand.cand_id, flags=flags)


def save_trace_table(traces, path) -> None:
    """Write traces (Legendre coefficients + samples) as a FITS table (reference-trace file)."""
    from astropy.table import Table
    rows = []
    for t in traces:
        c = np.zeros(8)
        if t.legendre_coeffs is not None:
            c[: min(8, len(t.legendre_coeffs))] = np.asarray(t.legendre_coeffs)[:8]
        lo, hi = t.legendre_domain if t.legendre_domain is not None else (0.0, float(len(t.spectral_pixels) - 1))
        rows.append(dict(trace_id=t.trace_id, sign=t.sign, method=t.trace_method, status=t.status,
                         z=float(t.snr_estimate), fwhm=float(t.fwhm), dom_lo=lo, dom_hi=hi, coeffs=c,
                         n_rows=len(t.spectral_pixels)))
    Table(rows=rows).write(path, overwrite=True)


def load_reference_trace(path, which: str = "brightest") -> Trace:
    """Read a reference trace (e.g. standard star) written by :func:`save_trace_table`."""
    from astropy.table import Table
    tab = Table.read(path)
    tab = tab[tab["sign"] > 0] if "sign" in tab.colnames else tab
    i = int(np.argmax(tab["z"])) if which == "brightest" else 0
    r = tab[i]
    n_rows = int(r["n_rows"])
    coeffs = np.trim_zeros(np.asarray(r["coeffs"], float), "b")
    if coeffs.size == 0:
        coeffs = np.array([0.0])
    dom = (float(r["dom_lo"]), float(r["dom_hi"]))
    rows = np.arange(n_rows)
    x = _legendre_eval(coeffs, rows, dom)
    return Trace(int(r["trace_id"]), x, rows, float(r["z"]), trace_method=str(r["method"]),
                 legendre_coeffs=coeffs, legendre_domain=dom, fwhm=float(r["fwhm"]))
