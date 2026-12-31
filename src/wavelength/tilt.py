"""
Spectral tilt ("smile") model for KOSMOS long-slit frames.

Per specs/002-faint-trace-detection/research.md §6 (decision D7). Lines of
constant wavelength are curved across the slit (measured 10-18 rows peak to
peak on 2025-02-01). The model gives the row offset of a constant-wavelength
curve relative to the reference column:

    Delta(x, y) = row(x) - row(x_ref)    for the curve through row y at x_ref,

fitted as a 2D Legendre polynomial in (column, row). The tilt-corrected
spectral coordinate of pixel (x, y) is t with y = t + Delta(x, t).

Conventions: rows = spectral axis, columns = spatial axis (constitution IV).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from numpy.polynomial import legendre as L
from scipy import ndimage, signal


def _to_unit(v, lo, hi):
    return 2.0 * (np.asarray(v, dtype=float) - lo) / (hi - lo) - 1.0


@dataclass
class TiltModel:
    """2D Legendre model of the row offset of constant-wavelength curves."""

    coeffs: np.ndarray                  # shape (order_spat + 1, order_spec + 1)
    x_domain: Tuple[float, float]
    y_domain: Tuple[float, float]
    x_ref: float
    rms: float = 0.0
    n_lines: int = 0
    n_points: int = 0
    source: str = "arc"
    flags: list = field(default_factory=list)

    def delta(self, x, y) -> np.ndarray:
        """Row offset Delta(x, y) (rows) of the constant-wavelength curve."""
        u, v = np.broadcast_arrays(_to_unit(x, *self.x_domain), _to_unit(y, *self.y_domain))
        return L.legval2d(u, v, self.coeffs)

    def tilt_coordinate(self, x, y, n_iter: int = 2) -> np.ndarray:
        """Row at the reference column of the constant-wavelength curve through (x, y)."""
        y = np.asarray(y, dtype=float)
        t = y - self.delta(x, y)
        for _ in range(n_iter - 1):
            t = y - self.delta(x, t)
        return t

    def tilt_image(self, shape) -> np.ndarray:
        """Tilt coordinate for every pixel of a frame of ``shape`` (rows, cols)."""
        rows, cols = np.indices(shape, dtype=float)
        return self.tilt_coordinate(cols, rows)

    @classmethod
    def identity(cls, shape) -> "TiltModel":
        """No tilt (lines parallel to rows)."""
        n_rows, n_cols = shape
        return cls(np.zeros((1, 1)), (0.0, float(n_cols - 1)), (0.0, float(n_rows - 1)),
                   x_ref=0.5 * (n_cols - 1), source="identity")

    @classmethod
    def parabolic(cls, shape, x_ref: float, half_width: float, edge_rows: float) -> "TiltModel":
        """Pure parabolic smile: Delta = edge_rows * ((x - x_ref)/half_width)**2 (for tests)."""
        n_rows, n_cols = shape
        x_domain = (x_ref - half_width, x_ref + half_width)
        # (u)^2 = (2/3) P2(u) + (1/3) P0(u), u in [-1, 1] over the domain
        c = np.zeros((3, 1))
        c[0, 0] = edge_rows / 3.0
        c[2, 0] = 2.0 * edge_rows / 3.0
        return cls(c, x_domain, (0.0, float(n_rows - 1)), x_ref=x_ref, source="parabolic")

    def to_dict(self) -> dict:
        return dict(coeffs=self.coeffs.tolist(), x_domain=list(self.x_domain),
                    y_domain=list(self.y_domain), x_ref=self.x_ref, rms=self.rms,
                    n_lines=self.n_lines, n_points=self.n_points, source=self.source,
                    flags=list(self.flags))


def _centroid(profile: np.ndarray, guess: float, half: int = 3, reach: int = 8) -> Optional[float]:
    """Peak centroid near ``guess`` after removing a local baseline."""
    n = profile.size
    k = int(round(guess))
    lo, hi = max(k - reach, 0), min(k + reach + 1, n)
    if hi - lo < 5:
        return None
    seg = profile[lo:hi]
    k2 = lo + int(np.argmax(seg))
    lo2, hi2 = max(k2 - half, 0), min(k2 + half + 1, n)
    w = profile[lo2:hi2] - np.median(profile[lo:hi])
    w = np.clip(w, 0, None)
    if w.sum() <= 0:
        return None
    return float(np.sum(w * np.arange(lo2, hi2)) / w.sum())


def find_lines(spectrum: np.ndarray, nlines: int = 25, min_sep: int = 15,
               nsigma: float = 10.0, window: int = 51, distance: int = 5) -> np.ndarray:
    """Rows of the strongest isolated emission lines in a 1D spectrum (rows)."""
    hp = spectrum - ndimage.median_filter(spectrum, size=window, mode="nearest")
    mad = 1.4826 * np.median(np.abs(hp - np.median(hp))) + 1e-12
    peaks, props = signal.find_peaks(hp, prominence=nsigma * mad, distance=distance)
    if peaks.size == 0:
        return peaks
    # isolation: no other peak above 20% of this one's height within min_sep
    heights = hp[peaks]
    keep = []
    for i, p in enumerate(peaks):
        near = np.abs(peaks - p) < min_sep
        near[i] = False
        if not np.any(heights[near] > 0.2 * heights[i]):
            keep.append(i)
    peaks = peaks[keep]
    heights = heights[keep]
    order = np.argsort(heights)[::-1][:nlines]
    return np.sort(peaks[order])


def fit_tilt_model(frame: np.ndarray, geometry, mask: Optional[np.ndarray] = None, *,
                   order_spat: int = 3, order_spec: int = 2, nlines: int = 25,
                   bin_cols: int = 20, source: str = "arc", nsigma_lines: float = 10.0,
                   margin_rows: int = 30) -> TiltModel:
    """Fit a tilt model from an arc (or sky-dominated science) frame.

    Parameters
    ----------
    frame : ndarray (rows, cols)
        Arc lamp frame (or science frame for ``source='sky'``); bias level
        need not be removed (a local baseline is subtracted).
    geometry : SlitGeometry
        Illuminated slit.
    mask : ndarray of bool, optional
        True for bad pixels (replaced by the column-bin median).
    order_spat, order_spec : int
        Legendre orders in column and row.
    nlines : int
        Number of strongest isolated lines to trace.
    bin_cols : int
        Column bin width for centroids.

    Returns
    -------
    TiltModel
    """
    frame = np.asarray(frame, dtype=float)
    if mask is not None:
        frame = np.where(mask, np.nan, frame)
    n_rows, n_cols = frame.shape
    x_ref = geometry.center
    c0 = int(round(x_ref))
    central = np.nanmedian(frame[:, max(c0 - geometry.px(10), geometry.col_min):c0 + geometry.px(10) + 1], axis=1)
    central = np.nan_to_num(central, nan=np.nanmedian(central))
    bin_cols, margin_rows = geometry.px(bin_cols), geometry.rows(margin_rows)
    near = dict(half=geometry.rows(3), reach=geometry.rows(8))
    lines = find_lines(central, min_sep=geometry.rows(15), nlines=nlines, nsigma=nsigma_lines, window=geometry.odd_rows(51),
                       distance=geometry.rows(5))
    lines = lines[(lines > margin_rows) & (lines < n_rows - margin_rows)]
    if lines.size < 3:
        raise ValueError(f"Too few lines ({lines.size}) to fit a tilt model")

    # column bins, ordered outward from the reference column
    starts = np.arange(geometry.col_min, geometry.col_max - bin_cols + 2, bin_cols)
    centers = starts + 0.5 * (bin_cols - 1)
    order = np.argsort(np.abs(centers - x_ref))
    xs, ys, ds = [], [], []
    for r0 in lines:
        ref_prof = central
        y_ref = _centroid(ref_prof, r0, **near)
        if y_ref is None:
            continue
        pred = {}
        for j in order:
            c = starts[j]
            lo, hi = max(int(y_ref) - geometry.rows(40), 0), min(int(y_ref) + geometry.rows(40) + 1, n_rows)
            prof = np.nanmedian(frame[lo:hi, c:c + bin_cols], axis=1)
            if not np.all(np.isfinite(prof)):
                continue
            # predict from the nearest already-measured bin
            done = [k for k in pred]
            if done:
                nearest = min(done, key=lambda k: abs(centers[k] - centers[j]))
                guess = pred[nearest]
            else:
                guess = y_ref
            yc = _centroid(prof, guess - lo, **near)
            if yc is None:
                continue
            yc += lo
            if done and abs(yc - guess) > geometry.rows(3.0):
                continue
            pred[j] = yc
            xs.append(centers[j])
            ys.append(y_ref)
            ds.append(yc - y_ref)
    xs, ys, ds = map(np.asarray, (xs, ys, ds))
    if xs.size < (order_spat + 1) * (order_spec + 1) + 5:
        raise ValueError("Too few tilt measurements")

    x_domain = (float(geometry.col_min), float(geometry.col_max))
    y_domain = (0.0, float(n_rows - 1))
    u, v = _to_unit(xs, *x_domain), _to_unit(ys, *y_domain)
    A = L.legvander2d(u, v, [order_spat, order_spec])
    good = np.ones(xs.size, dtype=bool)
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(A[good], ds[good], rcond=None)
        resid = ds - A @ coef
        sig = 1.4826 * np.median(np.abs(resid[good])) + 1e-6
        new = np.abs(resid) < 3.0 * max(sig, 0.05)
        if np.array_equal(new, good):
            break
        good = new
    coeffs = coef.reshape(order_spat + 1, order_spec + 1)
    model = TiltModel(coeffs, x_domain, y_domain, x_ref=float(x_ref),
                      rms=float(np.sqrt(np.mean(resid[good] ** 2))),
                      n_lines=int(np.unique(ys[good]).size), n_points=int(good.sum()), source=source)
    # shift so that Delta(x_ref, y) ~ 0 (centroid reference column vs bin centres)
    return model


def fit_tilt_model_with_fallback(arc: Optional[np.ndarray], science: Optional[np.ndarray], geometry,
                                 *, max_rms: float = 0.3, **kw) -> TiltModel:
    """Fit from the arc; fall back to science sky lines (spec edge case)."""
    errors = []
    for frame, src in ((arc, "arc"), (science, "sky")):
        if frame is None:
            continue
        try:
            model = fit_tilt_model(frame, geometry, source=src, **kw)
        except ValueError as exc:
            errors.append(f"{src}: {exc}")
            continue
        if model.rms > max_rms:
            model.flags.append("tilt_rms_high")
            warnings.warn(f"Tilt model RMS {model.rms:.2f} rows exceeds {max_rms}")
        return model
    raise ValueError("Tilt model could not be fitted: " + "; ".join(errors))
