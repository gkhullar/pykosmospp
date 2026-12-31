"""Joint extraction of close neighbours, and stacking of repeated exposures.

A trace a few FWHM from a brighter one cannot be extracted on its own: its aperture
collects the neighbour's wings. Here every row is fitted at once with one profile per
object plus a constant, which is optimal extraction generalised to several objects.
"""

import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares


def moffat_or_gauss(kind: str, *pars) -> Callable[[np.ndarray], np.ndarray]:
    """Unit-peak profile: ('gauss', sigma) or ('moffat', scale, beta)."""
    if kind == "gauss":
        return lambda d: np.exp(-0.5 * (d / pars[0]) ** 2)
    if kind == "moffat":
        return lambda d: (1.0 + (d / pars[0]) ** 2) ** (-pars[1])
    raise ValueError(f"Unknown profile kind '{kind}'")


def stacked_profile(residual: np.ndarray, variance: np.ndarray, mask: np.ndarray, track: np.ndarray,
                    offsets: np.ndarray, rows: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Mean spatial profile and its error at column ``track(row) + offsets``."""
    rows = np.arange(residual.shape[0]) if rows is None else np.asarray(rows)
    x = track[rows][:, None] + offsets[None, :]
    k = np.floor(x).astype(int)
    f = x - k
    rr = rows[:, None]
    good = ~(mask[rr, k] | mask[rr, k + 1])
    d = residual[rr, k] * (1 - f) + residual[rr, k + 1] * f
    v = variance[rr, k] * (1 - f) ** 2 + variance[rr, k + 1] * f ** 2
    n = np.maximum(good.sum(axis=0), 1)
    return np.where(good, d, 0).sum(axis=0) / n, np.sqrt(np.where(good, v, 0).sum(axis=0)) / n


def fit_blend(offsets: np.ndarray, profile: np.ndarray, error: np.ndarray, guesses: Sequence[float],
              extended: int = 0, max_shift: float = 5.0, bin_x: int = 1) -> List[Dict]:
    """Fit one component per guessed offset (Gaussian; Moffat for index ``extended``) + linear background.

    Returns one dict per object: offset, offset_err, amplitude, amplitude_err, profile and its
    description. Limits of the widths are converted with ``bin_x``. Errors are inflated by the square root of the reduced chi-square if above 1.
    """
    guesses = np.asarray(guesses, float)
    p0, lo, hi = [0.0, 0.0], [-np.inf, -np.inf], [np.inf, np.inf]
    for i, g in enumerate(guesses):
        amp = max(float(np.interp(g, offsets, profile)), 1e-3)
        shape0, shape_lo, shape_hi = ([5.0, 2.0], [1.0, 0.7], [40.0, 8.0]) if i == extended else ([2.7], [1.3], [6.0])
        if bin_x != 1:                    # sigma or Moffat scale; beta has no unit
            shape0, shape_lo, shape_hi = ([v[0] / bin_x] + v[1:] for v in (shape0, shape_lo, shape_hi))
        p0 += [amp, g] + shape0
        lo += [-np.inf, g - max_shift] + shape_lo
        hi += [np.inf, g + max_shift] + shape_hi

    def unpack(p):
        out, j = [], 2
        for i in range(guesses.size):
            n = 2 if i == extended else 1
            out.append((j, p[j], p[j + 1], ("moffat" if n == 2 else "gauss", *p[j + 2:j + 2 + n])))
            j += 2 + n
        return out

    def resid(p):
        m = p[0] + p[1] * offsets
        for _, a, c, desc in unpack(p):
            m = m + a * moffat_or_gauss(*desc)(offsets - c)
        return (profile - m) / error

    fit = least_squares(resid, p0, bounds=(lo, hi), x_scale=np.maximum(np.abs(p0), 1.0))
    scale = max(2 * fit.cost / max(offsets.size - len(p0), 1), 1.0)
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * scale
    return [dict(offset=c, offset_err=float(np.sqrt(cov[j + 1, j + 1])), amplitude=a,
                 amplitude_err=float(np.sqrt(cov[j, j])), description=desc, profile=moffat_or_gauss(*desc))
            for j, a, c, desc in unpack(fit.x)]


def extract_joint(residual: np.ndarray, variance: np.ndarray, mask: np.ndarray, track: np.ndarray,
                  components: Sequence[Dict], pad: float = 15.0) -> Tuple[np.ndarray, np.ndarray]:
    """Total flux and error of each component at every row (arrays: n_components x n_rows).

    Weighted linear least squares per row with a free constant background. Rows in which a
    component's profile is less than half usable are NaN for that component.
    """
    n_rows, n_cols = residual.shape
    offs = np.array([c["offset"] for c in components])
    flux = np.full((len(components), n_rows), np.nan)
    err = np.full_like(flux, np.nan)
    wide = np.arange(-200, 201)
    norm = np.array([c["profile"](wide).sum() for c in components])
    for y in range(n_rows):
        a = max(int(track[y] + offs.min() - pad), 0)
        b = min(int(track[y] + offs.max() + pad) + 1, n_cols)
        x = np.arange(a, b)
        P = np.array([c["profile"](x - track[y] - c["offset"]) / s for c, s in zip(components, norm)])
        g = ~mask[y, a:b] & (variance[y, a:b] > 0) & np.isfinite(residual[y, a:b])
        usable = P[:, g].sum(axis=1) > 0.5 * P.sum(axis=1)
        if g.sum() < len(components) + 3:
            continue
        w = 1.0 / np.sqrt(variance[y, a:b][g])
        A = np.vstack([P[:, g], np.ones(g.sum())]).T * w[:, None]
        cov = np.linalg.pinv(A.T @ A)
        sol = cov @ (A.T @ (residual[y, a:b][g] * w))
        flux[usable, y] = sol[:-1][usable]
        err[usable, y] = np.sqrt(np.diag(cov)[:-1])[usable]
    return flux, err


def coadd(wave: np.ndarray, spectra: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
          scale: bool = True, reject: float = 5.0, weights: str = "variance") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse-variance mean of (wavelength, flux, error) spectra on ``wave``.

    With ``scale`` each spectrum is first multiplied to match the mean flux of the
    highest-S/N one (slit losses change between exposures). Pixels that disagree by more
    than ``reject`` sigma between two exposures keep only the lower value, which removes
    cosmic rays missed in a single frame; with three or more, pixels far above the median are dropped.
    ``weights``: "variance" weighs every pixel by its own error, "constant" gives each spectrum one weight, which does not
    follow the noise. Returns flux, error and the scale factors.
    """
    F, E = [], []
    for w, f, e in spectra:
        o = np.argsort(w)
        ok = np.isfinite(f[o]) & np.isfinite(e[o]) & (e[o] > 0)
        near = np.interp(wave, w[o], (~ok).astype(float)) > 0.01
        F.append(np.where(near, np.nan, np.interp(wave, w[o][ok], f[o][ok])))
        E.append(np.where(near, np.nan, np.interp(wave, w[o][ok], e[o][ok])))
    F, E = np.array(F), np.array(E)
    s = np.ones(len(spectra))
    if scale:
        ref = int(np.argmax(np.nanmedian(F / E, axis=1)))
        both = np.isfinite(F).all(axis=0)
        # Ratio of weighted means: unlike a regression slope it is not biased low by noise.
        w = 1.0 / np.sum(E[:, both] ** 2, axis=0)
        s = np.array([np.sum(w * F[ref, both]) / np.sum(w * f[both]) for f in F])
        s[ref] = 1.0
        F, E = F * s[:, None], E * s[:, None]
    if len(spectra) == 2:
        with np.errstate(invalid="ignore"):
            bad = np.abs(F[0] - F[1]) > reject * np.hypot(E[0], E[1])
        hi = np.where(F[0] > F[1], 0, 1)
        F[hi[bad], np.flatnonzero(bad)] = np.nan
    if len(spectra) > 2 and weights == "constant":
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # wavelengths without data
            F[F - np.nanmedian(F, axis=0) > reject * E] = np.nan
    if weights == "constant":
        W = np.where(np.isfinite(F) & np.isfinite(E), 1.0 / np.nanmedian(E, axis=1)[:, None] ** 2, 0.0)
        tot = W.sum(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (np.where(tot > 0, (W * np.nan_to_num(F)).sum(axis=0) / tot, np.nan),
                    np.where(tot > 0, np.sqrt((W ** 2 * np.nan_to_num(E) ** 2).sum(axis=0)) / tot, np.nan), s)
    W = np.where(np.isfinite(F) & np.isfinite(E), 1.0 / E ** 2, 0.0)
    tot = W.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.where(tot > 0, (W * np.nan_to_num(F)).sum(axis=0) / tot, np.nan),
                np.where(tot > 0, 1.0 / np.sqrt(tot), np.nan), s)
