"""Search for faint curved sources against the detector's column pattern (feature 003).

KOSMOS has structure along detector columns that the lamp flat does not remove. A per-column factor in
the sky model (002) removes it, together with part of any faint source. Here the pattern is instead
treated as correlated noise, measured from the frame itself:

1. sky-subtract without the per-column factor and average the rows into channels: ``N_BLOCKS`` blocks, each
   split into its brightest-sky quarter and the rest;
2. diagonalise the channel covariance, and measure the power of every eigenmode along the slit;
3. matched filter for sources on x(row) = x0 + a C(row) + b u^2 (u = -1..1 along the detector), for several
   widths and spectral slopes. C is the brightest trace of the frame;
4. mask what was found, measure the noise again and repeat, so that sources do not count as noise.

The result is meant to be complete, not pure. ``n_negative`` tells how many negative peaks of the same frame,
which cannot be sources, are at least as strong.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

N_BLOCKS = 32
AMPLITUDES = tuple(np.arange(0, 1.26, 0.25))
BENDS = (-8.0, -4.0, 0.0, 4.0)
WIDTHS = (3.0, 5.0, 8.0, 12.0)
SLOPES = (0.0, -0.85, 0.85)      # flux = 1 + slope * u
N_ITER = 3
N_FFT = 2048
EDGE = 15                        # columns ignored at each end of the slit
PEAK_SEPARATION = 12
MASK_HALFWIDTH = 20
MIN_FREE_COLUMNS = 300


@dataclass
class JointDetection:
    """One positive peak of the joint search."""
    x_mid: float                 # column at mid-frame
    z: float
    amplitude: float             # share of the reference curve; 0 = parallel to the columns
    bend: float                  # px at both ends
    fwhm: float
    track: np.ndarray            # column for every row
    n_negative: int              # negative peaks of this frame at least as strong
    flags: List[str] = field(default_factory=list)


@dataclass
class JointResult:
    detections: List[JointDetection]
    columns: np.ndarray
    z: np.ndarray                # best z per column, NaN where not searched
    z_negative: np.ndarray       # the same for negative sources (positive numbers)
    z_unmasked: np.ndarray       # best z per column including the bright objects; background not filtered
    negative_peaks: np.ndarray   # z of every negative peak above the threshold
    reference: str               # where the curve C comes from

    def z_at(self, column: float, tol: int = 5) -> float:
        """Best z within ``tol`` columns. Bright objects, which are not searched, use the unfiltered profile."""
        k = np.abs(self.columns - column) <= tol
        if not k.any():
            return float("nan")
        return float(np.nanmax(self.z[k]) if np.isfinite(self.z[k]).any() else self.z_unmasked[k].max())

    def n_negative(self, z: float) -> int:
        """Negative peaks at least as strong as ``z`` (peaks below the threshold are not counted)."""
        return int((self.negative_peaks >= z).sum())


def _channels(residual, sky, variance, mask, tracks, cols, halfwidth=MASK_HALFWIDTH):
    """Average rows into channels. Returns values, errors, mean row and object mask per channel."""
    n_rows = residual.shape[0]
    R, S, good = residual[:, cols], sky[:, cols], ~mask[:, cols]
    var_row, sky_row = np.median(variance[:, cols], axis=1), np.median(S, axis=1)
    x = np.arange(cols.start, cols.stop)[None, :]
    covered = np.zeros(R.shape, bool)
    for t in tracks:
        covered |= np.abs(x - t[:, None]) <= halfwidth
    y, e, row, bad = [], [], [], []
    for b in range(N_BLOCKS):
        r = np.arange(b * n_rows // N_BLOCKS, (b + 1) * n_rows // N_BLOCKS)
        bright = sky_row[r] > np.percentile(sky_row[r], 75)
        for q in (r[~bright], r[bright]):
            if q.size == 0:
                continue
            d, w = R[q], good[q] / var_row[q][:, None]
            med = np.median(d, axis=0)
            scatter = 1.4826 * np.median(np.abs(d - med), axis=0) + 1e-9
            w = w * (np.abs(d - med) < 5 * scatter)
            total = np.maximum(w.sum(axis=0), 1e-12)
            y.append((w * d).sum(axis=0) / total)
            e.append(np.median(1 / np.sqrt(total)))
            row.append(np.average(q, weights=1 / var_row[q]))
            bad.append(covered[q].mean(axis=0) > 0.02)
    return np.array(y), np.array(e), np.array(row), np.array(bad)


def _highpass(y, bad, window=201, smooth=20):
    """Remove structure along the slit much wider than a source; masked columns become zero."""
    x, out = np.arange(y.shape[1]), np.empty_like(y)
    for j in range(len(y)):
        ok = ~bad[j]
        v = np.interp(x, x[ok], y[j][ok])
        v -= gaussian_filter1d(median_filter(v, window, mode="nearest"), smooth)
        out[j] = np.where(bad[j], 0, v)
    return out


def _trimmed(z, bad, edge=EDGE):
    out = np.where(bad, 0, z)
    out[:, :edge] = out[:, -edge:] = 0
    return out


def _noise(z, bad, edge=EDGE):
    """Eigenmodes of the channel covariance and their power spectra along the slit."""
    free = ~bad.any(axis=0)
    free[:edge] = free[-edge:] = False
    A = z[:, free]
    limit = 4 * 1.4826 * np.median(np.abs(A - np.median(A, axis=1)[:, None]), axis=1)[:, None]
    A = np.clip(A, -limit, limit)
    _, modes = np.linalg.eigh(A @ A.T / A.shape[1])
    m = modes.T @ np.clip(_trimmed(z, bad, edge), -limit, limit)
    power = gaussian_filter1d(np.abs(np.fft.rfft(m, N_FFT, axis=1)) ** 2 / free.sum(), 25, axis=1, mode="nearest")
    return modes, np.maximum(power, 0.15 * np.median(power, axis=1)[:, None])


def _match(z, modes, power, curve, u, scale, widths=WIDTHS, bends=BENDS):
    """Matched-filter z for (amplitude, bend, slope, width, column)."""
    k = np.fft.rfftfreq(N_FFT) * 2 * np.pi
    F = np.fft.rfft(modes.T @ z, N_FFT, axis=1) / power
    out = np.empty((len(AMPLITUDES), len(bends), len(SLOPES), len(widths), z.shape[1]))
    for i, a in enumerate(AMPLITUDES):
        for j, b in enumerate(bends):
            phase = np.exp(-1j * k[None] * (a * curve + b * u ** 2)[:, None])
            for s, slope in enumerate(SLOPES):
                T = modes.T @ (phase * ((1 + slope * u) * scale)[:, None])
                cross, norm = (T.conj() * F).sum(axis=0), (np.abs(T) ** 2 / power).sum(axis=0)
                for w, fwhm in enumerate(widths):
                    g = np.exp(-0.5 * (k * fwhm / 2.3548) ** 2)
                    h = norm * g ** 2
                    out[i, j, s, w] = (np.fft.irfft(cross * g, N_FFT)[:z.shape[1]]
                                       / np.sqrt((2 * h.sum() - h[0] - h[-1]) / N_FFT))
    return out


def _peaks(profile, threshold, separation=PEAK_SEPARATION, n_max=40):
    p, out = np.where(np.isfinite(profile), profile, -np.inf), []
    while len(out) < n_max:
        j = int(np.argmax(p))
        if p[j] <= threshold:
            break
        out.append(j)
        p[max(0, j - separation):j + separation + 1] = -np.inf
    return out


def joint_search(residual: np.ndarray, sky: np.ndarray, variance: np.ndarray, mask: np.ndarray, geometry, *,
                 bright_tracks: Sequence[np.ndarray] = (), reference: Optional[np.ndarray] = None,
                 snr_thresh: float = 5.0, default_drift: float = 17.0) -> JointResult:
    """Search one sky-subtracted frame.

    Parameters
    ----------
    residual, sky, variance : ndarray (rows, cols)
        Frame minus a sky model WITHOUT the per-column factor, that sky model, and the variance.
    mask : ndarray of bool
        True = bad pixel.
    bright_tracks : sequence of ndarray
        Column at every row of bright objects. Their surroundings are not searched.
    reference : ndarray, optional
        Column at every row of the trace that gives the curve C; default a straight drift of ``default_drift`` px.
    """
    n_rows = residual.shape[0]
    cols = slice(geometry.col_min, geometry.col_max + 1)
    n_cols = cols.stop - cols.start
    if n_cols > N_FFT - 100:
        raise ValueError(f"Slit of {n_cols} columns is too long for the joint search")
    u_row = 2 * np.arange(n_rows) / (n_rows - 1) - 1
    widths, bends, edge, separation = (geometry.px(v) for v in (WIDTHS, BENDS, EDGE, PEAK_SEPARATION))
    min_free = geometry.px(MIN_FREE_COLUMNS)
    curve = 0.5 * geometry.px(default_drift) * u_row if reference is None else reference - reference[n_rows // 2]
    y, e, row, bad = _channels(residual, sky, variance, mask, bright_tracks, cols, geometry.px(MASK_HALFWIDTH))
    if (~bad.any(axis=0)).sum() < min_free:
        raise ValueError("Too few free columns to measure the column pattern")
    z = _highpass(y, bad, geometry.odd_px(201), geometry.px(20)) / e[:, None]
    at = np.rint(row).astype(int)
    c, u, scale = curve[at], u_row[at], np.median(e) / e
    searched = bad.mean(axis=0) <= 0.3
    searched[:edge] = searched[-edge:] = False
    x = np.arange(n_cols)

    noise_mask = bad.copy()
    for _ in range(N_ITER):
        modes, power = _noise(z, noise_mask, edge)
        grid = _match(_trimmed(z, bad, edge), modes, power, c, u, scale, widths, bends)
        flat = grid.reshape(-1, n_cols)
        best = np.where(searched, flat.max(axis=0), np.nan)
        found = bad.copy()
        for j in _peaks(best, snr_thresh - 0.5, separation):
            ia, ib, _, iw = np.unravel_index(flat[:, j].argmax(), grid.shape[:4])
            found |= np.abs(x - j - (AMPLITUDES[ia] * c + bends[ib] * u ** 2)[:, None]) <= max(geometry.px(5), widths[iw])
        if (found == noise_mask).all() or (~found.any(axis=0)).sum() < min_free:
            break
        noise_mask = found

    negative = np.where(searched, (-flat).max(axis=0), np.nan)
    neg = [(j, negative[j]) for j in _peaks(negative, snr_thresh, separation)]
    whole = y - np.median(y[:, ~bad.any(axis=0)], axis=1)[:, None]
    unmasked = _match(_trimmed(whole / e[:, None], np.zeros_like(bad), edge), modes, power, c, u, scale, widths, bends)

    detections = []
    for j in _peaks(best, snr_thresh, separation):
        ia, ib, _, iw = np.unravel_index(flat[:, j].argmax(), grid.shape[:4])
        a, b = float(AMPLITUDES[ia]), bends[ib]
        flags = []
        if any(abs(j - i) <= separation + geometry.px(2) and v > 0.5 * best[j] for i, v in neg):
            flags.append("beside_negative")
        if a <= 0.25 and b == 0:
            flags.append("nearly_straight")
        if not searched[max(0, j - geometry.px(30)):j + geometry.px(30) + 1].all():
            flags.append("near_bright_or_edge")
        detections.append(JointDetection(
            x_mid=float(cols.start + j), z=float(best[j]), amplitude=a, bend=b, fwhm=widths[iw],
            track=cols.start + j + a * curve + b * u_row ** 2, n_negative=sum(v >= best[j] for _, v in neg), flags=flags))
    return JointResult(detections, cols.start + x, best, negative, unmasked.reshape(-1, n_cols).max(axis=0),
                       np.array([v for _, v in neg]), "straight drift" if reference is None else "brightest trace")
