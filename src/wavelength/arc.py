"""
Wavelength solution along a trace, from Ne, Ar and Kr arcs.

KOSMOS arc lines curve by 10-18 rows across the slit, so the arc is extracted
along the same path as the source and each trace gets its own solution.

Since 005 also one frame per lamp, the blue grism, the centre slit and 2x2 binning.

1. extract the arc along the trace;
2. align it to the pyKOSMOS template (sum of the lamps) by cross-correlation;
3. match line centres to laboratory air wavelengths (isolated lines only);
4. fit a Chebyshev polynomial with outlier rejection;
5. correct to the science frame with its own night-sky lines.

Step 5 is a quadratic in row, not a constant shift: on 2025-02-01 the sky lines
differ from the arc scale by -2.5 to +1.2 A, smoothly with wavelength, while the
three arcs agree to <0.5 A. The lamps presumably fill the pupil differently from
the sky. Leave-one-out error of the sky lines: 1.3 A (constant), 0.17 A (quadratic).
"""

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple, Union

import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.signal import find_peaks

from ..conventions import binned
from ..models import WavelengthSolution
from .match import load_arc_template

# Strong Ne I, Ar I, Kr I lines, laboratory air wavelengths (NIST ASD), Angstrom.
LAMP_LINES = {
    "Ne": [5330.778, 5341.094, 5400.562, 5764.419, 5820.156, 5852.488, 5881.895, 5944.834, 5975.534,
           6029.997, 6074.338, 6096.163, 6143.063, 6163.594, 6217.281, 6266.495, 6304.789, 6334.428,
           6382.991, 6402.246, 6506.528, 6532.882, 6598.953, 6678.276, 6717.043, 6929.467, 7024.050,
           7032.413, 7173.938, 7245.167, 7438.898, 7488.871, 7535.774, 7544.044, 8300.326, 8377.608,
           8418.427, 8495.360, 8591.259, 8634.647, 8654.383, 8780.621, 8783.753, 8853.867, 8919.501],
    "Ar": [6965.431, 7067.218, 7147.042, 7272.936, 7383.980, 7503.869, 7514.652, 7635.106, 7723.761,
           7724.207, 7891.075, 7948.176, 8006.157, 8014.786, 8103.693, 8115.311, 8264.522, 8408.210,
           8424.648, 8521.442, 8667.944],
    "Kr": [5562.225, 5570.289, 5870.916, 7587.414, 7601.546, 7685.246, 7694.540, 7854.823, 7913.424,
           8059.505, 8104.366, 8112.901, 8190.057, 8263.243, 8281.050, 8298.110, 8508.874, 8776.750,
           8928.693],
}

# Lines used only for the blue grism and the centre slit (005). Red low frames keep the list they were tested with. Same source.
MORE_LINES = {
    "Ne": [5037.751, 5080.383, 5116.503, 5144.938, 9148.67, 9201.76, 9300.85, 9326.51, 9425.38],
    "Ar": [4158.590, 4181.884, 4200.674, 4259.362, 4300.101, 4333.561, 4345.168, 4510.733, 4522.323, 4596.097, 4628.441,
           4702.316, 5162.285, 5187.746, 5495.874, 5558.702, 5572.541, 5606.733, 5650.704, 6416.307, 6677.282, 6752.834,
           6871.289, 9122.967, 9224.499, 9354.220],
    "Kr": [4273.969, 4282.967, 4319.579, 4362.641, 4376.121, 4399.965, 4425.190, 4453.917, 4463.689, 4502.353],
}

# Night-sky lines isolated at KOSMOS low resolution: Hg I, [O I] and OH, air, Angstrom
# (Osterbrock et al.; doublets averaged as in linelists/skylines.dat).
SKY_LINES = [4358.335, 5460.735, 5577.338, 6300.304, 6363.776, 6863.955, 6923.220, 7276.405, 7340.885, 7750.640,
             7794.112, 7821.503, 7993.332, 8344.602, 8399.170, 8430.174, 8885.850, 8919.640]


@dataclass
class LineFit:
    """Arc lines used for a solution (kept for QA plots)."""
    rows: np.ndarray
    wavelengths: np.ndarray
    residuals: np.ndarray
    used: np.ndarray


def extract_along_trace(data: np.ndarray, x_trace: np.ndarray, half_width: int = 4) -> np.ndarray:
    """Median over +-half_width columns about the trace at every row."""
    rows = np.arange(data.shape[0])[:, None]
    cols = np.rint(x_trace).astype(int)[:, None] + np.arange(-half_width, half_width + 1)[None, :]
    return np.median(data[rows, np.clip(cols, 0, data.shape[1] - 1)], axis=1)


def line_center(spec: np.ndarray, guess: float, *, half: int = 10) -> Tuple[float, float, float]:
    """Midpoint of the half-maximum crossings: (centre, width, height); NaN if undefined.

    KOSMOS wide-slit lines are flat-topped and the brightest are saturated; the
    edge midpoint is insensitive to both, unlike a centroid of the peak.
    """
    bad = (np.nan, np.nan, np.nan)
    k = int(round(guess))
    if k - half < 1 or k + half + 2 > spec.size:
        return bad
    seg = spec[k - half:k + half + 1]
    base = np.percentile(seg, 10)
    p = half - 3 + int(np.argmax(seg[half - 3:half + 4]))
    level = base + 0.5 * (seg[p] - base)
    lo, hi = p, p
    while lo > 0 and seg[lo] > level:
        lo -= 1
    while hi < seg.size - 1 and seg[hi] > level:
        hi += 1
    if seg[lo] > level or seg[hi] > level:
        return bad
    left = lo + (level - seg[lo]) / (seg[lo + 1] - seg[lo])
    right = hi - (level - seg[hi]) / (seg[hi - 1] - seg[hi])
    return k - half + 0.5 * (left + right), right - left, seg[p] - base


def _template(lamps: Sequence[str], grating: str, arm: str, bin_rows: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Combined lamp template on its own pixel grid, wavelength decreasing with row."""
    total = 0.0
    for lamp in lamps:
        wave, flux = load_arc_template(lamp, grating, arm)
        total = total + np.clip(flux - np.median(flux), 0, None) / np.max(flux)
    wave, total = wave[::-1], total[::-1]
    if grating != "2.0-low":                     # taken through a narrower slit than ours
        total = gaussian_filter1d(uniform_filter1d(total, 7), 1)
    if bin_rows > 1:
        n = wave.size // bin_rows
        wave, total = (a[:n * bin_rows].reshape(n, bin_rows).mean(axis=1) for a in (wave, total))
    return wave, total


def fit_arc(spec: Union[np.ndarray, Dict[Tuple[str, ...], np.ndarray]], *, lamps: Sequence[str] = ("Ne", "Ar", "Kr"),
            grating: str = "2.0-low", arm: str = "Red", bin_rows: int = 1, max_lag: int = 100, isolation: float = 14.0, order: int = 4,
            min_lines: int = 15, min_corr: float = 0.4, min_margin: float = 0.15, arc_frame=None) -> WavelengthSolution:
    """Fit wavelength(row) for a 1D arc spectrum. Raises ValueError if it cannot be trusted.

    ``spec`` is one spectrum showing all ``lamps``, or a dict with one spectrum per group of lamps. Peaks of a spectrum are compared
    only with lines of its own lamps. ``grating`` and ``arm`` name the template; rows of the frame hold ``bin_rows`` detector rows.
    """
    specs = spec if isinstance(spec, dict) else {tuple(lamps): spec}
    lamps = [k for group in specs for k in group]
    n = next(iter(specs.values())).size
    wave0, tmpl = _template(lamps, grating, arm, bin_rows)
    if wave0.size != n:
        raise ValueError(f"Arc has {n} rows, template has {wave0.size}")
    window, max_lag = 151 if bin_rows == 1 else binned(151, bin_rows) | 1, binned(max_lag, bin_rows)
    lit = [np.clip(a - median_filter(a, window), 0, None) for a in specs.values()]
    s = np.sqrt(lit[0] if len(lit) == 1 else sum(a / max(a.max(), 1e-9) for a in lit))
    t = np.sqrt(tmpl)
    lags = np.arange(-max_lag, max_lag + 1)
    core = slice(max_lag, n - max_lag)
    corr = np.array([np.corrcoef(s[core], np.roll(t, k)[core])[0, 1] for k in lags])
    best = int(np.argmax(corr))
    runner_up = float(corr[np.abs(lags - lags[best]) > binned(15, bin_rows)].max())
    if corr[best] < min_corr or corr[best] - runner_up < min_margin:
        raise ValueError(f"Arc does not match the {'+'.join(lamps)} template (correlation {corr[best]:.2f}, next best {runner_up:.2f})")
    rows = np.arange(n, dtype=float)
    approx = np.interp(rows - lags[best], rows, wave0)

    frames = []                                  # (spectrum, isolated lines of its lamps, peaks)
    for group, a in specs.items():
        catalog = np.sort(np.concatenate([LAMP_LINES[k] + ([] if grating == "2.0-low" else MORE_LINES[k]) for k in group]))
        gaps = np.diff(np.concatenate([[-np.inf], catalog, [np.inf]]))
        noise = 1.4826 * np.median(np.abs(np.diff(a))) / np.sqrt(2)
        peaks, _ = find_peaks(a, prominence=max(10 * noise, 1e-9), distance=max(4 // bin_rows, 2))
        frames.append((a, catalog[(gaps[:-1] > isolation) & (gaps[1:] > isolation)], peaks))
    half, width_tol = 10 if bin_rows == 1 else 7, 2.0 / bin_rows

    model, u = approx, 2.0 * rows / (n - 1) - 1.0
    coeffs = None
    for tol in (6.0, 3.0, 1.5):
        found = []
        for a, peaks, lam in ((a, peaks, lam) for a, isolated, peaks in frames for lam in isolated):
            if not model.min() + 12 < lam < model.max() - 12 or peaks.size == 0:
                continue
            row = np.interp(-lam, -model, rows)
            near = peaks[np.abs(peaks - row) <= (tol + 4) / bin_rows]
            if near.size == 0:
                continue
            centre, width, _ = line_center(a, near[np.argmax(a[near])], half=half)
            if np.isfinite(centre) and abs(np.interp(centre, rows, model) - lam) < tol:
                found.append((centre, lam, width))
        if len(found) < min_lines:
            raise ValueError(f"Only {len(found)} arc lines matched (need {min_lines})")
        y, lam, width = np.array(found).T
        used = np.abs(width - np.median(width)) < width_tol          # blends are too wide
        yu = 2.0 * y / (n - 1) - 1.0
        for _ in range(10):
            coeffs = C.chebfit(yu[used], lam[used], order)
            res = lam - C.chebval(yu, coeffs)
            sig = max(1.4826 * np.median(np.abs(res[used])), 0.03)
            new = (np.abs(res) < 3.5 * sig) & (np.abs(width - np.median(width)) < width_tol)
            if np.array_equal(new, used):
                break
            used = new
        model = C.chebval(u, coeffs)
    if used.sum() < min_lines:
        raise ValueError(f"Only {used.sum()} arc lines survive rejection (need {min_lines})")
    if not np.all(np.diff(model) < 0):
        raise ValueError("Wavelength solution is not monotonically decreasing with row")

    sol = WavelengthSolution(coefficients=coeffs, order=order, arc_frame=arc_frame,
                             n_lines_identified=int(used.sum()),
                             rms_residual=float(np.sqrt(np.mean(res[used] ** 2))),
                             wavelength_range=(float(model.min()), float(model.max())),
                             poly_type="chebyshev", pixel_range=(0.0, float(n - 1)),
                             calibration_method="template_xcorr+line_fit",
                             template_used="+".join(f"{k}{arm}{grating}" for k in lamps))
    sol.bin_rows, sol.template_next = bin_rows, runner_up
    sol.line_fit = LineFit(y, lam, res, used)
    sol.identified_lines = {"pixel": y[used], "wavelength": lam[used]}
    sol.template_lag, sol.template_corr = int(lags[best]), float(corr[best])
    sol.calibrated_range = (float(lam[used].min()), float(lam[used].max()))
    return sol


def sky_line_offsets(sky_spec: np.ndarray, solution: WavelengthSolution, lines: Sequence[float] = SKY_LINES,
                     max_offset: float = 6.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, wavelengths and (true - measured) offsets of the detected night-sky lines."""
    rows = np.arange(sky_spec.size, dtype=float)
    wave = solution.wavelength(rows)
    noise = 1.4826 * np.median(np.abs(np.diff(sky_spec))) / np.sqrt(2)
    found = []
    for lam in lines:
        if not wave.min() + 15 < lam < wave.max() - 15:
            continue
        centre, _, height = line_center(sky_spec, np.interp(-lam, -wave, rows),
                                        half=10 if getattr(solution, "bin_rows", 1) == 1 else 7)
        if np.isfinite(centre) and height > 5 * noise:
            d = lam - float(np.interp(centre, rows, wave))
            if abs(d) < max_offset:
                found.append((centre, lam, d))
    y, lam, d = np.array(found).reshape(-1, 3).T
    return y, lam, d


def correct_to_sky(sky_spec: np.ndarray, solution: WavelengthSolution, order: int = 2) -> None:
    """Add a smooth sky-line correction to a Chebyshev solution, in place.

    Uses a polynomial of ``order`` with outlier rejection if at least 8 lines span
    more than 1500 A, a constant for 1-7 lines, and nothing without lines.
    Sets ``sky_lines`` (wavelengths, residuals), ``sky_rms``, ``sky_order`` and
    narrows ``calibrated_range`` to where both arc and sky lines constrain it.
    """
    y, lam, d = sky_line_offsets(sky_spec, solution)
    solution.sky_rms, solution.sky_order = float("nan"), -1
    solution.sky_lines = (lam, d)
    if y.size == 0:
        return
    n = sky_spec.size
    k = order if y.size >= 8 and np.ptp(lam) > 1500 else 0
    u, used = 2.0 * y / (n - 1) - 1.0, np.ones(y.size, bool)
    for _ in range(5):
        c = C.chebfit(u[used], d[used], k) if k else np.array([np.median(d[used])])
        res = d - C.chebval(u, c)
        new = np.abs(res) < 3.5 * max(1.4826 * np.median(np.abs(res[used])), 0.1)
        if new.sum() < k + 4 or np.array_equal(new, used):
            break
        used = new
    coeffs = np.array(solution.coefficients, dtype=float)
    coeffs[:c.size] += c
    solution.coefficients = coeffs
    solution.wavelength_range = (0.0, np.inf)              # the class clips to this range
    ends = solution.wavelength(np.array([0.0, n - 1.0]))
    solution.wavelength_range = (float(ends.min()), float(ends.max()))
    solution.sky_lines, solution.sky_order = (lam[used], res[used]), k
    solution.sky_rms = float(np.sqrt(np.mean(res[used] ** 2)))
    if k:
        lo, hi = solution.calibrated_range
        solution.calibrated_range = (max(lo, lam[used].min()), min(hi, lam[used].max()))
