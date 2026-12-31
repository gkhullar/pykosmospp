"""
Detector-level calibration of KOSMOS frames: raw ADU -> flat-fielded electrons.

Order matters. The frames carry an additive pedestal (dark current + scattered
light, ~100-150 ADU in 1800 s) that is visible outside the slit and is NOT
modulated by the flat. It must be removed before dividing by the flat,
otherwise flat-fielding adds column structure instead of removing it:

    raw - master bias - overscan drift - off-slit pedestal -> / flat -> x gain
"""

from dataclasses import dataclass
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from ..conventions import SlitGeometry


def _section_columns(section: str) -> slice:
    """Column slice of an IRAF-style section '[x1:x2,y1:y2]' (1-based, inclusive)."""
    x1, x2 = map(int, re.match(r"\[(\d+):(\d+)", section.strip()).groups())
    return slice(x1 - 1, x2)


def amplifier_sections(header) -> List[Tuple[slice, slice]]:
    """(data columns, overscan columns) per amplifier from DSEC1n/BSEC1n; [] if absent."""
    return [(_section_columns(header[f"DSEC1{n}"]), _section_columns(header[f"BSEC1{n}"]))
            for n in (1, 2) if f"DSEC1{n}" in header and f"BSEC1{n}" in header]


def combine_bias(frames: Sequence[np.ndarray], headers: Sequence, *, max_light: float = 6.0,
                 clip: float = 4.0) -> Tuple[np.ndarray, np.ndarray]:
    """Master bias from all bias frames of a night. Returns (master, used).

    The level drifts by tens of ADU during a night, so each frame is brought to a common level with its own overscan first.
    Frames whose pixels lie more than ``max_light`` ADU above the overscan, compared with the darkest quarter of the frames,
    contain lamp light and are left out. The rest are averaged, without values beyond ``clip`` sigma of the median.
    """
    stack = np.array([np.asarray(f, dtype=np.float32) for f in frames])
    amps = [amplifier_sections(h) if h is not None else [] for h in headers]
    used = np.ones(len(stack), bool)
    if all(amps):
        level = np.array([[np.median(f[:, over][:, 3:-2]) for _, over in a] for f, a in zip(stack, amps)])
        light = np.array([[np.median(f[:, data]) for data, _ in a] for f, a in zip(stack, amps)]) - level
        used = np.all(light - np.percentile(light, 25, axis=0) <= max_light, axis=1)
        common = level[used].mean(axis=0)
        for f, a, own in zip(stack, amps, level):
            for (data, over), q, c in zip(a, own, common):
                f[:, data] += c - q
                f[:, over] += c - q
        stack = stack[used]
    middle = np.median(stack, axis=0)
    sigma = 1.4826 * np.median(np.abs(stack - middle))
    keep = np.abs(stack - middle) <= clip * max(float(sigma), 1e-6)
    n = keep.sum(axis=0)
    return np.where(n > 0, (stack * keep).sum(axis=0, dtype=float) / np.maximum(n, 1), middle), used


def subtract_bias(raw: np.ndarray, master_bias: np.ndarray, header=None) -> np.ndarray:
    """Subtract master bias and the per-amplifier overscan drift; trim the overscan."""
    d = np.asarray(raw, dtype=float) - master_bias
    amps = amplifier_sections(header) if header is not None else []
    for data_cols, over_cols in amps:
        d[:, data_cols] -= np.median(d[:, over_cols][:, 3:-2])
    return d[:, :max(a.stop for a, _ in amps)] if amps else d


def dark_noise(data: np.ndarray, geometry: SlitGeometry, *, gain: float, readnoise: float, gap: int = 75,
               edge: int = 50) -> Tuple[float, float, float]:
    """(level in ADU, measured noise, expected noise in e-) outside the slit of a bias-subtracted frame.

    A warm detector has a strong dark signal whose fixed pattern is far above its photon noise.
    """
    gap, edge = geometry.px(gap), geometry.px(edge)
    sides = [data[:, a:b] for a, b in ((edge, geometry.col_min - gap), (geometry.col_max + gap, data.shape[1] - edge)) if b - a >= 50]
    if not sides:
        return 0.0, readnoise, readnoise
    level = float(np.mean([np.median(s) for s in sides]))
    steps = np.concatenate([np.diff(s[::2], axis=1).ravel() for s in sides])
    measured = 1.4826 * float(np.median(np.abs(steps - np.median(steps)))) / np.sqrt(2) * gain
    return level, measured, float(np.sqrt(max(level, 0.0) * gain + readnoise ** 2))


def offslit_pedestal(data: np.ndarray, geometry: SlitGeometry, *, gap: int = 75,
                     edge: int = 50, smooth_rows: int = 101) -> np.ndarray:
    """Additive pedestal: per-row off-slit level, linear between the two sides of the slit.

    Returns zeros if there are fewer than 50 usable columns on either side.
    """
    n_rows, n_cols = data.shape
    gap, edge, smooth_rows = geometry.px(gap), geometry.px(edge), geometry.odd_rows(smooth_rows)
    left, right = (edge, geometry.col_min - gap), (geometry.col_max + gap, n_cols - edge)
    if left[1] - left[0] < 50 or right[1] - right[0] < 50:
        return np.zeros_like(data)
    lv, rv = (median_filter(np.median(data[:, a:b], axis=1), smooth_rows, mode="nearest")
              for a, b in (left, right))
    xl, xr = 0.5 * sum(left), 0.5 * sum(right)
    return lv[:, None] + (rv - lv)[:, None] * (np.arange(n_cols) - xl) / (xr - xl)


@dataclass
class FlatResponse:
    """Small-scale relative response (pixels + slit-jaw structure).

    The lamp spectrum and the lamp's large-scale illumination of the slit are
    removed: the quartz lamp and the sky light the slit differently (up to 50%
    at the left edge on 2025-02-01), so the large-scale illumination must come
    from the sky itself (fit_global_sky does this).
    """
    response: np.ndarray
    geometry: SlitGeometry
    saturated: np.ndarray      # pixels with no pixel-level flat information
    n_combined: int


def usable_flats(flats: Sequence[np.ndarray], *, saturation: float, excess: float = 0.3) -> np.ndarray:
    """False for flats whose saturated share of the slit is more than ``excess`` above the median of the night.

    A pixel saturated in one flat is lost for the response, so a single long exposure would spoil the others.
    """
    g = SlitGeometry.from_flat(np.mean(flats, axis=0))
    share = np.array([(f[:, g.col_min:g.col_max + 1] >= saturation).mean() for f in flats])
    return share <= np.median(share) + excess


def build_flat_response(flats: Sequence[np.ndarray], *, saturation: float,
                        smooth_rows: int = 51, illum_scale: int = 101, binning: Tuple[int, int] = (1, 1)) -> FlatResponse:
    """Combine bias-subtracted flats (ADU) into a response image (1 outside the slit).

    Saturated pixels keep only the slit-jaw structure, taken from the nearest
    unsaturated rows, because they carry no pixel-to-pixel information.
    """
    geom = SlitGeometry.from_flat(np.mean(flats, axis=0), binning=binning)
    smooth_rows, illum_scale = geom.odd_rows(smooth_rows), geom.odd_px(illum_scale)
    saturated = np.any([f >= saturation for f in flats], axis=0)
    flat = np.mean([f - offslit_pedestal(f, geom) for f in flats], axis=0)
    c0, c1 = geom.col_min, geom.col_max + 1
    n = c1 - c0
    lamp = median_filter(np.median(flat[:, c0 + n // 4:c1 - n // 4], axis=1), smooth_rows, mode="nearest")
    resp = np.ones_like(flat)
    resp[:, c0:c1] = flat[:, c0:c1] / lamp[:, None]
    in_slit_sat = saturated[:, c0:c1]
    if in_slit_sat.any():
        good_rows = np.flatnonzero(in_slit_sat.mean(axis=1) < 0.001)
        if good_rows.size < 100:
            raise ValueError("Flat field is saturated over the whole spectral range")
        illum = np.median(resp[good_rows[:300], c0:c1], axis=0)
        resp[:, c0:c1] = np.where(in_slit_sat, illum[None, :], resp[:, c0:c1])
    # Remove structure along the slit broader than illum_scale columns
    smooth = median_filter(resp[:, c0:c1], (1, illum_scale), mode="nearest")
    smooth = uniform_filter1d(smooth, smooth_rows, axis=0, mode="nearest")
    resp[:, c0:c1] /= smooth
    resp = np.where((resp > 0.2) & (resp < 5.0) & np.isfinite(resp), resp, 1.0)
    return FlatResponse(resp, geom, saturated, len(flats))


@dataclass
class CalibratedFrame:
    """Flat-fielded frame in electrons, still containing sky."""
    data: np.ndarray           # e-
    variance: np.ndarray       # e-^2, from the raw counts (Poisson + read noise)
    mask: np.ndarray           # True = saturated or non-finite
    pedestal: np.ndarray       # e-, before flat-fielding
    response: np.ndarray
    readnoise: float           # e-

    def model_variance(self, sky: np.ndarray, source: Optional[np.ndarray] = None) -> np.ndarray:
        """Variance from smooth models (sky and source in flat-fielded e-).

        Unlike ``variance`` this does not correlate with each pixel's own noise,
        so inverse-variance weights are unbiased.
        """
        light = np.maximum(sky, 0.0) + (0.0 if source is None else np.maximum(source, 0.0))
        counts = light * self.response + np.maximum(self.pedestal, 0.0)
        return (counts + self.readnoise ** 2) / self.response ** 2


def calibrate_frame(raw: np.ndarray, master_bias: np.ndarray, flat: FlatResponse, header=None, *,
                    gain: float, readnoise: float, saturation: float) -> CalibratedFrame:
    """Calibrate one raw frame (ADU) to flat-fielded electrons with its variance."""
    raw = np.asarray(raw, dtype=float)
    d = subtract_bias(raw, master_bias, header)
    mask = ~np.isfinite(d) | (raw[:, :d.shape[1]] >= saturation)
    pedestal = offslit_pedestal(d, flat.geometry)
    r = flat.response
    var = (np.maximum(d, 0.0) * gain + readnoise ** 2) / r ** 2
    return CalibratedFrame((d - pedestal) * gain / r, var, mask, pedestal * gain, r, readnoise)
