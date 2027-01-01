"""Colours from spectra without flux calibration (008 US3).

The counts are summed through the filter curves of the Dark Energy Camera. One constant per set-up and colour, measured on objects of
known colour, stands for the response of the instrument; its scatter is part of the error.
"""

from typing import Dict, Tuple

import numpy as np

# Throughput in percent of the maximum, 50 A steps from the first wavelength. DECam with atmosphere at airmass 1.3
# (W. Wester and T. Li, as distributed with desihub/speclite, "decam2014").
CURVES = dict(
    g=(3950, "8 36 42 45 49 52 56 60 63 67 69 72 74 76 79 80 82 84 86 87 88 90 92 93 94 96 98 98 100 100 89 16"),
    r=(5500, "1 1 4 24 74 81 83 85 84 85 87 88 89 90 91 91 91 93 95 95 95 97 98 98 99 100 100 98 93 98 99 99 92 58 12 1"),
    i=(6950, "1 7 28 65 87 89 91 93 95 97 98 99 99 66 72 97 99 100 100 98 96 96 98 97 94 94 93 96 98 98 100 90 64 12 1"),
    z=(8250, "1 1 2 3 16 61 94 96 98 99 99 100 100 100 96 91 95 91 91 95 93 80 62 71 64 68 71 73 75 79 77 75 73 69 58 26 4 1"))
# (image colour - raw colour of the spectrum, scatter): 008 report
CONSTANTS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "red 2.0-low": {"r-i": (0.0, 0.1), "r-z": (0.3, 0.15)},
    "red 2.10-ctr": {"r-z": (0.06, 0.08)},
    "blue 2.05-high": {"g-r": (-0.17, 0.06)}}
FAINT, FAINT_FACTOR = 5.0, 3.0      # median S/N per pixel below which the scatter of the constants is this much larger (same report)
SKY_LEVEL = 5.0          # e- per row: uncertainty of the level of faint continua (006 report, section 2)


def curve(band: str, wavelength) -> np.ndarray:
    start, values = CURVES[band]
    values = np.array(values.split(), float) / 100
    return np.interp(wavelength, start + 50.0 * np.arange(values.size), values, left=0, right=0)


def coverage(band: str, lo: float, hi: float) -> float:
    """Share of the filter between two wavelengths."""
    grid = np.arange(3000.0, 11000.0, 10.0)
    c = curve(band, grid)
    return float(c[(grid >= lo) & (grid <= hi)].sum() / c.sum())


def raw_magnitude(table, band: str, least: float = 0.35) -> Tuple[float, float]:
    """(magnitude, error) of the counts in a band, without zero point; NaN if the spectrum covers less than ``least`` of it."""
    w, f, e = (np.ma.filled(np.ma.asarray(table[k], float), np.nan) for k in ("wavelength", "flux", "error"))
    if coverage(band, np.nanmin(w), np.nanmax(w)) < least:
        return np.nan, np.nan
    c = curve(band, w)
    use = np.isfinite(f) & np.isfinite(e) & (e > 0) & (c > 0) & np.asarray(table["good"], bool)
    light, norm = (f * c)[use].sum(), (c / w)[use].sum()          # photons counted; flat f_nu gives counts proportional to 1/wavelength
    if not use.any() or light <= 0:
        return np.nan, np.nan
    level = SKY_LEVEL * c[use].sum()
    return float(-2.5 * np.log10(light / norm)), float(1.0857 * np.hypot(np.sqrt((e * c)[use] @ (e * c)[use]), level) / light)


def synthetic_colors(table, setup: str, largest_error: float = 0.5) -> Dict[str, Tuple[float, float]]:
    """``{"r-z": (colour, error)}`` for every colour that this set-up covers and this spectrum is bright enough for."""
    out, factor = {}, FAINT_FACTOR if table.meta.get("MEDSNR", np.inf) < FAINT else 1.0
    for name, (constant, scatter) in CONSTANTS.get(" ".join(str(setup).split()[:2]), {}).items():
        (a, ea), (b, eb) = (raw_magnitude(table, band) for band in name.split("-"))
        error = float(np.sqrt(ea ** 2 + eb ** 2 + (factor * scatter) ** 2))
        if np.isfinite(a - b) and error <= largest_error:
            out[name] = (a - b + constant, error)
    return out
