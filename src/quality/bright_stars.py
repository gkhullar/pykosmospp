"""Saturated stars in the image of the field (004 US4): PSF-shaped sources with several connected saturated pixels.

Survey coadds do not keep saturated pixels at the highest value: the core is a flat patch, often elongated by bleeding and
ringed by empty pixels. That patch is the signature; no catalogue and no saturation level is needed.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy import ndimage as ndi

HIGH, LOW = 0.8, 0.3     # isophotes compared, relative to the core level
LARGE = 30               # pixels; core size from which noisy core pixels are smoothed


@dataclass
class BrightStar:
    x: float             # pixels of the common grid
    y: float
    n_flat: int          # connected pixels in the flat core
    band: str


def _isophotes(stamp: np.ndarray, large: bool, zoom: int = 4):
    """(area above HIGH, area above LOW, elongation, dx, dy) in pixels; None if the source leaves the stamp.

    ``large`` : take the core level from a 3x3 median, for a wide core with noisy pixels. It would flatten a normal star.
    """
    m, f = stamp.shape[0] // 2, zoom
    fine = ndi.zoom(stamp, zoom, order=1 if large else 3, mode="nearest", grid_mode=True)
    c = fine.shape[0] // 2
    if large:
        level = float(ndi.median_filter(stamp[m - 3:m + 4, m - 3:m + 4], 3)[2:5, 2:5].max())
    else:
        level = float(fine[c - 2 * f:c + 2 * f, c - 2 * f:c + 2 * f].max())
    masks = []
    for t in (HIGH, LOW):
        label, _ = ndi.label(ndi.binary_fill_holes(fine > t * level))
        inside = label[c - zoom:c + zoom, c - zoom:c + zoom]
        if not inside.any():
            return None
        masks.append(label == np.bincount(inside[inside > 0]).argmax())
    low = masks[1]
    if low[0].any() or low[-1].any() or low[:, 0].any() or low[:, -1].any():
        return None
    y, x = np.nonzero(low)
    ev = np.linalg.eigvalsh(np.cov(np.array([y, x])))
    return (masks[0].sum() / zoom ** 2, low.sum() / zoom ** 2, float(np.sqrt(ev[1] / max(ev[0], 1e-9))),
            (x.mean() - c + 0.5) / zoom, (y.mean() - c + 0.5) / zoom)


def _psf_radius(plane: np.ndarray, peaks: np.ndarray, r: int = 12) -> float:
    """Radius (px) at LOW of the compact, unsaturated sources."""
    radii = []
    for y, x in peaks:
        if r <= y < plane.shape[0] - r and r <= x < plane.shape[1] - r:
            iso = _isophotes(plane[y - r:y + r + 1, x - r:x + r + 1], large=False)
            if iso and iso[2] < 1.2 and iso[0] / iso[1] < 0.3:
                radii.append(np.sqrt(iso[1] / np.pi))
    return float(np.percentile(radii, 20)) if len(radii) >= 5 else np.nan


def find_bright_stars(cube: np.ndarray, bands, *, flatness: float = 0.26, min_pixels: int = 4, max_elongation: float = 8.0,
                      max_size: int = 61) -> List[BrightStar]:
    """Stars with a flat core in at least one band, largest core first.

    ``flatness`` : area above 80% of the core level over the area above 30%. It is 0.16-0.19 for a point source, less for
    a galaxy, and rises towards 1 when the core is cut off.
    """
    found: List[BrightStar] = []
    for plane, band in zip(cube, bands):
        plane = np.nan_to_num(np.asarray(plane, float))
        smooth = ndi.gaussian_filter(plane, 1.0)
        sample = plane[plane != 0][::7]
        if sample.size < 100:
            continue
        noise = 1.4826 * np.median(np.abs(sample - np.median(sample)))
        peaks = np.argwhere((smooth == ndi.maximum_filter(smooth, 9)) & (smooth > 50 * noise))
        if not len(peaks):
            continue
        peaks = peaks[np.argsort(-smooth[tuple(peaks.T)])]
        psf = _psf_radius(plane, peaks[:300])
        core = ndi.binary_fill_holes(plane > 50 * noise)
        for y, x in peaks:
            if any(s.band == band and np.hypot(s.x - x, s.y - y) < max(6.0, 2 * np.sqrt(s.n_flat / np.pi)) for s in found):
                continue
            star = None
            for large in (False, True):
                for r in (12, 24, max_size):
                    if star or not (r <= y < plane.shape[0] - r and r <= x < plane.shape[1] - r):
                        break
                    iso = _isophotes(plane[y - r:y + r + 1, x - r:x + r + 1], large)
                    if iso is None:
                        continue
                    high, low, elongation, dx, dy = iso
                    edge = np.sqrt(low / np.pi) - np.sqrt(high / np.pi)
                    sharp = not np.isfinite(psf) or edge < 0.8 * psf + 0.15 * np.sqrt(high / np.pi)    # as sharp as the PSF
                    if (high / low > flatness and high >= (LARGE if large else min_pixels) and elongation < max_elongation
                            and sharp and core[y, x]):
                        star = BrightStar(float(x + dx), float(y + dy), int(round(high)), band)
                    break
            if star:
                same = [s for s in found if np.hypot(s.x - star.x, s.y - star.y) < max(6.0, np.sqrt(s.n_flat / np.pi))]
                if not same:
                    found.append(star)
                elif star.n_flat > same[0].n_flat:
                    found[found.index(same[0])] = star
    return sorted(found, key=lambda s: -s.n_flat)
