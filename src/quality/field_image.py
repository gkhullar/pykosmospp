"""Images of the field for slit matching: a Legacy Surveys download, one FITS file, or a directory of frames (003 US3).

Every source ends as the same thing: a (band, y, x) cube with north up, east left and square pixels, centred on the
field. Images without a WCS are only rescaled. Their orientation is unknown, which does not matter for the match (all
angles and both directions are searched), but no sky coordinates can be given.
"""

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from astropy import units as u
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates

logger = logging.getLogger(__name__)

IMAGE_SOURCES = ("none", "legacy", "file", "directory")
IMAGE_SUFFIXES = (".fits", ".fit", ".fts", ".fits.gz", ".fits.fz")
PIXSCALE = 0.262             # arcsec per pixel of the cube (Legacy Surveys native)
SIZE = 1500                  # pixels, 6.5 arcmin; longer than the KOSMOS slit
LEGACY_SOFTENING = 0.02      # nanomaggies per pixel
MATCH_BANDS = "rigzVRIBu"    # first one present is used for the match
GAP_LAYER, GAP_SHARE = "ls-dr9", 0.01          # DR10 lacks strips of single bands that DR9 has (008)
FILTER_KEYS = ("BAND", "FILTER", "FILTNAM", "FILTER1", "FILTER2")
ZEROPOINT_KEYS = ("MAGZERO", "MAGZP", "PHOTZP", "ZPT")


@dataclass
class FieldImage:
    """Sky image on the common grid."""
    cube: np.ndarray             # (band, y, x), sky-subtracted
    bands: List[str]
    ra0: float                   # degrees, NaN without WCS
    dec0: float
    softening: float             # arcsinh stretch of the light along the slit, per pixel
    zeropoints: List[float]      # AB magnitude of one unit per band; NaN = unknown
    source: str
    pixscale: float = PIXSCALE

    @property
    def has_sky(self) -> bool:
        return bool(np.isfinite(self.ra0))

    @property
    def match_plane(self) -> np.ndarray:
        k = next((self.bands.index(b) for b in MATCH_BANDS if b in self.bands), 0)
        return self.cube[k]


def _band_name(header) -> str:
    """Filter name without survey words: 'SDSS r' -> 'r', 'g.0001' -> 'g'."""
    for key in FILTER_KEYS:
        words = [w for w in str(header.get(key, "")).replace("_", " ").replace("-", " ").replace("'", " ").replace(".", " ").split()
                 if w.lower() not in ("sdss", "filter", "open", "clear", "none", "empty", "decam", "ps1")]
        if words:
            return words[0][:8]
    return "white"


def _zeropoint(header) -> float:
    for key in ZEROPOINT_KEYS:
        if isinstance(header.get(key), (int, float)):
            return float(header[key])
    return np.nan


def _read_planes(path: Path) -> List[Tuple[np.ndarray, fits.Header, str]]:
    """(image, header, band) of the first image in the file; a cube gives one entry per plane."""
    with fits.open(path) as hdus:
        hdu = next((h for h in hdus if getattr(h, "is_image", False) and h.data is not None and h.data.ndim in (2, 3)), None)
        if hdu is None:
            raise ValueError(f"{path.name} contains no image")
        data, header = np.asarray(hdu.data, dtype=float), hdu.header.copy()
    if data.ndim == 2:
        return [(data, header, _band_name(header))]
    bands = str(header.get("BANDS", "")).strip()
    names = list(bands) if len(bands) == len(data) else [f"plane{i}" for i in range(len(data))]
    return [(d, header, b) for d, b in zip(data, names)]


def _background(image) -> Tuple[float, float]:
    """Median and robust scatter."""
    v = image[np.isfinite(image)]
    if v.size == 0:
        raise ValueError("The image has no finite pixels")
    v = v[:: max(1, v.size // 200000)]
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med)))


def _regrid(image, wcs, ra, dec, size, native):
    """(plane, coverage) on the common grid; counts per unit area are kept."""
    j, i = np.indices((size, size), dtype=float)
    if wcs is not None:
        grid = WCS(naxis=2)
        grid.wcs.ctype, grid.wcs.crval = ["RA---TAN", "DEC--TAN"], [ra, dec]
        grid.wcs.crpix, grid.wcs.cdelt = [(size + 1) / 2] * 2, [-PIXSCALE / 3600, PIXSCALE / 3600]
        x, y = wcs.all_world2pix(*grid.all_pix2world(i, j, 0), 0, quiet=True)
        scale = float(np.sqrt(np.abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600)
    else:
        scale = float(native)
        x = (i - (size - 1) / 2) * PIXSCALE / scale + (image.shape[1] - 1) / 2
        y = (j - (size - 1) / 2) * PIXSCALE / scale + (image.shape[0] - 1) / 2
    step = PIXSCALE / scale
    data = np.where(np.isfinite(image), image - _background(image)[0], 0.0)
    if step > 1.5:                                   # avoid undersampling fine input pixels
        data = gaussian_filter(data, 0.42 * step)
    inside = (x > -0.5) & (y > -0.5) & (x < image.shape[1] - 0.5) & (y < image.shape[0] - 0.5)
    return map_coordinates(data, [y, x], order=1, cval=0.0) * step ** 2, inside


def load_images(paths, *, ra: Optional[float] = None, dec: Optional[float] = None, pixscale: Optional[float] = None,
                zeropoint: Optional[float] = None, size: int = SIZE, source: str = "file") -> FieldImage:
    """Put one or more FITS images on the common grid. Images in the same band are averaged where they overlap.

    ``ra``, ``dec`` : field centre in degrees; default the centre of the first image.
    ``pixscale`` : arcsec per pixel, used only for an image without WCS.
    """
    planes: Dict[str, list] = {}
    kinds = set()
    for path in map(Path, paths):
        try:
            entries = _read_planes(path)
        except (OSError, ValueError) as exc:
            logger.warning(f"Image ignored: {exc}")
            continue
        for image, header, band in entries:
            full = WCS(header)
            wcs = full.celestial if full.has_celestial else None
            if wcs is None and pixscale is None:
                logger.warning(f"Image ignored: {path.name} has no WCS; set identify.image_pixscale to use it anyway")
                continue
            if wcs is not None and (ra is None or dec is None):
                centre = wcs.pixel_to_world((image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2).icrs
                ra, dec = float(centre.ra.deg), float(centre.dec.deg)
            try:
                plane, inside = _regrid(image, wcs, ra, dec, size, pixscale)
            except ValueError as exc:
                logger.warning(f"Image ignored: {path.name}: {exc}")
                continue
            c = slice(size // 2 - 40, size // 2 + 40)
            if inside[c, c].mean() < 0.5:
                logger.warning(f"Image ignored: {path.name} does not cover the field centre")
                continue
            kinds.add(wcs is not None)
            planes.setdefault(band, []).append((plane, inside, _zeropoint(header) if zeropoint is None else zeropoint))
    if not planes:
        raise ValueError("No usable image of the field")
    if len(kinds) > 1:
        raise ValueError("Some images have a WCS and some do not; use only one kind")
    if kinds == {False}:
        if any(len(items) > 1 for items in planes.values()):
            raise ValueError("Several images without WCS cannot be aligned; give one file")
        logger.warning("The image has no WCS: the slit is matched, but sky positions are unknown")
        ra = dec = np.nan
    bands, cube, zeropoints = [], [], []
    for band, items in planes.items():
        weight = np.sum([m for _, m, _ in items], axis=0)
        cube.append(np.sum([p * m for p, m, _ in items], axis=0) / np.maximum(weight, 1))
        bands.append(band)
        values = [z for _, _, z in items]
        same = np.all(np.isfinite(values)) and np.ptp(values) < 0.01      # averaging needs one common unit
        zeropoints.append(float(values[0]) if same else np.nan)
    out = FieldImage(np.array(cube), bands, float(ra), float(dec), 1.0, zeropoints, source)
    lit = out.match_plane[out.match_plane != 0]
    return replace(out, softening=max(3 * _background(lit)[1], 1e-12) if lit.size else 1.0)


def load_legacy(path, ra: float, dec: float, bands: str = "griz") -> FieldImage:
    """Cube written by ``fetch_legacy_cutout`` (nanomaggies, already on the common grid)."""
    with fits.open(path) as hdus:
        cube, listed = np.nan_to_num(hdus[0].data.astype(float)), str(hdus[0].header.get("BANDS", "")).strip()
    if listed:                                   # the northern surveys have no i band, whatever was asked for
        bands = listed
    if len(bands) != len(cube):
        raise ValueError(f"The survey image has {len(cube)} planes, but bands '{bands}'")
    return FieldImage(cube, list(bands), float(ra), float(dec), LEGACY_SOFTENING, [22.5] * len(bands), "Legacy Surveys")


def fill_gaps(image: FieldImage, other: FieldImage) -> FieldImage:
    """Bands with a gap (pixels exactly zero) taken whole from another image on the same grid.

    The whole band, because the resampled survey image is also wrong for about 12 pixels beside a gap.
    Pixels that the other image lacks keep their own value.
    """
    cube = image.cube.copy()
    for k, band in enumerate(image.bands):
        if band in other.bands and np.mean(cube[k] == 0) > GAP_SHARE:
            new = other.cube[other.bands.index(band)]
            cube[k] = np.where(new == 0, cube[k], new)
    return replace(image, cube=cube)


def _degrees(value, unit) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value) if isinstance(value, (int, float)) else float(Angle(str(value), unit=unit).deg)


def field_centre(settings: dict, header) -> Tuple[Optional[float], Optional[float]]:
    """(RA, Dec) in degrees from the settings, else from FIELDRA/FIELDDEC of a reduced frame."""
    ra, dec = settings.get("ra"), settings.get("dec")
    if ra is not None and dec is not None:
        return float(ra), float(dec)
    try:
        return _degrees(header.get("FIELDRA"), u.hourangle), _degrees(header.get("FIELDDEC"), u.deg)
    except ValueError:
        return None, None


def load_field_image(settings: dict, header, cache_dir) -> Optional[FieldImage]:
    """Image chosen by the ``identify`` settings; None if the source is ``none``.

    Only ``legacy`` uses the network, and only the field position is sent.
    """
    source = str(settings.get("image_source") or "none").lower()
    if source not in IMAGE_SOURCES:
        raise ValueError(f"identify.image_source is '{source}'; use one of {', '.join(IMAGE_SOURCES)}")
    if source == "none":
        return None
    ra, dec = field_centre(settings, header)
    if source == "legacy":
        if ra is None or dec is None:
            raise ValueError("The field position is unknown; set identify.ra and identify.dec")
        from .slit_identify import fetch_legacy_cutout
        layer = settings.get("layer") or "ls-dr10"
        image = load_legacy(fetch_legacy_cutout(ra, dec, cache_dir, layer=layer), ra, dec)
        if layer != GAP_LAYER and any(np.mean(image.cube[image.bands.index(b)] == 0) > GAP_SHARE for b in "grz" if b in image.bands):
            try:
                image = fill_gaps(image, load_legacy(fetch_legacy_cutout(ra, dec, cache_dir, layer=GAP_LAYER), ra, dec))
            except (OSError, ValueError) as exc:
                logger.warning(f"The survey image has gaps that could not be filled: {exc}")
        return image
    if not settings.get("image_path"):
        raise ValueError(f"identify.image_source is '{source}', but identify.image_path is not set")
    path = Path(settings["image_path"]).expanduser()
    if source == "directory":
        if not path.is_dir():
            raise ValueError(f"{path} is not a directory")
        paths = sorted(p for p in path.iterdir() if p.name.lower().endswith(IMAGE_SUFFIXES))
        if not paths:
            raise ValueError(f"No FITS files in {path}")
    else:
        if not path.is_file():
            raise ValueError(f"{path} is not a file")
        paths = [path]
    return load_images(paths, ra=ra, dec=dec, pixscale=settings.get("image_pixscale"),
                       zeropoint=settings.get("image_zeropoint"), source=source)
