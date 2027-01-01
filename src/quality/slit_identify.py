"""Identify which sky object each trace belongs to, by matching the slit profile to an image.

The light along the slit in the reduced 2D frame is compared with the light an image would send
through a 2 arcsec slit, for every position angle, offset, pixel scale and direction. The header
position angle is not used, so agreement with it is an independent check. Only if this match is not
secure (faint fields) are angle and direction taken from the header, and the slit is just shifted.

1. an image of the field: a Legacy Surveys download, or your own (``field_image``);
2. ``slit_profile``: spatial profile of the frame, trace drift removed;
3. ``match_slit``: coarse search of all angles, then refinement -> ``SlitSolution``;
4. ``identify_objects``: sky position and image magnitudes of each trace;
5. ``plot_slit_identification``: whole slit plus one thumbnail per object.
"""

import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter, uniform_filter1d

from ..conventions import KOSMOS_PLATE_SCALE, binned, frame_binning
from .field_image import LEGACY_SOFTENING, FieldImage, load_images, load_legacy

logger = logging.getLogger(__name__)
DEFAULT_DRIFT = 17.0         # px end to end, as joint.default_drift
CENTRE_COLUMN, CENTRE_RANGE = 1008.0, 80.0     # detector px; where the pointing falls along the slit: 939-1055 in seven frames with a secure match
FAR_RANGE, FAR_GAIN = 300.0, 0.08              # one frame was pointed 135 px further out (008); such a place must match better by FAR_GAIN
LIGHT_BANDS = dict(red=("r", 5800.0, 7100.0, 18.5), blue=("g", 4300.0, 5400.0, 17.7))    # band, window (A), magnitude of 1 e-/s per row (008 research)
LIGHT_EXCESS, LIGHT_SNR = 2.0, 3.0             # mag; objects seen right exceed the value of their grism by at most 1.6
HEADER_MAX_OFFSET = 15.0     # arcsec across the slit; up to 8 in those frames, about 12 in a hand-guided one

CUTOUT_URL = ("https://www.legacysurvey.org/viewer/fits-cutout?ra={ra:.6f}&dec={dec:.6f}"
              "&layer={layer}&pixscale={pixscale}&bands={bands}&size={size}")


def fetch_legacy_cutout(ra: float, dec: float, cache_dir, *, layer: str = "ls-dr10", bands: str = "griz",
                        pixscale: float = 0.262, size: int = 1500, tries: int = 4, pause: float = 15.0) -> Path:
    """Download one image cube (north up, east left), or return the cached copy.

    Only the coordinates are sent. The server refuses rapid requests (HTTP 429), so requests are
    made one at a time and retried after ``pause``, 2 ``pause``, ... seconds.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{layer}_{bands}_{ra:.5f}_{dec:+.5f}_{size}.fits"
    if out.exists():
        return out
    url = CUTOUT_URL.format(ra=ra, dec=dec, layer=layer, pixscale=pixscale, bands=bands, size=size)
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                payload = response.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            logger.warning(f"Legacy Surveys answered {exc.code}; retrying in {pause * (attempt + 1):.0f} s")
            time.sleep(pause * (attempt + 1))
    if not payload.startswith(b"SIMPLE"):
        raise ValueError(f"Legacy Surveys did not return a FITS image for layer {layer} at this position")
    out.write_bytes(payload)
    return out


@dataclass
class SlitSolution:
    """Slit placement on an image centred on (ra0, dec0). Offsets in arcsec, east and north positive."""
    pa: float              # degrees east of north
    offset: float          # perpendicular distance of the slit from the image centre
    scale: float           # arcsec per detector column
    direction: int         # +1: column increases along ``pa``; -1: against it
    s_ref: float           # position along the slit of column ``col_ref``
    col_ref: float
    correlation: float
    runner_up: float       # best correlation of any clearly different placement
    ra0: float = np.nan
    dec0: float = np.nan
    from_header: bool = False     # angle and direction taken from the header, not found from the light
    col_min: int = 0              # lit part of the slit used for the match
    col_max: int = 0

    @property
    def secure(self) -> bool:
        """Correlation is high and no different placement comes close."""
        return self.correlation > 0.7 and self.correlation - self.runner_up > 0.08

    def offsets(self, column) -> Tuple[np.ndarray, np.ndarray]:
        """(east, north) of a detector column at mid-frame."""
        s, t = self.s_ref + self.direction * (np.asarray(column, float) - self.col_ref) * self.scale, np.radians(self.pa)
        return s * np.sin(t) + self.offset * np.cos(t), s * np.cos(t) - self.offset * np.sin(t)

    def sky(self, column) -> Tuple[np.ndarray, np.ndarray]:
        """(RA, Dec) in degrees of a detector column at mid-frame."""
        e, n = self.offsets(column)
        return self.ra0 + e / 3600 / np.cos(np.radians(self.dec0)), self.dec0 + n / 3600


def slit_profile(skysub: np.ndarray, mask: np.ndarray, track: np.ndarray, columns: Tuple[int, int],
                 rows: Tuple[int, int] = (1800, 3300), block: int = 50, bin_x: int = 1, bin_y: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Mean light per column over ``rows``, shifted by the drift of ``track`` relative to mid-frame."""
    rows, block = binned(rows, bin_y), binned(block, bin_y)
    d = np.where(mask > 0, np.nan, skysub)
    cols, mid, out = np.arange(*columns), track[track.size // 2], []
    for a in range(rows[0], rows[1] - block + 1, block):
        p = np.nanmedian(d[a:a + block], axis=0)
        out.append(np.interp(cols + track[a + block // 2] - mid, np.arange(p.size), p))
    p = np.nanmean(out, axis=0)
    return cols, p - median_filter(p, 151 if bin_x == 1 else binned(151, bin_x) | 1)


def image_slit_profiles(image: np.ndarray, pixscale: float, pa: float, offsets: np.ndarray,
                        width: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Light through a slit at angle ``pa`` for each perpendicular offset: (s, profiles)."""
    t, half = np.radians(pa), image.shape[0] // 2 + 10
    s = np.arange(-half, half + 1)
    q = np.arange(np.min(offsets) / pixscale - 6, np.max(offsets) / pixscale + 7)
    S, Q = np.meshgrid(s, q)
    cy, cx = (np.array(image.shape) - 1) / 2
    light = map_coordinates(image, [cy + S * np.cos(t) - Q * np.sin(t), cx - S * np.sin(t) - Q * np.cos(t)],
                            order=1, cval=0.0)
    light = uniform_filter1d(light, max(int(round(width / pixscale)), 1), axis=0)
    prof = light[[int(np.argmin(np.abs(q * pixscale - o))) for o in offsets]]
    return s * pixscale, prof - np.median(prof, axis=1, keepdims=True)


def header_slit_pa(header) -> Optional[float]:
    """Position angle (degrees east of north) towards which detector columns increase, or None.

    KOSMOS writes the rotator angle OBJANGLE; the slit lies 90 degrees from it.
    """
    angle = header.get("OBJANGLE")
    return None if angle is None or angle == "" else float((float(angle) + 90.0) % 360)


def _search(profile, image, pixscale, pas, offsets, scales, softening, directions=(1, -1), start_range=None):
    """Rows of (correlation, pa, offset, scale, direction, s of first column), best start per trial."""
    size, res = profile.size, []
    o = (profile - profile.mean())
    o = o / np.sqrt((o ** 2).sum())
    n = 2 ** int(np.ceil(np.log2(image.shape[0] * pixscale / min(scales) + size)))
    f_obs, f_box = np.conj(np.fft.rfft(o, n)), np.conj(np.fft.rfft(np.ones(size), n))
    for pa in pas:
        s, prof = image_slit_profiles(image, pixscale, pa, offsets)
        for scale in scales:
            grid = np.arange(s[0], s[-1], scale)
            if grid.size <= size:
                continue
            model = np.array([np.interp(grid, s, p) for p in prof])
            model = np.arcsinh(np.clip(model, 0, None) / softening)
            for direction in directions:
                q = model[:, ::direction]
                F, F2 = np.fft.rfft(q, n, axis=1), np.fft.rfft(q ** 2, n, axis=1)
                cross, m1, m2 = (np.fft.irfft(a, n)[:, :grid.size - size] for a in (F * f_obs, F * f_box, F2 * f_box))
                corr = cross / np.sqrt(np.maximum(m2 - m1 ** 2 / size, 1e-3 * size))
                first = grid[::direction][:corr.shape[1]]              # position of the first column
                if start_range is not None:
                    corr = np.where((first >= start_range[0]) & (first <= start_range[1]), corr, -1.0)
                k = corr.argmax(axis=1)
                start = first[k]
                res += [(corr[i, k[i]], pa, offsets[i], scale, direction, start[i]) for i in range(len(offsets))]
    return np.array(res)


def match_slit(profile: np.ndarray, columns: np.ndarray, image: np.ndarray, pixscale: float, *,
               ra0: float = np.nan, dec0: float = np.nan, scale: Optional[float] = None,
               max_offset: float = 20.0, n_refine: int = 5,
               softening: float = LEGACY_SOFTENING, slit_pa: Optional[float] = None, bin_x: int = 1,
               centre_range: float = CENTRE_RANGE) -> SlitSolution:
    """Find the slit placement on ``image`` (north up, east left) that reproduces ``profile``.

    All position angles are searched in 2 degree steps, both directions, and perpendicular
    offsets up to ``max_offset`` arcsec; the ``n_refine`` best distinct placements are refined in
    angle, offset and scale, and the best of them is returned with the correlation of the next.

    With ``slit_pa`` (``header_slit_pa``) angle and direction are kept, and the image centre must be the pointing: only the
    position across and along the slit is searched, within ``centre_range`` detector columns of the middle of the slit. ``scale`` is in
    arcsec per column of the frame.
    """
    scale = KOSMOS_PLATE_SCALE * bin_x if scale is None else scale
    o = gaussian_filter1d(np.asarray(profile, float), 1.5 / bin_x)
    sig = 1.4826 * np.median(np.abs(o - np.median(o)))
    o = np.arcsinh(np.clip(o, 0, None) / (3 * sig))
    pas, turn, known = np.arange(0, 180, 2.0), np.arange(-2, 2.1, 0.5), {}
    if slit_pa is not None:
        direction, max_offset = (1 if slit_pa % 360 < 180 else -1), HEADER_MAX_OFFSET
        ends = sorted(direction * (columns[0] - (CENTRE_COLUMN - d) / bin_x) * scale for d in (-centre_range, centre_range))
        pas, turn, known = np.array([slit_pa % 180]), np.array([0.0]), dict(directions=(direction,), start_range=ends)
    coarse = _search(o, image, pixscale, pas, np.arange(-max_offset, max_offset + 0.1, 1.0), [scale], softening, **known)
    if coarse.size == 0:
        raise ValueError("The image is smaller than the slit")

    def distinct(a, b):
        return ((np.abs((a[:, 1] - b[1] + 90) % 180 - 90) > 6) | (np.abs(a[:, 2] - b[2]) > 6) | (a[:, 4] != b[4])
                | (np.abs(a[:, 5] - b[5]) > 10))

    # A coarse step can miss the peak, so refine several different placements and compare those.
    refined, left = [], coarse
    while len(refined) < n_refine and len(left):
        b = left[left[:, 0].argmax()]
        fine = _search(o, image, pixscale, b[1] + turn, b[2] + np.arange(-1.5, 1.6, 0.25),
                       scale * (1 + np.arange(-0.02, 0.021, 0.01)), softening, **known)
        refined.append(fine[fine[:, 0].argmax()])
        left = left[distinct(left, b)]
    refined = np.array(refined)
    b = refined[refined[:, 0].argmax()]
    other = refined[distinct(refined, b)]
    runner_up = other[:, 0].max() if len(other) else -1.0
    sol = SlitSolution(pa=float(b[1] % 180), offset=float(b[2]), scale=float(b[3]), direction=int(b[4]),
                       s_ref=float(b[5]), col_ref=float(columns[0]), correlation=float(b[0]),
                       runner_up=float(runner_up), ra0=ra0, dec0=dec0, from_header=slit_pa is not None)
    if not 0 <= b[1] < 180:  # same slit, described from the other end
        sol.direction, sol.offset, sol.s_ref = -sol.direction, -sol.offset, -sol.s_ref
    return sol


def match_slit_from_header(profile, columns, image, pixscale, slit_pa: float, **known) -> SlitSolution:
    """``match_slit`` with the header angle: near the middle of the slit first, then up to ``FAR_RANGE`` columns away (008).

    The far place counts only if it matches better by ``FAR_GAIN``; otherwise it is the rival of the near one.
    """
    near, far = (match_slit(profile, columns, image, pixscale, slit_pa=slit_pa, centre_range=r, **known) for r in (CENTRE_RANGE, FAR_RANGE))
    if far.correlation > near.correlation + FAR_GAIN:
        return far
    middle = float(np.mean(columns))
    apart = np.hypot(*(np.array(far.offsets(middle)) - near.offsets(middle)))
    return replace(near, runner_up=max(near.runner_up, far.correlation if apart > 6 else far.runner_up))


def light_excess(table, magnitudes, setup: str) -> float:
    """Magnitudes by which a spectrum is brighter than the image allows at its place; NaN if that cannot be said (008 FR-002).

    Slit losses and clouds only make a spectrum fainter, so a large positive value means a wrong place, or light that is not from the sky.
    """
    band, lo, hi, zero = LIGHT_BANDS["blue" if str(setup).startswith("blue") else "red"]
    if band not in magnitudes or not table.meta.get("EXPTIME"):
        return np.nan
    w, flux = np.asarray(table["wavelength"], float), np.ma.filled(np.ma.asarray(table["flux"], float), np.nan)
    use = (w > lo) & (w < hi) & np.isfinite(flux)
    rate = np.median(flux[use]) / table.meta["EXPTIME"] * _rows_unbinned(table.meta) if use.any() else np.nan
    if not rate > 0:
        return np.nan
    mag = float(magnitudes[band])                          # no light at all in the image: fainter than it can show
    return (mag if np.isfinite(mag) else 25.0) + 2.5 * np.log10(rate) - zero


def _rows_unbinned(meta) -> float:
    return 1.0 / float(meta.get("BINY", 1) or 1)


def light_check(tables, objects, setup: str) -> Tuple[bool, list]:
    """(placement is possible, excess per spectrum). Only the brightest spectrum decides: bumps without sky light are always weak."""
    excess = [light_excess(t, {b: o[b] for b in objects.colnames if len(b) == 1}, setup) for t, o in zip(tables, objects)]
    strong = [(float(t.meta["MEDSNR"]), x) for t, x in zip(tables, excess) if t.meta["MEDSNR"] >= LIGHT_SNR and np.isfinite(x)]
    return not (strong and max(strong)[1] > LIGHT_EXCESS), excess


def identify_objects(solution: SlitSolution, columns: Sequence[float], cube: np.ndarray, pixscale: float,
                     bands: Sequence[str] = "griz", radius: float = 1.25,
                     zeropoints: Optional[Sequence[float]] = None) -> Table:
    """Sky position and aperture magnitudes (AB, not seeing-matched) of each trace."""
    e, n = solution.offsets(np.asarray(columns, float))
    ra, dec = solution.sky(np.asarray(columns, float))
    out = Table(dict(column=np.asarray(columns, float), ra=ra, dec=dec, east=e, north=n))
    yy, xx = np.indices(cube.shape[1:])
    cy, cx = (np.array(cube.shape[1:]) - 1) / 2
    for k, band in enumerate(bands):
        bkg, mags, zp = np.median(cube[k]), [], 22.5 if zeropoints is None else zeropoints[k]
        for a, b in zip(e, n):
            ap = np.hypot(xx - (cx - a / pixscale), yy - (cy + b / pixscale)) < radius / pixscale
            f = (cube[k][ap] - bkg).sum()
            mags.append(zp - 2.5 * np.log10(f) if f > 0 else np.nan)
        out[band] = np.array(mags)
    return out


def display_image(cube: np.ndarray, bands: Sequence[str]) -> np.ndarray:
    """RGB image if g, r and z (or i) are there, else one band with an arcsinh stretch."""
    from astropy.visualization import make_lupton_rgb
    bands = list(bands)
    red = next((b for b in "zi" if b in bands), None)
    if red and "g" in bands and "r" in bands:
        r, g, b = (cube[bands.index(k)] - np.median(cube[bands.index(k)]) for k in (red, "r", "g"))
        unit = max(1.4826 * np.median(np.abs(g)), 1e-12) / 0.004      # 0.004 nanomaggies: Legacy Surveys r noise
        return make_lupton_rgb(0.75 * r / unit, 1.15 * g / unit, 2.0 * b / unit, minimum=-0.005, stretch=0.09, Q=8)
    plane = cube[next((bands.index(b) for b in "riz" if b in bands), 0)]
    plane = plane - np.median(plane)
    return np.arcsinh(np.clip(plane / max(1.4826 * np.median(np.abs(plane)), 1e-12), -1, 300) / 3)


def plot_slit_identification(solution: SlitSolution, objects: Table, cube: np.ndarray, pixscale: float, path,
                             bands: Sequence[str] = "griz", labels: Optional[Sequence[str]] = None,
                             thumbnail: float = 20.0) -> None:
    """Colour image of the whole slit with every object marked, and one thumbnail each."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from .spectrum_plots import use_project_style
    use_project_style()
    rgb = display_image(cube, bands)
    h = cube.shape[-1] / 2 * pixscale
    extent, t = [h, -h, -h, h], np.radians(solution.pa)
    labels = [f"{c:.0f}" for c in objects["column"]] if labels is None else list(labels)
    halo = [patheffects.withStroke(linewidth=3, foreground="k")]
    colours = plt.cm.rainbow(np.linspace(0.05, 0.95, max(len(objects), 2)))
    order = np.argsort(objects["column"])

    def draw(ax):
        ax.imshow(rgb, extent=extent, origin="lower", cmap="gray")
        s = np.array([-2 * h, 2 * h])
        for e in (-1, 1):
            q = solution.offset + e
            ax.plot(s * np.sin(t) + q * np.cos(t), s * np.cos(t) - q * np.sin(t), "w-", lw=1.3, alpha=0.8)

    ncol = 3
    nrow = max(int(np.ceil(len(objects) / ncol)), 2)
    fig = plt.figure(figsize=(29, 7 * nrow))
    gs = fig.add_gridspec(nrow, ncol + 2, width_ratios=[1, 1] + [0.85] * ncol, wspace=0.12, hspace=0.16)
    ax = fig.add_subplot(gs[:, :2])
    draw(ax)
    for j, i in enumerate(order):
        e, n = objects["east"][i], objects["north"][i]
        ax.plot(e, n, "o", mfc="none", mec=colours[j], ms=17, mew=2.5)
        ax.annotate(labels[i], (e, n), xytext=(62 if j % 2 else -62, 0), textcoords="offset points", color=colours[j],
                    ha="center", va="center", fontsize=24, path_effects=halo,
                    arrowprops=dict(arrowstyle="-", color=colours[j], lw=1.5, shrinkB=9))
    e, n = np.array(objects["east"]), np.array(objects["north"])
    half = min(max(np.ptp(e), np.ptp(n)) / 2 + 25, h)
    ax.set_xlim((e.max() + e.min()) / 2 + half, (e.max() + e.min()) / 2 - half)
    ax.set_ylim((n.max() + n.min()) / 2 - half, (n.max() + n.min()) / 2 + half)
    ax.set_xlabel(r"East offset (arcsec)")
    ax.set_ylabel(r"North offset (arcsec)")
    ax.set_title(r"Fitted 2$''$ slit: PA %.1f$^\circ$, correlation %.2f" % (solution.pa, solution.correlation))
    for j, i in enumerate(order):
        ax = fig.add_subplot(gs[j // ncol, 2 + j % ncol])
        draw(ax)
        ax.plot(e[i], n[i], "o", mfc="none", mec=colours[j], ms=46, mew=2.5)
        ax.set_xlim(e[i] + thumbnail / 2, e[i] - thumbnail / 2)
        ax.set_ylim(n[i] - thumbnail / 2, n[i] + thumbnail / 2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(labels[i])
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def match_frame(reduced_dir, frame: str, field: FieldImage, slit_pa: Optional[float] = None) -> SlitSolution:
    """Place the slit of a reduced frame on ``field``, following the most significant trace.

    If the light alone does not give a secure placement, angle and direction come from the header (SLITPA), or from ``slit_pa``.
    """
    reduced_dir = Path(reduced_dir)
    tables = [Table.read(f) for f in sorted((reduced_dir / "spectra_1d").glob(f"{frame}_x*.fits"))]
    with fits.open(reduced_dir / "reduced_2d" / f"{frame}_skysub.fits") as h:
        skysub, mask, sky = (h[k].data.astype(float) for k in ("SKYSUB", "MASK", "SKY"))
        slit_pa, binning = h[0].header.get("SLITPA", slit_pa), frame_binning(h[0].header)
    track = None
    if tables:
        best = max(tables, key=lambda t: t.meta["TRCZ"])
        best.sort("row")
        track = np.array(best["column"], float)
    return place_slit(skysub, mask, sky, track, field, slit_pa, frame, binning)


def place_slit(skysub, mask, sky, track, field: FieldImage, slit_pa: Optional[float], frame: str = "",
               binning: Tuple[int, int] = (1, 1)) -> SlitSolution:
    """``match_frame`` on arrays. ``track`` is the column of the best trace at every row, or None."""
    bx, by = binning
    if track is None:                            # nothing extracted: the usual drift of KOSMOS traces is close enough
        track = skysub.shape[1] / 2 + DEFAULT_DRIFT / bx * np.linspace(-0.5, 0.5, skysub.shape[0])
    level = np.median(sky[slice(*binned((1800, 3300), by))], axis=0)
    lit = np.flatnonzero(level > 0.3 * np.percentile(level, 90))
    if lit.size < 100 / bx:
        raise ValueError("The sky is too faint to see the ends of the slit")
    cols, prof = slit_profile(skysub, mask, track, (int(lit[0]) + binned(15, bx), int(lit[-1]) - binned(15, bx)), bin_x=bx, bin_y=by)
    solution = match_slit(prof, cols, field.match_plane, field.pixscale, ra0=field.ra0, dec0=field.dec0,
                          softening=field.softening, bin_x=bx)
    if not solution.secure and slit_pa is not None and field.has_sky:
        solution = match_slit_from_header(prof, cols, field.match_plane, field.pixscale, float(slit_pa), ra0=field.ra0, dec0=field.dec0,
                                          softening=field.softening, bin_x=bx)
    if not solution.secure:
        logger.warning(f"{frame}: Slit match is ambiguous: correlation {solution.correlation:.2f}, "
                       f"next placement {solution.runner_up:.2f}")
    solution.col_min, solution.col_max = int(cols[0]), int(cols[-1])
    return solution


def identify_frame(reduced_dir, frame: str, *, ra: Optional[float] = None, dec: Optional[float] = None, image=None,
                   layer: str = "ls-dr10", extra_columns: Sequence[float] = (),
                   field: Optional[FieldImage] = None) -> Tuple[SlitSolution, Table]:
    """Run the whole identification on the products of ``kosmos-reduce`` for one frame.

    The image is ``field`` if given, else the FITS file ``image``, else a Legacy Surveys download at (ra, dec).
    Writes ``<frame>_objects.ecsv`` and ``<frame>_slit_identification.png``.
    """
    reduced_dir = Path(reduced_dir)
    files = sorted((reduced_dir / "spectra_1d").glob(f"{frame}_x*.fits"))
    if not files:
        raise FileNotFoundError(f"No spectra of {frame} in {reduced_dir / 'spectra_1d'}")
    if field is None and image is not None:
        field = load_images([image], ra=ra, dec=dec)
    elif field is None:
        if ra is None or dec is None:
            raise ValueError("Give the field position, or an image")
        field = load_legacy(fetch_legacy_cutout(ra, dec, reduced_dir / "images", layer=layer), ra, dec)
    solution = match_frame(reduced_dir, frame, field)
    columns = [float(fits.getval(f, "TRCX", ext=1)) for f in files] + list(map(float, extra_columns))
    objects = identify_objects(solution, columns, field.cube, field.pixscale, field.bands, zeropoints=field.zeropoints)
    objects.meta.update(frame=frame, image=field.source, pa=solution.pa, offset=solution.offset, scale=solution.scale,
                        direction=solution.direction, correlation=solution.correlation,
                        runner_up=solution.runner_up, secure=bool(solution.secure))
    objects.write(reduced_dir / "spectra_1d" / f"{frame}_objects.ecsv", overwrite=True)
    (reduced_dir / "diagnostic_plots").mkdir(exist_ok=True)
    plot_slit_identification(solution, objects, field.cube, field.pixscale,
                             reduced_dir / "diagnostic_plots" / f"{frame}_slit_identification.png", bands=field.bands)
    return solution, objects
