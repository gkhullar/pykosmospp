"""Identify which sky object each trace belongs to, by matching the slit profile to an image.

The light along the slit in the reduced 2D frame is compared with the light an image would send
through a 2 arcsec slit, for every position angle, offset, pixel scale and direction. The header
position angle is not used, so agreement with it is an independent check.

1. ``fetch_legacy_cutout``: Legacy Surveys image (griz FITS), cached on disk;
2. ``slit_profile``: spatial profile of the frame, trace drift removed;
3. ``match_slit``: coarse search of all angles, then refinement -> ``SlitSolution``;
4. ``identify_objects``: sky position and image magnitudes of each trace;
5. ``plot_slit_identification``: whole slit plus one thumbnail per object.
"""

import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter, uniform_filter1d

from ..conventions import KOSMOS_PLATE_SCALE

logger = logging.getLogger(__name__)

CUTOUT_URL = ("https://www.legacysurvey.org/viewer/fits-cutout?ra={ra:.6f}&dec={dec:.6f}"
              "&layer={layer}&pixscale={pixscale}&bands={bands}&size={size}")
IMAGE_SOFTENING = 0.02   # nanomaggies per pixel; arcsinh stretch of the image profile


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
                 rows: Tuple[int, int] = (1800, 3300), block: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """Mean light per column over ``rows``, shifted by the drift of ``track`` relative to mid-frame."""
    d = np.where(mask > 0, np.nan, skysub)
    cols, mid, out = np.arange(*columns), track[track.size // 2], []
    for a in range(rows[0], rows[1] - block + 1, block):
        p = np.nanmedian(d[a:a + block], axis=0)
        out.append(np.interp(cols + track[a + block // 2] - mid, np.arange(p.size), p))
    p = np.nanmean(out, axis=0)
    return cols, p - median_filter(p, 151)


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


def _search(profile, image, pixscale, pas, offsets, scales):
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
            model = np.arcsinh(np.clip(model, 0, None) / IMAGE_SOFTENING)
            for direction in (1, -1):
                q = model[:, ::direction]
                F, F2 = np.fft.rfft(q, n, axis=1), np.fft.rfft(q ** 2, n, axis=1)
                cross, m1, m2 = (np.fft.irfft(a, n)[:, :grid.size - size] for a in (F * f_obs, F * f_box, F2 * f_box))
                corr = cross / np.sqrt(np.maximum(m2 - m1 ** 2 / size, 1e-3 * size))
                k = corr.argmax(axis=1)
                start = grid[::direction][k]
                res += [(corr[i, k[i]], pa, offsets[i], scale, direction, start[i]) for i in range(len(offsets))]
    return np.array(res)


def match_slit(profile: np.ndarray, columns: np.ndarray, image: np.ndarray, pixscale: float, *,
               ra0: float = np.nan, dec0: float = np.nan, scale: float = KOSMOS_PLATE_SCALE,
               max_offset: float = 20.0, n_refine: int = 5) -> SlitSolution:
    """Find the slit placement on ``image`` (north up, east left) that reproduces ``profile``.

    All position angles are searched in 2 degree steps, both directions, and perpendicular
    offsets up to ``max_offset`` arcsec; the ``n_refine`` best distinct placements are refined in
    angle, offset and scale, and the best of them is returned with the correlation of the next.
    """
    o = gaussian_filter1d(np.asarray(profile, float), 1.5)
    sig = 1.4826 * np.median(np.abs(o - np.median(o)))
    o = np.arcsinh(np.clip(o, 0, None) / (3 * sig))
    coarse = _search(o, image, pixscale, np.arange(0, 180, 2.0), np.arange(-max_offset, max_offset + 0.1, 1.0), [scale])
    if coarse.size == 0:
        raise ValueError("The image is smaller than the slit")

    def distinct(a, b):
        return ((np.abs((a[:, 1] - b[1] + 90) % 180 - 90) > 6) | (np.abs(a[:, 2] - b[2]) > 6) | (a[:, 4] != b[4])
                | (np.abs(a[:, 5] - b[5]) > 10))

    # A coarse step can miss the peak, so refine several different placements and compare those.
    refined, left = [], coarse
    while len(refined) < n_refine and len(left):
        b = left[left[:, 0].argmax()]
        fine = _search(o, image, pixscale, b[1] + np.arange(-2, 2.1, 0.5), b[2] + np.arange(-1.5, 1.6, 0.25),
                       scale * (1 + np.arange(-0.02, 0.021, 0.01)))
        refined.append(fine[fine[:, 0].argmax()])
        left = left[distinct(left, b)]
    refined = np.array(refined)
    b = refined[refined[:, 0].argmax()]
    other = refined[distinct(refined, b)]
    runner_up = other[:, 0].max() if len(other) else -1.0
    sol = SlitSolution(pa=float(b[1] % 180), offset=float(b[2]), scale=float(b[3]), direction=int(b[4]),
                       s_ref=float(b[5]), col_ref=float(columns[0]), correlation=float(b[0]),
                       runner_up=float(runner_up), ra0=ra0, dec0=dec0)
    if not 0 <= b[1] < 180:  # same slit, described from the other end
        sol.direction, sol.offset, sol.s_ref = -sol.direction, -sol.offset, -sol.s_ref
    return sol


def identify_objects(solution: SlitSolution, columns: Sequence[float], cube: np.ndarray, pixscale: float,
                     bands: str = "griz", radius: float = 1.25) -> Table:
    """Sky position and aperture magnitudes (AB, not seeing-matched) of each trace."""
    e, n = solution.offsets(np.asarray(columns, float))
    ra, dec = solution.sky(np.asarray(columns, float))
    out = Table(dict(column=np.asarray(columns, float), ra=ra, dec=dec, east=e, north=n))
    yy, xx = np.indices(cube.shape[1:])
    cy, cx = (np.array(cube.shape[1:]) - 1) / 2
    for k, band in enumerate(bands):
        bkg, mags = np.median(cube[k]), []
        for a, b in zip(e, n):
            ap = np.hypot(xx - (cx - a / pixscale), yy - (cy + b / pixscale)) < radius / pixscale
            f = (cube[k][ap] - bkg).sum()
            mags.append(22.5 - 2.5 * np.log10(f) if f > 0 else np.nan)
        out[band] = np.array(mags)
    return out


def plot_slit_identification(solution: SlitSolution, objects: Table, cube: np.ndarray, pixscale: float, path,
                             bands: str = "griz", labels: Optional[Sequence[str]] = None,
                             thumbnail: float = 20.0) -> None:
    """Colour image of the whole slit with every object marked, and one thumbnail each."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from astropy.visualization import make_lupton_rgb
    from .spectrum_plots import use_project_style
    use_project_style()
    blue, green, red = (cube[bands.index(b)] - np.median(cube[bands.index(b)]) for b in "grz")
    rgb = make_lupton_rgb(0.75 * red, 1.15 * green, 2.0 * blue, minimum=-0.005, stretch=0.09, Q=8)
    h = cube.shape[-1] / 2 * pixscale
    extent, t = [h, -h, -h, h], np.radians(solution.pa)
    labels = [f"{c:.0f}" for c in objects["column"]] if labels is None else list(labels)
    halo = [patheffects.withStroke(linewidth=3, foreground="k")]
    colours = plt.cm.rainbow(np.linspace(0.05, 0.95, max(len(objects), 2)))
    order = np.argsort(objects["column"])

    def draw(ax):
        ax.imshow(rgb, extent=extent, origin="lower")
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


def identify_frame(reduced_dir, frame: str, *, ra: float, dec: float, image=None, layer: str = "ls-dr10",
                   extra_columns: Sequence[float] = ()) -> Tuple[SlitSolution, Table]:
    """Run the whole identification on the products of ``kosmos-reduce`` for one frame.

    ``image`` is a local griz FITS cube centred on (ra, dec) with north up, east left and 0.262
    arcsec pixels; if omitted it is downloaded. Writes ``<frame>_objects.ecsv`` and
    ``<frame>_slit_identification.png``.
    """
    reduced_dir = Path(reduced_dir)
    files = sorted((reduced_dir / "spectra_1d").glob(f"{frame}_x*.fits"))
    if not files:
        raise FileNotFoundError(f"No spectra of {frame} in {reduced_dir / 'spectra_1d'}")
    tables = []
    for f in files:
        t = Table.read(f)
        t.sort("row")
        tables.append(t)
    track = np.array(max(tables, key=lambda t: t.meta["TRCZ"])["column"], float)
    with fits.open(reduced_dir / "reduced_2d" / f"{frame}_skysub.fits") as h:
        skysub, mask, sky = (h[k].data.astype(float) for k in ("SKYSUB", "MASK", "SKY"))
    level = np.median(sky[1800:3300], axis=0)
    lit = np.flatnonzero(level > 0.3 * np.percentile(level, 90))
    cols, prof = slit_profile(skysub, mask, track, (int(lit[0]) + 15, int(lit[-1]) - 15))
    path = Path(image) if image is not None else fetch_legacy_cutout(ra, dec, reduced_dir / "images", layer=layer)
    cube = np.nan_to_num(fits.getdata(path).astype(float))
    solution = match_slit(prof, cols, cube[1], 0.262, ra0=ra, dec0=dec)
    if not solution.secure:
        logger.warning(f"Slit match is ambiguous: correlation {solution.correlation:.2f}, "
                       f"next placement {solution.runner_up:.2f}")
    columns = [float(t["column"][len(t) // 2]) for t in tables] + list(map(float, extra_columns))
    objects = identify_objects(solution, columns, cube, 0.262)
    objects.meta.update(frame=frame, pa=solution.pa, offset=solution.offset, scale=solution.scale,
                        direction=solution.direction, correlation=solution.correlation,
                        runner_up=solution.runner_up, secure=solution.secure)
    objects.write(reduced_dir / "spectra_1d" / f"{frame}_objects.ecsv", overwrite=True)
    (reduced_dir / "diagnostic_plots").mkdir(exist_ok=True)
    plot_slit_identification(solution, objects, cube, 0.262,
                             reduced_dir / "diagnostic_plots" / f"{frame}_slit_identification.png")
    return solution, objects
