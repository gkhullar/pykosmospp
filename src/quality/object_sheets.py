"""One PDF per target with a page per object: spectra of all frames, sky cutout with the slit, colours, DESI spectrum (008)."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.table import Table

from ..conventions import frame_binning
from ..extraction.review import decisions_path, read_decisions
from .slit_identify import LIGHT_EXCESS, SlitSolution, display_image, identify_objects, light_check, match_frame
from .survey_data import desi_spectrum, desi_targets, nearest_target, photometry, source_through_slit
from .synthetic_colors import synthetic_colors

logger = logging.getLogger(__name__)

SAME_OBJECT = 1.5            # arcsec between frames
SAME_FIELD = 180.0           # arcsec between pointings of one target
JOINT_REACH, JOINT_SNR = 12.0, 3.0     # detector columns from the joint of the amplifiers, where weak bumps appear without sky light
PANELS = 4                   # spectra drawn per page
SMOOTH = 15.0                # A
CUTOUT = 24.0                # arcsec
SKY_LINES, TELLURIC = (5577.3, 5891.0, 6300.3, 6363.8), ((6865, 6950), (7590, 7700))
LINES = dict(
    GALAXY=((3728.6, "[O\\,II]"), (3933.7, "K"), (3968.5, "H"), (4101.7, r"H$\delta$"), (4304.4, "G"), (4861.3, r"H$\beta$"), (4958.9, ""),
            (5006.8, "[O\\,III]"), (5175.4, "Mg"), (5892.9, "Na"), (6562.8, r"H$\alpha$"), (6724.0, "[S\\,II]")),
    QSO=((1215.7, r"Ly$\alpha$"), (1549.1, "C\\,IV"), (1908.7, "C\\,III]"), (2798.8, "Mg\\,II"), (4861.3, r"H$\beta$"), (5006.8, "[O\\,III]"),
         (6562.8, r"H$\alpha$")),
    STAR=((3933.7, "K"), (3968.5, "H"), (4340.5, r"H$\gamma$"), (4861.3, r"H$\beta$"), (5175.4, "Mg"), (5892.9, "Na"), (6562.8, r"H$\alpha$")))
PLACES = dict(secure="", uncertain="Slit position uncertain", refused="Slit position wrong or unknown", none="No sky image")


@dataclass
class Spectrum:
    """One extracted spectrum and where it lies on the sky."""
    frame: str
    table: Table
    header: fits.Header
    marked: bool
    place: str                         # key of PLACES
    solution: Optional[SlitSolution] = None
    image: object = None               # FieldImage
    ra: float = np.nan
    dec: float = np.nan
    magnitudes: Dict[str, float] = field(default_factory=dict)
    excess: float = np.nan

    @property
    def snr(self) -> float:
        return float(self.table.meta["MEDSNR"])

    @property
    def column(self) -> float:
        return float(self.table.meta["TRCX"])


@dataclass
class SkyObject:
    """An object with its spectra, best first, and what the surveys know about it."""
    spectra: List[Spectrum]
    magnitudes: Dict[str, float] = field(default_factory=dict)
    source: str = ""                   # where the magnitudes come from
    colors: Dict[str, tuple] = field(default_factory=dict)
    desi: Optional[Table] = None
    notes: List[str] = field(default_factory=list)


def _pointing(head) -> np.ndarray:
    return np.array([Angle(str(head["FIELDRA"]), "hourangle").deg, Angle(str(head["FIELDDEC"]), "deg").deg])


def _apart(a, b) -> float:
    return float(np.hypot((a[0] - b[0] + 180) % 360 - 180, 0) * np.cos(np.radians(a[1])) * 3600) if a[1] == b[1] else \
        float(np.hypot(((a[0] - b[0] + 180) % 360 - 180) * np.cos(np.radians(a[1])), a[1] - b[1]) * 3600)


def targets(reduced_dir) -> Dict[str, List[str]]:
    """Frames per target: same name and pointings within ``SAME_FIELD``."""
    reduced_dir, groups = Path(reduced_dir), []
    for path in sorted((reduced_dir / "reduced_2d").glob("*_skysub.fits")):
        head, frame = fits.getheader(path), path.name[:-len("_skysub.fits")]
        name = re.sub(r"[^A-Za-z0-9+_-]+", "", str(head.get("OBJNAME", ""))) or "target"
        where = _pointing(head) if "FIELDRA" in head else np.full(2, np.nan)
        for g in groups:
            if g[0] == name and not _apart(where, g[1]) > SAME_FIELD:
                g[2].append(frame)
                break
        else:
            groups.append((name, where, [frame]))
    names = [g[0] for g in groups]
    return {n if names.count(n) == 1 else f"{n}_{names[:i + 1].count(n)}": g[2] for i, (n, g) in enumerate(zip(names, groups))}


def _header(reduced_dir, frame: str):
    """Header of a reduced frame; set-up and slit angle from the raw frame if it was reduced before v0.5."""
    from ..extraction.stack import complete_header
    head = fits.getheader(Path(reduced_dir) / "reduced_2d" / f"{frame}_skysub.fits")
    try:
        return complete_header(reduced_dir, frame, head)
    except (OSError, ValueError, StopIteration) as exc:
        logger.warning(f"{frame}: set-up and slit angle unknown ({exc})")
        return head


def frame_spectra(reduced_dir, frame: str, config: dict) -> List[Spectrum]:
    """Spectra of a frame with their sky positions. The stored placement is used unless its light is impossible."""
    from .field_image import load_field_image
    reduced_dir = Path(reduced_dir)
    tables = [Table.read(f) for f in sorted((reduced_dir / "spectra_1d").glob(f"{frame}_x*.fits"))]
    marks = read_decisions(decisions_path(reduced_dir, frame))
    head = _header(reduced_dir, frame)
    near = 6.0 / frame_binning(head)[0]

    def decision(t):
        close = [m for m in marks if abs(float(m["column"]) - float(t.meta["TRCX"])) <= near]
        return min(close, key=lambda m: abs(float(m["column"]) - float(t.meta["TRCX"])))["decision"] if close else ""
    kept = [(t, decision(t)) for t in tables]
    kept = [(t, d) for t, d in kept if d not in ("not_real", "same")]
    out = [Spectrum(frame, t, head, d == "real", "none") for t, d in kept]
    if not out:
        return []
    try:
        image = load_field_image(config.get("identify") or {}, head, reduced_dir / "images")
    except (OSError, ValueError) as exc:
        logger.warning(f"{frame}: no sky image ({exc})")
        image = None
    if image is None:
        return out
    listed = reduced_dir / "review" / f"{frame}_candidates.ecsv"
    stored = Table.read(listed).meta.get("slit") if listed.exists() else None
    setup, columns = str(head.get("SETUP", "red")), [s.column for s in out]

    def judge(solution):
        objects = identify_objects(solution, columns, image.cube, image.pixscale, image.bands, zeropoints=image.zeropoints)
        possible, excess = light_check([s.table for s in out], objects, setup)
        return objects, possible, excess
    solution, found = SlitSolution(**stored) if stored else None, None
    if solution is not None:
        found = judge(solution)
    if found is None or not found[1]:
        try:
            solution = match_frame(reduced_dir, frame, image, slit_pa=head.get("SLITPA"))
        except ValueError as exc:
            logger.warning(f"{frame}: {exc}")
            return out
        found = judge(solution)
    objects, possible, excess = found
    for s, o, x in zip(out, objects, excess):
        s.place, s.solution, s.image, s.excess = ("secure" if solution.secure else "uncertain") if possible else "refused", solution, image, x
        s.ra, s.dec, s.magnitudes = float(o["ra"]), float(o["dec"]), {b: float(o[b]) for b in image.bands if len(b) == 1}
    return out


def join(spectra: List[Spectrum]) -> List[SkyObject]:
    """One entry per object on the sky, brightest first. Spectra without a trusted position stay alone."""
    groups: List[List[Spectrum]] = []
    for s in sorted(spectra, key=lambda s: -s.snr):
        if s.place in ("secure", "uncertain") and np.isfinite(s.ra):
            near = [g for g in groups if g[0].place in ("secure", "uncertain") and all(q.frame != s.frame for q in g)
                    and _apart((s.ra, s.dec), (g[0].ra, g[0].dec)) <= SAME_OBJECT]
            if near:
                min(near, key=lambda g: _apart((s.ra, s.dec), (g[0].ra, g[0].dec))).append(s)
                continue
        groups.append([s])
    return [SkyObject(g) for g in groups]


def describe(o: SkyObject, surveys: dict, cache) -> SkyObject:
    """Add magnitudes, colours of the best spectrum and the DESI spectrum. ``surveys``: catalogues of the field."""
    s = o.spectra[0]
    o.colors = synthetic_colors(s.table, str(s.header.get("SETUP", "")))
    if s.snr < JOINT_SNR and abs(s.column * frame_binning(s.header)[0] - 1024) <= JOINT_REACH:
        o.notes.append("Beside the joint of the two amplifiers: weak bumps appear here without light from the sky")
    if s.place in ("refused", "none"):
        return o
    if np.isfinite(s.excess) and s.excess > LIGHT_EXCESS:
        o.notes.append("More light than the image shows at this place: another object, or not light from the sky")
        return o
    o.magnitudes, o.source = s.magnitudes, "aperture"
    ra, dec, sources, desi = s.ra, s.dec, surveys.get("photometry"), surveys.get("desi")
    i = source_through_slit(sources, ra, dec, s.solution.pa) if sources is not None and len(sources) else None
    if i is not None:
        o.magnitudes, o.source = {b: float(sources[b][i]) for b in "griz"}, str(sources.meta.get("LAYER", "catalogue"))
        ra, dec = float(sources["ra"][i]), float(sources["dec"][i])
    k = nearest_target(desi, ra, dec) if desi is not None else None
    if k is not None:
        try:
            o.desi = desi_spectrum(desi[k], cache)
        except (OSError, ValueError) as exc:
            o.notes.append("There is a DESI spectrum, but it could not be read")
            logger.warning(f"DESI {desi['targetid'][k]}: {exc}")
    return o


def field_surveys(image, cache, *, use_desi: bool = True) -> dict:
    """Catalogues around a field; what cannot be read is left out with a warning."""
    out = {}
    for key, read in (("photometry", photometry), ("desi", desi_targets if use_desi else None)):
        if read is None:
            continue
        try:
            out[key] = read(image.ra0, image.dec0, cache)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning(f"No {key} from the surveys: {exc}")
    return out


# --- drawing ----------------------------------------------------------------------------------------------------------
def _tex(text: str) -> str:
    return re.sub(r"([_%&#$])", r"\\\1", str(text))


def _smoothed(table, width: float = SMOOTH):
    from .spectrum_plots import smooth_ivar
    w, f, e = (np.ma.filled(np.ma.asarray(table[k], float), np.nan) for k in ("wavelength", "flux", "error"))
    step = abs(np.nanmedian(np.diff(w)))
    return (w, *smooth_ivar(f, e, max(int(round(width / step)), 1)))


def _draw_spectrum(ax, table, color, limits, kind=""):
    w, f, e = _smoothed(table)
    ax.fill_between(w, f - e, f + e, color=color, alpha=0.25, lw=0)
    ax.plot(w, f, color=color, lw=1.3)
    ax.axhline(0, color="0.5", lw=1, ls="--")
    for a, b in TELLURIC:
        ax.axvspan(a, b, color="0.9", lw=0, zorder=-5)
    for x in SKY_LINES:
        ax.axvspan(x - 8, x + 8, color="0.9", lw=0, zorder=-5)
    use = np.isfinite(f) & (w > limits[0]) & (w < min(limits[1], 8700))
    for x in SKY_LINES:
        use &= np.abs(w - x) > 15
    if use.any():
        lo, hi = np.percentile(f[use], [0.5, 99.8])
        ax.set_ylim(min(0, lo) - 0.08 * (hi - lo), hi + 0.35 * (hi - lo))
    ax.set_xlim(*limits)


def _slit(ax, solution, half):
    t, s = np.radians(solution.pa), np.array([-2 * half, 2 * half])
    for q in (solution.offset - 1, solution.offset + 1):
        ax.plot(s * np.sin(t) + q * np.cos(t), s * np.cos(t) - q * np.sin(t), "w-", lw=1.5, alpha=0.8)


def inset_text(o: SkyObject) -> List[str]:
    """Magnitudes and colours as LaTeX lines: image first, then the same colour from the spectrum."""
    out, m = [], o.magnitudes
    if np.isfinite(m.get("r", np.nan)):
        out.append(rf"$r = {m['r']:.2f}$")
    names = [n for n in ("r-z", "g-r", "r-i") if n in o.colors or (n != "r-i" and all(np.isfinite(m.get(b, np.nan)) for b in n.split("-")))]
    for name in names:
        a, b = name.split("-")
        text = rf"${a}-{b}"
        if np.isfinite(m.get(a, np.nan)) and np.isfinite(m.get(b, np.nan)):
            text += rf" = {m[a] - m[b]:.2f}$"
            if name in o.colors:
                text += rf"; spectrum ${o.colors[name][0]:.2f} \pm {o.colors[name][1]:.2f}$"
        else:
            text += rf"$: spectrum ${o.colors[name][0]:.2f} \pm {o.colors[name][1]:.2f}$"
        out.append(text)
    return out


def draw_page(o: SkyObject, target: str, number: str = ""):
    """Figure of one object."""
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from .spectrum_plots import use_project_style
    use_project_style()
    halo = [patheffects.withStroke(linewidth=3, foreground="k")]
    shown, best = o.spectra[:PANELS], o.spectra[0]
    rows = len(shown) + (o.desi is not None)
    height = max(3.7 * rows + 1.6, 12.6)
    fig = plt.figure(figsize=(22, height))
    left = fig.add_gridspec(rows, 1, left=0.06, right=0.69, bottom=0.9 / height, top=1 - 1.75 / height, hspace=0.07)
    waves = [np.asarray(s.table["wavelength"], float) for s in shown]
    limits = (max(min(w.min() for w in waves), 3600), max(w.max() for w in waves))
    axes = [fig.add_subplot(left[i]) for i in range(rows)]
    for ax, s in zip(axes, shown):
        _draw_spectrum(ax, s.table, "k", limits)
        mark = "" if s.marked else ", not reviewed"
        ax.text(0.012, 0.95, rf"APO {_tex(s.frame)}, column {s.column:.0f}, {float(s.table.meta['EXPTIME']):.0f} s, S/N {s.snr:.1f} per pixel{mark}",
                transform=ax.transAxes, va="top", fontsize=18)
        ax.set_ylabel(r"e$^-$ per pixel")
    if o.desi is not None:
        d, ax = o.desi.meta, axes[-1]
        _draw_spectrum(ax, o.desi, "C0", limits)
        z = float(d.get("Z", np.nan))
        text = (rf", $z = {z:.3f}$" if np.isfinite(z) else "") + (", redshift uncertain" if d["ZWARN"] else "")
        ax.text(0.012, 0.95, rf"DESI {str(d['RELEASE']).upper()}, {_tex(d['SPECTYPE'].lower())}{text}", transform=ax.transAxes, va="top",
                fontsize=18, color="C0")
        ax.set_ylabel(r"$10^{-17}$ erg/s/cm$^2$/\AA", fontsize=16)
        z = 0.0 if d["SPECTYPE"] == "STAR" else z
        shown_lines = [(x * (1 + z), n) for x, n in LINES.get(d["SPECTYPE"], LINES["GALAXY"]) if limits[0] < x * (1 + z) < limits[1]]
        for x, name in shown_lines if not d["ZWARN"] else ():
            for a in axes:
                a.axvline(x, color="C1", lw=1.3, ls=":", zorder=-1)
            axes[0].annotate(name, (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 4), textcoords="offset points", ha="center", color="C1", fontsize=15)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(r"Observed wavelength, air (\AA)")

    side, text = 0.27, inset_text(o)                                   # right: cutout and whole slit, both square
    high = side * 22 / height
    if best.solution is not None:
        rgb, h = display_image(best.image.cube, best.image.bands), best.image.cube.shape[-1] / 2 * best.image.pixscale
        e, n = (float(v) for v in best.solution.offsets(best.column))
        zoom = fig.add_axes([0.715, 1 - 1.75 / height - high, side, high])
        whole = fig.add_axes([0.715, 1 - 1.95 / height - 1.95 * high, side, 0.92 * high])
        trusted = best.place == "secure"
        for ax in (zoom, whole):
            ax.imshow(rgb, extent=[h, -h, -h, h], origin="lower", cmap="gray")
            _slit(ax, best.solution, h)
            ax.set_xticks([])
            ax.set_yticks([])
        zoom.plot(e, n, "o", mfc="none", mec="C1" if trusted else "C3", ms=46, mew=2.5, ls="none")
        zoom.set_xlim(e + CUTOUT / 2, e - CUTOUT / 2)
        zoom.set_ylim(n - CUTOUT / 2, n + CUTOUT / 2)
        zoom.plot([e + CUTOUT * 0.45, e + CUTOUT * 0.45 - 5], [n - CUTOUT * 0.45] * 2, "w-", lw=3)
        zoom.text(e + CUTOUT * 0.45 - 2.5, n - CUTOUT * 0.43, r"5$''$", color="w", ha="center", va="bottom", fontsize=17, path_effects=halo)
        zoom.text(0.03, 0.97, "\n".join(text), transform=zoom.transAxes, color="w", va="top", fontsize=18, path_effects=halo, linespacing=1.35)
        for x, y, name in ((0.97, 0.17, "N"), (0.84, 0.045, "E")):
            zoom.text(x - 0.02, y, name, transform=zoom.transAxes, color="w", ha="center", va="center", fontsize=17, path_effects=halo)
        for xy in ((0.95, 0.14), (0.865, 0.045)):
            zoom.annotate("", xy, (0.95, 0.045), xycoords="axes fraction", textcoords="axes fraction", arrowprops=dict(arrowstyle="->", color="w", lw=2))
        whole.plot(e, n, "o", mfc="none", mec="C1" if trusted else "C3", ms=16, mew=2.5)
        ends = np.array(best.solution.offsets(np.array([best.solution.col_min, best.solution.col_max or 2 * best.column], float)))
        size = min(np.abs(ends).max() + 8, h)
        whole.set_xlim(size, -size)
        whole.set_ylim(-size, size)
        whole.text(0.03, 0.97, r"Whole slit, $%.0f''$ wide field" % (2 * size), transform=whole.transAxes, color="w", va="top", fontsize=17, path_effects=halo)
    else:
        fig.text(0.72, 1 - 2.2 / height, "\n".join(["No sky image", *text]), va="top", fontsize=18)
    place = rf", RA {best.ra:.5f}, Dec {best.dec:+.5f}" if best.place in ("secure", "uncertain") else ""
    fig.text(0.06, 1 - 0.45 / height, rf"{_tex(target)}{number}{place}", fontsize=24, va="center")
    others = [s.frame for s in o.spectra[PANELS:]]
    notes = [PLACES[best.place] + (": check that the circle is on the right object" if best.place == "uncertain" else "")] if PLACES[best.place] else []
    notes += o.notes + ([f"Also in {', '.join(others)}"] if others else [])
    fig.text(0.06, 1 - 0.95 / height, _tex(". ".join(notes)), fontsize=18, va="center", color="C3" if best.place != "secure" or o.notes else "k")
    return fig


def write_sheets(reduced_dir, target: str, frames: List[str], config: dict, out_dir=None) -> Optional[Path]:
    """``sheets/<target>.pdf`` and ``sheets/<target>.ecsv``; None if the target has no spectra."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    reduced_dir = Path(reduced_dir)
    cache, out_dir = reduced_dir / "images", Path(out_dir or reduced_dir / "sheets")
    objects = join([s for f in frames for s in frame_spectra(reduced_dir, f, config)])
    if not objects:
        return None
    settings, surveys = config.get("sheets") or {}, {}
    image = next((s.image for o in objects for s in o.spectra if s.image is not None and s.image.has_sky), None)
    if image is not None and str((config.get("identify") or {}).get("image_source")).lower() == "legacy":       # the observer allowed the network
        surveys = field_surveys(image, cache, use_desi=bool(settings.get("desi", True)))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with PdfPages(out_dir / f"{target}.pdf", metadata=dict(Title=f"{target}: spectra")) as pdf:
        for i, o in enumerate(objects):
            describe(o, surveys, cache)
            fig = draw_page(o, target, rf", object {i + 1} of {len(objects)}")
            pdf.savefig(fig, dpi=110)
            plt.close(fig)
            s, nan = o.spectra[0], float("nan")
            rows.append(dict(page=i + 1, frames=",".join(q.frame for q in o.spectra), column=s.column, snr=s.snr, place=s.place, ra=s.ra, dec=s.dec,
                             reviewed=s.marked, light_excess=float(s.excess), magnitudes=o.source, **{b: o.magnitudes.get(b, nan) for b in "griz"},
                             **{f"{n}_{k}": o.colors.get(c, (nan, nan))[j] for c, n in (("g-r", "gr"), ("r-i", "ri"), ("r-z", "rz")) for j, k in enumerate(("spec", "err"))},
                             desi_targetid=o.desi.meta["TARGETID"] if o.desi is not None else "", desi_z=float(o.desi.meta.get("Z", nan)) if o.desi is not None else nan,
                             notes="; ".join(o.notes)))
    table = Table(rows=rows)
    table.meta = dict(target=target, desi_release="EDR and DR1, CC BY 4.0", magnitudes="AB, not corrected for Milky Way dust")
    table.write(out_dir / f"{target}.ecsv", overwrite=True)
    return out_dir / f"{target}.pdf"
