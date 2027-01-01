"""Stack reduced frames of one target, search the stack, and extract what the observer marks on it (006).

1. ``make_groups``: frames that show the same strip of sky (target, set-up, slit angle, position across the slit);
2. ``set_shifts``: columns to add to each frame so that sources line up;
3. ``stack_group``: weighted mean aligned on the sky, on the detector, per telescope position, and position A minus B;
   the joint search and the evidence flags run on the sky stack;
4. ``write_stack``: products in the layout of a reduced frame, so that the review page and the decisions work as usual;
5. ``extract_stack``: objects marked real are extracted from every frame at their own column and combined in 1D.

Weights are one number per frame. Products of the single frames are only read.
"""

import csv
import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from astropy.coordinates import Angle
from astropy.io import fits
from astropy.table import Table
from numpy.polynomial import legendre
from scipy.ndimage import median_filter, shift as shift_image

from .. import __version__
from ..conventions import KOSMOS_PLATE_SCALE, SlitGeometry, binned, frame_binning
from .deblend import coadd
from .evidence import add_evidence, flat_defects
from .joint_search import joint_search
from .review import (MATCH_TOLERANCE, _date_of, apply_decisions, build_candidates, candidate_table, check_same, decisions_path, read_decisions,
                     review_state)

logger = logging.getLogger(__name__)

DEFAULTS = dict(offsets="auto", weights="auto", strip_tolerance=1.0, max_disagreement=1.0)      # tolerances in arcsec
STRONG_Z = 15.0            # candidates above this may measure the shift
SEARCH = 60.0              # detector px around the header shift
SAME_POSITION = 3.0        # detector px
SMALL_SHARE = 0.10         # a frame with less than this share of the information is named
REJECT = 6.0               # sigma, cosmic rays that the single frames missed
UNFIT = {"defective_column", "nearly_straight", "straight_trace", "amplifier_joint", "beside_negative"}      # not used for shifts


@dataclass
class Frame:
    """One reduced frame."""
    folder: Path
    name: str
    header: fits.Header
    rows: List[dict]                     # its candidate list, with the observer's marks and ``track``
    slit: Optional[dict] = None          # placement on the image, if the reduction made one
    group: str = ""
    shift: float = 0.0                   # columns to add to reach the first frame of the group
    header_shift: float = 0.0
    shift_source: str = "first"
    note: str = ""
    throughput: float = 1.0              # relative signal of a source: exposure time, corrected with common objects
    weight: float = 0.0

    def _data(self, name) -> np.ndarray:
        with fits.open(self.folder / "reduced_2d" / f"{self.name}_skysub.fits") as h:
            return h[name].data.astype(np.float32)

    @property
    def sky(self):
        return self._data("SKY")

    @property
    def mask(self):
        return self._data("MASK") > 0

    @property
    def skysub(self):
        return self._data("SKYSUB")

    @property
    def variance(self):
        return self._data("VARIANCE")

    @property
    def binning(self) -> Tuple[int, int]:
        return frame_binning(self.header)


@dataclass
class Stack:
    name: str
    frames: List[Frame]
    positions: Dict[str, List[str]]
    sky_stack: np.ndarray
    variance: np.ndarray
    mask: np.ndarray
    sky: np.ndarray
    detector_stack: np.ndarray
    position_stacks: Dict[str, np.ndarray]
    difference: Optional[np.ndarray]
    candidates: List[dict]
    notes: List[str] = field(default_factory=list)
    slit: object = None


# --- frames and groups -----------------------------------------------------------------------------------

def _z(row) -> float:
    z = [v for v in (row["z_loop"], row["z_joint"]) if np.isfinite(v)]
    return max(z) if z else 0.0


def _read_rows(path, n_rows: int) -> Tuple[List[dict], dict]:
    """Candidate rows of a review table, without decisions, and its metadata."""
    table, u, rows = Table.read(path), np.linspace(-1, 1, n_rows), []
    for r in table:
        row = {k: "" if v is np.ma.masked else v.item() if hasattr(v, "item") and np.ndim(v) == 0 else v for k, v in zip(table.colnames, r)}
        row.update({k: [f for f in str(row[k]).split(",") if f] for k in ("flags", "not_checked")}, decision="", note="", same_as=np.nan,
                   trace=None, track=legendre.legval(u, np.asarray(row["track"], float)))
        rows.append(row)
    return rows, table.meta


def _write_rows(path, rows, meta) -> None:
    table = candidate_table(rows)
    for key in ("position_text", "frame_marks"):
        table[key] = [str(r.get(key, "") or "") for r in rows] if rows else np.array([], "U1")
    table.meta.update(meta)
    table.write(path, overwrite=True)


def complete_header(reduced_dir, name: str, head):
    """Add ``SETUP`` and ``SLITPA`` from the raw frame to the header of a frame reduced before v0.5."""
    from ..io.inventory import read_header, setup_name, setup_of
    from ..io.organize import last_run
    from ..quality.slit_identify import header_slit_pa
    if "SLITPA" not in head or "SETUP" not in head:
        raw = read_header(next((last_run(reduced_dir, name)[0] / "science").glob(f"{name}.fit*")))
        head["SETUP"], angle = setup_name(setup_of(raw)), header_slit_pa(raw)
        if angle is None:
            raise ValueError(f"{name}: the header holds no slit angle (OBJANGLE)")
        head["SLITPA"] = angle
    return head


def load_frames(reduced_dir) -> List[Frame]:
    """All frames of a reduction, in time order."""
    reduced_dir, out = Path(reduced_dir), []
    for path in sorted((reduced_dir / "reduced_2d").glob("*_skysub.fits")):
        name = path.name[:-len("_skysub.fits")]
        head, table_path = fits.getheader(path), reduced_dir / "review" / f"{name}_candidates.ecsv"
        head = complete_header(reduced_dir, name, head)
        rows, slit = [], None
        if table_path.exists():
            rows, meta = _read_rows(table_path, fits.getheader(path, "SKYSUB")["NAXIS2"])
            slit = meta.get("slit")
            apply_decisions(rows, read_decisions(decisions_path(reduced_dir, name)), MATCH_TOLERANCE / frame_binning(head)[0])
        out.append(Frame(reduced_dir, name, head, rows, slit))
    if not out:
        raise FileNotFoundError(f"No reduced frames in {reduced_dir}")
    out.sort(key=lambda f: (f.header["DATEOBS"], float(f.header["EXPTIME"])))
    for a, b in zip(out[:-1], out[1:]):
        if a.header["DATEOBS"] == b.header["DATEOBS"]:
            logger.warning(f"{b.name} starts at the same time as {a.name}: a sum or a copy of it, not stacked")
    return [f for i, f in enumerate(out) if i == 0 or f.header["DATEOBS"] != out[i - 1].header["DATEOBS"]]


def _radec(frame) -> Tuple[float, float]:
    return Angle(str(frame.header["FIELDRA"]), "hourangle").deg, Angle(str(frame.header["FIELDDEC"]), "deg").deg


def header_offsets(frame: Frame, reference: Frame) -> Tuple[float, float]:
    """Arcsec the telescope moved (along, across) the slit since ``reference``; along is positive towards higher columns."""
    (ra, dec), (ra0, dec0) = _radec(frame), _radec(reference)
    e, n = ((ra - ra0 + 180) % 360 - 180) * 3600 * np.cos(np.radians(dec0)), (dec - dec0) * 3600
    t = np.radians(reference.header["SLITPA"])
    return float(e * np.sin(t) + n * np.cos(t)), float(e * np.cos(t) - n * np.sin(t))


def _label(target: str) -> str:
    return re.sub(r"[^A-Za-z0-9+_-]+", "", target) or "target"


def make_groups(frames: Sequence[Frame], strip_tolerance: float = DEFAULTS["strip_tolerance"]) -> List[List[Frame]]:
    """Frames of the same strip of sky. Sets ``group`` and, for strips beside others, a note with the distance."""
    groups: List[List[Frame]] = []
    for f in frames:
        for g in groups:
            r = g[0]
            turn = abs((f.header["SLITPA"] - r.header["SLITPA"] + 180) % 360 - 180)
            if (f.header["OBJNAME"], f.header["SETUP"]) == (r.header["OBJNAME"], r.header["SETUP"]) and turn < 1.0 and \
                    abs(header_offsets(f, r)[1]) <= strip_tolerance:
                g.append(f)
                break
        else:
            groups.append([f])
    count: Dict[str, int] = {}
    for g in groups:
        target = _label(str(g[0].header["OBJNAME"]))
        count[target] = count.get(target, 0) + 1
        for f in g:
            f.group = f"{target}_{count[target]}"
    return groups


def _pair_shift(frame: Frame, reference: Frame, guess: float) -> Optional[float]:
    """Shift that lines up strong objects of both frames, near ``guess``; None if there are none in common."""
    bx = frame.binning[0]

    def strong(f):
        use = [r for r in f.rows if _z(r) >= STRONG_Z and not UNFIT & set(r["flags"]) and r["decision"] not in ("not_real", "same")]
        return np.array([r["column"] for r in use]), np.log1p([_z(r) for r in use])
    (x, w), (x0, w0) = strong(frame), strong(reference)
    if x.size == 0 or x0.size == 0:
        return None
    trial = guess + np.arange(-SEARCH, SEARCH + 0.1, 0.5) / bx
    gap = x[None, :, None] + trial[:, None, None] - x0[None, None, :]
    score = (w[None, :, None] * w0[None, None, :] * np.exp(-0.5 * (gap * bx / 2.0) ** 2)).max(axis=2).sum(axis=1) - 0.002 * np.abs(trial - guess) * bx
    best = float(trial[int(np.argmax(score))])
    gap = x[:, None] + best - x0[None]
    i, j = np.nonzero(np.abs(gap) <= SAME_POSITION / bx)
    if i.size == 0 or w[np.unique(i)].sum() < 0.5 * min(w.sum(), w0.sum()):
        return None
    k = int(np.argmax(w[i] * w0[j]))                     # the strongest pair gives the fraction of a column
    return float(x0[j[k]] - x[i[k]])


def _slit_shift(frame: Frame, reference: Frame) -> Optional[float]:
    """Shift from the placements of both slits on the image, if both are secure."""
    from ..quality.slit_identify import SlitSolution
    if not frame.slit or not reference.slit:
        return None
    a, b = SlitSolution(**frame.slit), SlitSolution(**reference.slit)
    if not (a.secure and b.secure):
        return None
    c = 0.5 * (a.col_min + a.col_max)
    ra, dec = a.sky(c)
    e, n, t = (ra - b.ra0) * 3600 * np.cos(np.radians(b.dec0)), (dec - b.dec0) * 3600, np.radians(b.pa)
    return float(b.col_ref + b.direction * (e * np.sin(t) + n * np.cos(t) - b.s_ref) / b.scale - c)


def set_shifts(group: Sequence[Frame], offsets: str = "auto", max_disagreement: float = DEFAULTS["max_disagreement"]) -> None:
    """Fill ``shift``, ``shift_source`` and ``note``. ``offsets``: auto (traces, image, header) or header."""
    ref = group[0]
    scale = KOSMOS_PLATE_SCALE * ref.binning[0]
    ref.shift, ref.header_shift, ref.shift_source = 0.0, 0.0, "first"
    for f in group[1:]:
        f.header_shift = header_offsets(f, ref)[0] / scale
        f.shift, f.shift_source, f.note = f.header_shift, "header", ""
        if offsets == "header":
            continue
        for source, measure in (("trace", lambda: _pair_shift(f, ref, f.header_shift)), ("image", lambda: _slit_shift(f, ref))):
            value = measure()
            if value is not None:
                f.shift, f.shift_source = value, source
                break
        apart = abs(f.shift - f.header_shift) * scale
        if apart > max_disagreement:
            f.note = (f"{f.name}: the {f.shift_source} gives a shift of {f.shift:+.1f} columns, the header {f.header_shift:+.1f} "
                      f"({apart:.1f} arcsec apart). The {f.shift_source} is used; change it in groups.csv if that is wrong")


COLUMNS = ("frame", "group", "shift", "shift_source", "header_shift", "date_obs", "exptime", "note")


def write_groups(path, groups: Sequence[Sequence[Frame]]) -> None:
    """Table of frames; the observer may edit ``group`` (empty: leave the frame out) and ``shift``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS)
        for g in groups:
            for f in g:
                w.writerow([f.name, f.group, f"{f.shift:.1f}", f.shift_source, f"{f.header_shift:.1f}", f.header["DATEOBS"], f.header["EXPTIME"], f.note])


def read_groups(path, frames: Sequence[Frame]) -> List[List[Frame]]:
    """Groups and shifts as edited by the observer. Shifts are made relative to the first frame of each group."""
    by_name, groups = {f.name: f for f in frames}, {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            name, group = r["frame"].strip(), (r["group"] or "").strip()
            if name not in by_name:
                raise ValueError(f"{path}: there is no reduced frame {name}")
            if not group:
                continue
            f = by_name[name]
            f.group, f.shift, f.note = _label(group), float(r["shift"]), r.get("note") or ""
            f.shift_source = r.get("shift_source") or "observer"
            f.header_shift = float(r.get("header_shift") or 0)
            groups.setdefault(f.group, []).append(f)
    for g in groups.values():
        if len({(f.header["SETUP"], frame_binning(f.header)) for f in g}) > 1:
            raise ValueError(f"{path}: group {g[0].group} mixes set-ups")
        g.sort(key=lambda f: f.header["DATEOBS"])
        zero = g[0].shift
        for f in g:
            f.shift -= zero
    return list(groups.values())


# --- stacking --------------------------------------------------------------------------------------------

def column_term(sky: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The part of a sky model that follows single columns (its per-column factor, 002).

    The joint search needs it back in the data: it absorbs part of a faint source. It is the only structure of the model that is narrow
    along the slit and the same in every row.
    """
    lit = np.flatnonzero(np.median(sky, axis=0) > 0)
    out = np.zeros_like(sky)
    if lit.size < 200:
        return out
    part = sky[:, lit]
    level = np.median(part, axis=1)
    ratio = np.median(part[level > 0] / level[level > 0][:, None], axis=0)
    smooth = median_filter(ratio, 151 if lit.size > 900 else 75, mode="nearest")
    out[:, lit] = part * ((ratio - smooth) / ratio)[None]
    return out


def lit_columns(sky: np.ndarray) -> Tuple[int, int]:
    """First and last column that sees the sky."""
    n = sky.shape[0]
    level = np.median(sky[int(0.44 * n):int(0.8 * n)], axis=0)
    lit = np.flatnonzero(level > 0.3 * np.percentile(level, 90))
    return int(lit[0]), int(lit[-1])


def _throughputs(group: Sequence[Frame]) -> None:
    """Exposure times relative to the mean, corrected with the flux of objects extracted in several frames."""
    t = np.array([float(f.header["EXPTIME"]) for f in group])
    ratio, ref = t / t.mean(), int(np.argmax(t))

    def spectra(f):
        out = {}
        for p in (f.folder / "spectra_1d").glob(f"{f.name}_x*.fits"):
            s = Table.read(p)
            if s.meta.get("MEDSNR", 0) >= 3:
                flux = float(np.nanmedian(np.ma.filled(s["flux"].astype(float), np.nan)))       # NaN is read back as masked
                if flux > 0:
                    out[s.meta["TRCX"] + f.shift] = flux
        return out
    known = [spectra(f) for f in group]
    for i, f in enumerate(group):
        pairs = [(flux, known[ref][c]) for x, flux in known[i].items() for c in known[ref] if abs(c - x) <= MATCH_TOLERANCE / f.binning[0]]
        if pairs and i != ref:
            ratio[i] = float(np.clip(np.sum([a for a, _ in pairs]) / np.sum([b for _, b in pairs]), 0.05, 5.0)) * ratio[ref]
    for f, r in zip(group, ratio / ratio.mean()):
        f.throughput = float(r)


def _moved(image: np.ndarray, columns: float, fill) -> np.ndarray:
    k, out = int(round(columns)), np.full_like(image, fill)
    n = image.shape[1]
    if abs(k) < n:
        out[:, max(k, 0):n + min(k, 0)] = image[:, max(-k, 0):n - max(k, 0)]
    return out


def _mean(images, variances, masks, throughputs, weights):
    """Weighted mean in units of an average exposure, its variance, and the mask of pixels without enough data."""
    w = np.array(weights, np.float32)[:, None, None]
    t = np.array(throughputs, np.float32)[:, None, None]
    good = ~np.array(masks)
    d, v = np.array(images), np.array(variances)
    if len(d) > 1:                                      # cosmic rays: compare with the median, or with the lower of two
        scaled = np.where(good, d / t, np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # pixels that no frame has
            level = np.nanmedian(scaled, axis=0) if len(d) > 2 else np.nanmin(scaled, axis=0)
        good &= ~(scaled - level > REJECT * np.sqrt(v) / t + 0.1 * np.abs(np.nan_to_num(level)))
    norm = (good * w * t).sum(axis=0)
    empty = norm < 0.3 * float((w * t).sum())
    norm = np.where(empty, np.inf, norm)
    variance = (good * w ** 2 * v).sum(axis=0) / norm ** 2
    typical = float(np.median(variance[~empty])) if not empty.all() else 1.0          # masked pixels must not divide by zero
    return (good * w * d).sum(axis=0) / norm, np.where(empty, typical, variance), empty


def _positions(group: Sequence[Frame]) -> List[List[Frame]]:
    out: List[List[Frame]] = []
    for f in group:
        for p in out:
            if abs(f.shift - p[0].shift) <= SAME_POSITION / f.binning[0]:
                p.append(f)
                break
        else:
            out.append([f])
    return out


def _search(residual, sky, variance, mask, geometry, tracks, reference, config):
    if not geometry.length > 0:
        return None
    try:
        return joint_search(residual, sky, variance, mask, geometry, bright_tracks=tracks, reference=reference,
                            snr_thresh=config.get("snr_thresh", 5.0), default_drift=config.get("default_drift", 17.0))
    except ValueError as exc:
        logger.warning(f"Search not possible: {exc}")
        return None


def stack_group(group: Sequence[Frame], config: Optional[dict] = None, images_dir=None) -> Stack:
    """Stack the frames of one group on the sky, and search the result. Shifts must be set."""
    config, notes = config or {}, [f.note for f in group if f.note]
    joint_cfg, (bx, by) = config.get("joint") or {}, group[0].binning
    tolerance = MATCH_TOLERANCE / bx
    _throughputs(group)
    data, var, masks, skies, terms, edges = [], [], [], [], [], []
    for f in group:
        d, v, m, s = f.skysub, f.variance, f.mask, f.sky
        c0, c1 = lit_columns(s)
        m |= (v <= 0) | ~np.isfinite(d)
        m[:, :c0] = m[:, c1 + 1:] = True
        for store, item in zip((data, var, masks, skies, terms), (np.nan_to_num(d), v, m, s, column_term(s, m))):
            store.append(item)
        edges.append((c0 + f.shift, c1 + f.shift))
        f.weight = f.throughput / float(np.median(v[~m]))
    if (config.get("coadd2d") or {}).get("weights") == "uniform":
        for f in group:
            f.weight = 1.0
    T, W, S = ([getattr(f, k) for f in group] for k in ("throughput", "weight", "shift"))
    information = np.array(T) * np.array(W)
    for f, share in zip(group, information / information.sum()):
        if share < SMALL_SHARE and len(group) > 1:
            notes.append(f"{f.name} adds little: {100 * share:.0f}% of the information (exposure {f.header['EXPTIME']:.0f} s, relative signal {f.throughput:.2f})")

    def move(images, fill):
        return [_moved(a, k, fill) for a, k in zip(images, S)]
    on_sky = [move(data, 0.0), move(var, 0.0), move(masks, True)]
    sky_stack, variance, mask = _mean(*on_sky, T, W)
    # the same rejection for sky and column term, which are smooth
    whole = [a + b for a, b in zip(on_sky[0], move(terms, 0.0))]
    residual, _, _ = _mean(whole, on_sky[1], on_sky[2], T, W)
    sky, _, _ = _mean(move(skies, 0.0), on_sky[1], on_sky[2], T, W)
    detector, _, _ = _mean(data, var, masks, T, W)

    c = np.sort(np.array(edges), axis=0)
    half = (len(group) - 1) // 2                          # columns seen by at least half of the frames
    lo, hi = int(np.ceil(c[len(group) - 1 - half, 0])), int(np.floor(c[half, 1]))
    n, n_cols = sky_stack.shape
    geometry = SlitGeometry(max(lo, 0), min(hi, n_cols - 1), n, n_cols, bin_x=bx, bin_y=by)

    strong = _strong_rows(group, tolerance)
    bright = [r["track"] for r in strong if _z(r) >= joint_cfg.get("mask_z", 25.0)]
    # The curve of all traces comes from the strongest object, never from a flagged one: a defect is straight
    curve = next((r["track"] for r in strong if _z(r) >= joint_cfg.get("mask_z", 25.0) and not UNFIT & set(r["frame_flags"])), None)
    joint = _search(residual, sky, variance, mask, geometry, bright, curve, joint_cfg)
    rows = build_candidates(SimpleNamespace(traces=[], candidates=[]), joint, n, tolerance)
    for r in strong:
        near = [q for q in rows if abs(q["column"] - r["column"]) <= tolerance]
        if not near:
            r["z_joint"] = np.nan if joint is None else joint.z_at(r["column"])
            rows.append(r)

    positions = _positions(group)
    names = [chr(65 + i) for i in range(len(positions))]
    index = {f.name: i for i, f in enumerate(group)}
    planes, searches, difference = {}, {}, None
    if len(positions) > 1:
        means = {}
        for label, p in zip(names, positions):
            k = [index[f.name] for f in p]
            pick = [[a[i] for i in k] for a in (*on_sky, T, W)]
            planes[label] = _mean(*pick)[0]
            q = _mean([whole[i] for i in k], *pick[1:])
            searches[label] = _search(q[0], sky, q[1], q[2], geometry, bright, curve, joint_cfg)
            means[label] = _mean(*[[a[i] for i in k] for a in (data, var, masks, T, W)]), p[0].shift, float(information[k].sum())
        parts = []
        for label in names:
            (d, v, m), move_by, info = means[label]
            others = [means[q][0] for q in names if q != label]
            d2, v2, m2 = np.mean([o[0] for o in others], axis=0), np.sum([o[1] for o in others], axis=0) / len(others) ** 2, np.any([o[2] for o in others], axis=0)
            parts.append((_moved(d - d2, move_by, 0.0), _moved(v + v2, move_by, 0.0), _moved(m | m2, move_by, True), 1.0, info))
        difference, v, m = _mean(*[list(a) for a in zip(*parts)])
        searches["-".join(names[:2]) if len(names) == 2 else "difference"] = _search(difference, 2 * sky, v, m, geometry, bright, curve, joint_cfg)
    else:
        notes.append("All frames have one position: defects of the detector are not separated from sources")
    settings = config.get("evidence") or {}
    checked = settings.get("enabled", True)
    defects = _defects(group, positions, settings.get("defect_depth", 0.03), geometry) if checked else None
    stack = Stack(f"stack_{group[0].group}", list(group), {a: [f.name for f in p] for a, p in zip(names, positions)}, sky_stack, variance, mask,
                  sky, detector, planes, difference, rows, notes)
    if images_dir is not None:
        from .image_candidates import image_step
        h = group[0].header
        stack.slit = image_step(stack.name, h["FIELDRA"], h["FIELDDEC"], rows, curve, residual, sky, variance, mask,
                                defects, config, images_dir, h["SLITPA"], (bx, by))
    middle = [n_cols / 2 + p[0].shift for p in positions]                 # where the amplifiers meet, per position
    for r in rows:
        r["position_z"] = {k: float(j.z_at(r["column"])) if j is not None else np.nan for k, j in searches.items()}
        r["frame_marks"] = _marks(group, r["column"], tolerance)
        r["amplifier_joint"] = min(middle, key=lambda m: abs(m - r["column"]))
    if checked:
        add_evidence(rows, defects, dict(dict(defect_distance=8.0, defect_share=0.5, overlap_share=0.3), **settings), bx)
    return stack


def _strong_rows(group, tolerance) -> List[dict]:
    """Objects extracted in single frames, in columns of the stack, strongest first."""
    rows = []
    for f in group:
        for r in f.rows:
            if not r["extracted"] or r["decision"] in ("not_real", "same"):
                continue
            column = r["column"] + f.shift
            near = [q for q in rows if abs(q["column"] - column) <= tolerance]
            if near:
                near[0]["n_frames"] += 1
                if _z(r) <= _z(near[0]):
                    continue
                rows.remove(near[0])
            rows.append(dict(column=column, found_by="frames", status="CANDIDATE", z_loop=_z(r), z_joint=np.nan, fwhm=r["fwhm"], n_negative=-1,
                             flags=[], frame_flags=r["flags"], track=r["track"] + f.shift, trace=None, extracted=False,
                             decision="", note="", n_frames=near[0]["n_frames"] if near else 1))
    return sorted(rows, key=lambda r: -_z(r))


def _marks(group, column, tolerance) -> str:
    """Marks of the single frames at a column of the stack, e.g. ``0052 real, 0058 unsure``."""
    out = []
    for f in group:
        near = [r for r in f.rows if r["decision"] and abs(r["column"] + f.shift - column) <= tolerance]
        if near:
            r = min(near, key=lambda r: abs(r["column"] + f.shift - column))
            out.append(f"{f.name.split('.')[-1]} {r['decision'].replace('_', ' ')}")
    return ", ".join(out)


def conflict(decision: str, marks: str) -> str:
    """The opposite mark, if a single frame has one."""
    words = [m.strip().split(" ", 1)[1] for m in str(marks or "").split(",") if " " in m.strip()]
    other = dict(real="not real", not_real="real").get(decision, "")
    return other if other in words else ""


def _defects(group, positions, depth, geometry):
    """Defective columns where they fall in the stack, for every telescope position."""
    path = group[0].folder / "calibrations" / "flat_response.fits"
    if not path.exists():
        return None
    response = fits.getdata(path).astype(float)
    c0, c1 = lit_columns(group[0].sky)
    found = flat_defects(response, response == 1.0, SlitGeometry(c0, c1, *response.shape, bin_x=geometry.bin_x, bin_y=geometry.bin_y), depth=depth)
    return None if found is None else sorted({(c + p[0].shift, d) for p in positions for c, d in found})


# --- products --------------------------------------------------------------------------------------------

def write_stack(stack: Stack, out_dir) -> Path:
    """Write the stack like a reduced frame into ``out_dir``, with the decisions already made about it."""
    out_dir, first = Path(out_dir), stack.frames[0].header
    for sub in ("reduced_2d", "review", "spectra_1d", "diagnostic_plots"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    rows, bx = stack.candidates, stack.frames[0].binning[0]
    marks = decisions_path(out_dir, stack.name)
    when = _date_of(marks) if marks.exists() else ""
    if when and when != str(first["DATEOBS"]):             # columns count from the first frame of the group
        marks.replace(marks.with_suffix(".csv.old"))
        logger.warning(f"{stack.name}: the group starts with another frame now, so its earlier marks are set aside in {marks.name}.old")
    unmatched = apply_decisions(rows, read_decisions(decisions_path(out_dir, stack.name)), MATCH_TOLERANCE / bx)
    from .image_candidates import add_targets
    for d in add_targets(rows, unmatched, *stack.sky_stack.shape, bin_x=bx):
        logger.warning(f"{stack.name}: the decision about column {d['column']:.0f} matches no candidate and is ignored")
    check_same(rows, MATCH_TOLERANCE / bx)
    for r in rows:
        r["position_text"] = ", ".join(f"{k} {v:.1f}" if np.isfinite(v) else f"{k} not searched" for k, v in (r.get("position_z") or {}).items())
    head = fits.Header({k: first[k] for k in ("OBJNAME", "SETUP", "SLITPA", "BINX", "BINY", "FIELDRA", "FIELDDEC", "DATEOBS", "GAIN", "RDNOISE", "ORDER2") if k in first})
    head["EXPTIME"] = (sum(float(f.header["EXPTIME"]) for f in stack.frames), "sum of all frames")
    head["PIPEVER"] = __version__
    head["STACKN"] = len(stack.frames)
    head["STACKFR"] = ",".join(f.name for f in stack.frames)
    head["SHIFTS"] = ",".join(f"{f.shift:.1f}" for f in stack.frames)
    head["SHIFTSRC"] = ",".join(f.shift_source for f in stack.frames)
    head["WEIGHTS"] = ",".join(f"{f.weight / sum(g.weight for g in stack.frames):.3f}" for f in stack.frames)
    head["SIGNALS"] = ",".join(f"{f.throughput:.3f}" for f in stack.frames)
    head["POSITION"] = "; ".join(f"{k}: {', '.join(v)}" for k, v in stack.positions.items())
    head["REVSTAT"] = review_state(rows)
    hdus = [fits.PrimaryHDU(header=head)]
    planes = dict(SKYSUB=stack.sky_stack, VARIANCE=stack.variance, SKY=stack.sky, DETECTOR=stack.detector_stack,
                  **{f"POS_{k}": v for k, v in stack.position_stacks.items()})
    if stack.difference is not None:
        planes["DIFF"] = stack.difference
    hdus += [fits.ImageHDU(np.asarray(v, "f4"), name=k) for k, v in planes.items()] + [fits.ImageHDU(stack.mask.astype("u1"), name="MASK")]
    fits.HDUList(hdus).writeto(out_dir / "reduced_2d" / f"{stack.name}_skysub.fits", overwrite=True)
    meta = dict(notes=stack.notes, **(dict(binx=bx) if bx != 1 else {}))
    if stack.slit is not None:
        meta["slit"] = {k: v.item() if hasattr(v, "item") else v for k, v in vars(stack.slit).items()}
    path = out_dir / "review" / f"{stack.name}_candidates.ecsv"
    _write_rows(path, [dict(r, decision="", note="") for r in rows], meta)          # marks count again once they are applied
    for f in (out_dir / "spectra_1d").glob(f"{stack.name}_x*.fits"):
        logger.info(f"Removing {f.name}: from an earlier stack; apply writes it again")
        f.unlink()
    return path


# --- spectra ---------------------------------------------------------------------------------------------

def force_rows(rows: List[dict], places: Sequence[dict], tolerance: float = MATCH_TOLERANCE) -> None:
    """Objects marked on a stack, for the extraction from one frame: a secure detection keeps its own trace, anything weaker is
    replaced by the place and track of the stack."""
    for p in places:
        near = [r for r in rows if abs(r["column"] - p["column"]) <= tolerance]
        secure = [r for r in near if r["status"] == "CONFIRMED" and _z(r) >= STRONG_Z]
        if secure:
            min(secure, key=lambda r: abs(r["column"] - p["column"]))["decision"] = "real"
            continue
        for r in near:
            rows.remove(r)
        rows.append(dict(column=float(p["column"]), found_by="stack", status="CANDIDATE", z_loop=np.nan, z_joint=np.nan, fwhm=float(p["fwhm"]),
                         n_negative=-1, flags=[], track=np.asarray(p["track"], float), trace=None, extracted=False, decision="real", note=""))


def _reduce_one(job):
    raw, out, config, name, places = job
    from ..pipeline import PipelineRunner
    result = PipelineRunner(raw, out, config=config, science=[name], places={name: places}).run()[0]
    return name, [(o.meta["TRCX"], o.table) for o in result.spectra]


def _tables(jobs, processes: int):
    if processes > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(min(processes, len(jobs)), mp_context=get_context("spawn")) as pool:
            return dict(pool.map(_reduce_one, jobs))
    return dict(map(_reduce_one, jobs))


def _measured(row, residual, variance, mask, others, bx) -> dict:
    """Column and width of an object, measured on the stack; the listed values if the fit fails or a neighbour is close."""
    from .image_candidates import fit_group
    listed = dict(column=row["column"], track=row["track"], fwhm=max(float(row["fwhm"]), 5.0 / bx))
    if any(abs(c - row["column"]) < 20 / bx for c in others):
        return listed
    try:
        part = fit_group(residual, variance, mask, row["track"], [row["column"]], max_shift=3.0, bin_x=bx)[0]
    except ValueError:
        return listed
    if part["amplitude"] < 5 * part["amplitude_err"]:
        return listed
    return dict(column=row["column"] + part["offset"], track=row["track"] + part["offset"], fwhm=float(2.355 * part["description"][1]))


def extract_stack(stacks_dir, name: str, *, processes: int = 1) -> List[Path]:
    """Extract every object marked real on a stack from each of its frames, and combine the spectra. Returns the files written."""
    import copy

    from ..io.organize import last_run
    from .image_candidates import add_targets
    from ..quality.spectrum_plots import plot_spectra, use_project_style
    stacks_dir = Path(stacks_dir)
    head = fits.getheader(stacks_dir / "reduced_2d" / f"{name}_skysub.fits")
    path = stacks_dir / "review" / f"{name}_candidates.ecsv"
    shape = [fits.getheader(stacks_dir / "reduced_2d" / f"{name}_skysub.fits", "SKYSUB")[k] for k in ("NAXIS2", "NAXIS1")]
    bx = frame_binning(head)[0]
    tolerance, (rows, meta) = MATCH_TOLERANCE / bx, _read_rows(path, shape[0])
    add_targets(rows, apply_decisions(rows, read_decisions(decisions_path(stacks_dir, name)), tolerance), *shape, bin_x=bx)
    check_same(rows, tolerance)
    real, state = [r for r in rows if r["decision"] == "real"], review_state(rows)
    names, shifts = head["STACKFR"].split(","), [float(s) for s in head["SHIFTS"].split(",")]
    written = []
    for r in rows:
        clash = conflict(r["decision"], r.get("frame_marks", ""))
        if clash:
            logger.warning(f"{name}: column {r['column']:.0f} is {r['decision'].replace('_', ' ')} on the stack, but {clash} on a single frame; the stack counts")
    for f in (stacks_dir / "spectra_1d").glob(f"{name}_x*.fits"):
        f.unlink()
    if real:
        jobs = []
        with fits.open(stacks_dir / "reduced_2d" / f"{name}_skysub.fits") as h:
            deep = [h[k].data.astype(float) for k in ("SKYSUB", "VARIANCE")] + [h["MASK"].data > 0]
        for r in real:
            r["place"] = _measured(r, *deep, [q["column"] for q in real if q is not r], bx)
        for frame, shift in zip(names, shifts):
            raw, config = last_run(stacks_dir.parent, frame)
            config = copy.deepcopy(config)
            config.setdefault("review", {})["enabled"] = False
            config.setdefault("image_candidates", {})["enabled"] = False
            places = [dict(column=p["column"] - shift, track=p["track"] - shift, fwhm=p["fwhm"]) for p in (r["place"] for r in real)]
            jobs.append((raw, stacks_dir / "frames", config, frame, places))
        got, objects = _tables(jobs, processes), []
        for r in real:
            parts, used = [], []
            for frame, shift, signal in zip(names, shifts, head["SIGNALS"].split(",")):
                near = [(abs(x - (r["column"] - shift)), t) for x, t in got[frame] if abs(x - (r["column"] - shift)) <= tolerance]
                if near:
                    t = min(near, key=lambda p: p[0])[1]
                    ok = np.asarray(t["good"], bool)
                    k = float(signal)                              # to the signal of an average exposure
                    parts.append((np.asarray(t["wavelength"], float), np.where(ok, t["flux"], np.nan) / k, np.where(ok, t["error"], np.nan) / k))
                    used.append(frame)
            if not parts:
                logger.warning(f"{name}: column {r['column']:.0f} could not be extracted from any frame")
                continue
            objects.append(_combined(r, parts, used, names, head, name, state))
        for t in objects:
            out = stacks_dir / "spectra_1d" / f"{name}_x{t.meta['TRCX']:04.0f}.fits"
            t.write(out, overwrite=True)
            written.append(out)
        if objects:
            use_project_style()
            plot = stacks_dir / "diagnostic_plots" / f"{name}_spectra.png"
            plot_spectra([SimpleNamespace(table=t) for t in objects], plot, name)
            written.append(plot)
    done = [float(fits.getval(f, "TRCX", ext=1)) for f in written if f.suffix == ".fits"]
    for r in rows:
        r["extracted"] = any(abs(r["column"] - d) < 0.1 for d in done)
    _write_rows(path, rows, meta)
    with fits.open(stacks_dir / "reduced_2d" / f"{name}_skysub.fits", mode="update") as h:
        h[0].header["REVSTAT"] = state
    return written


def _combined(row, parts, used, names, head, name, state) -> Table:
    grid = np.sort(parts[0][0])
    flux, err, _ = coadd(grid, parts, scale=False, weights="constant")
    n = np.sum([np.isfinite(np.interp(grid, np.sort(w), f[np.argsort(w)], left=np.nan, right=np.nan)) for w, f, _ in parts], axis=0)
    t = Table(dict(wavelength=grid, flux=flux, error=err, n_frames=n.astype(int), good=np.isfinite(flux) & np.isfinite(err)))
    t["wavelength"].unit = "Angstrom"
    with np.errstate(invalid="ignore"):
        snr = float(np.nanmedian(flux / err))
    t.meta.update({k: head[k] for k in ("OBJNAME", "SETUP", "BINX", "BINY", "SLITPA", "FIELDRA", "FIELDDEC", "DATEOBS", "ORDER2") if k in head})
    t.meta.update(TRCX=round(row["column"], 1), MEDSNR=round(snr, 2), WAVEMIN=round(float(grid[0]), 1), WAVEMAX=round(float(grid[-1]), 1),
                  STACK=name, PIPEVER=__version__, STACKFR=",".join(used), SHIFTS=head["SHIFTS"], ALLFRAME=",".join(names), REVSTAT=state, REVIEW="real",
                  FLUXCAL=False, AIRVAC="air", EXPTIME=head["EXPTIME"])
    if row.get("target"):
        t.meta["TARGET"] = row["target"]
    return t


def run_stack(reduced_dir, *, groups_file=None, config: Optional[dict] = None, only: Optional[str] = None) -> List[Stack]:
    """Group, stack and search all frames of a reduction; write products and review pages into ``reduced_dir/stacks``."""
    from ..quality.review_page import review_frame, write_index
    reduced_dir = Path(reduced_dir)
    out, frames = reduced_dir / "stacks", load_frames(reduced_dir)
    if config is None:
        from ..io.organize import last_run
        config = last_run(reduced_dir, frames[0].name)[1]
    cfg = dict(DEFAULTS, **(config.get("coadd2d") or {}))
    if groups_file is not None:
        groups = read_groups(groups_file, frames)
    else:
        groups = make_groups(frames, cfg["strip_tolerance"])
        for g in groups:
            set_shifts(g, cfg["offsets"], cfg["max_disagreement"])
    out.mkdir(exist_ok=True)
    write_groups(out / "groups.csv", groups)
    images = reduced_dir / "images"
    if images.is_dir() and not (out / "images").exists():
        (out / "images").symlink_to(images.resolve())
    done = []
    for g in groups:
        others = {q[0].group: header_offsets(q[0], g[0])[1] for q in groups if q is not g and q[0].header["OBJNAME"] == g[0].header["OBJNAME"]
                  and q[0].header["SETUP"] == g[0].header["SETUP"]}
        if len(g) < 2:
            logger.info(f"{g[0].name}: no other frame of this strip, not stacked")
            continue
        if only is not None and g[0].group != only:
            continue
        logger.info(f"--- {g[0].group}: " + ", ".join(f"{f.name} ({f.shift:+.1f} columns, {f.shift_source})" for f in g))
        stack = stack_group(g, config, images_dir=out / "images")
        stack.notes += [f"Frames of {k} lie {abs(v):.1f} arcsec away across the slit: they show another strip of the sky and are not in this stack"
                        for k, v in others.items() if abs(v) > cfg["strip_tolerance"]]
        for note in stack.notes:
            logger.warning(f"{stack.name}: {note}")
        write_stack(stack, out)
        review_frame(out, stack.name, config)
        done.append(stack)
    if done:
        write_index(out)
    return done
