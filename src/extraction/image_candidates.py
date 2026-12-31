"""Candidates predicted from a sky image, and joint extraction of close pairs (007).

A faint object a few arcsec from a brighter one shows no peak of its own, so neither search lists it. The image tells how many
objects lie on the slit and how far apart they are; the spectrum then decides how much light each one has.
"""

import logging
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks

from ..models import SpatialProfile, Trace
from .deblend import extract_joint, fit_blend, stacked_profile

logger = logging.getLogger(__name__)

DEFAULTS = dict(enabled=True, min_expected_z=3.0, max_shift=15.0, companion_share=0.25, star_radius=11.0)
BAND_WEIGHT = dict(g=2.0, r=1.0, i=0.8, z=0.6)      # roughly equal noise per band
GROUP = 40.0          # px; objects closer than this are fitted together
LEANS = (4.0, 8.0, 12.0, 16.0)      # px end to end, tried besides the track of the neighbour


@dataclass
class ImageObject:
    column: float
    strength: float      # peak of the light along the slit over its scatter


def image_objects(field, solution, columns: np.ndarray, bin_x: int = 1) -> List[ImageObject]:
    """Separate peaks of the image light along the slit."""
    from ..quality.slit_identify import image_slit_profiles
    light = np.zeros(columns.size)
    for plane, band in zip(field.cube, field.bands):
        smooth = gaussian_filter(plane - np.median(plane), 1.5)
        s, p = image_slit_profiles(smooth, field.pixscale, solution.pa, np.array([solution.offset]))
        along = solution.s_ref + solution.direction * (columns - solution.col_ref) * solution.scale
        light += BAND_WEIGHT.get(band, 1.0) * np.interp(along, s, p[0])
    scatter = max(1.4826 * np.median(np.abs(light - np.median(light))), 1e-12)
    peaks, _ = find_peaks(light, prominence=4 * scatter, distance=6 // bin_x)
    return [ImageObject(float(columns[k]), float(light[k] / scatter)) for k in peaks]


def _z(row) -> float:
    z = [v for v in (row["z_loop"], row["z_joint"]) if np.isfinite(v)]
    return max(z) if z else 0.0


def anchor(objects: Sequence[ImageObject], rows: Sequence[dict], defects, max_shift: float, tolerance: float = 6.0, bin_x: int = 1) -> float:
    """Columns to add to the predicted positions so that they agree with the candidates found in the spectrum.

    The shift that explains most light is taken; candidates on defective columns do not count, and with none left it is 0.
    """
    use = [r for r in rows if _z(r) >= 5 and all(abs(r["column"] - c) > 8 / bin_x for c, _ in defects or ())]
    if not use or not objects:
        return 0.0
    found, z = np.array([r["column"] for r in use]), np.array([_z(r) for r in use])
    x, w = np.array([o.column for o in objects]), np.log1p([o.strength for o in objects])

    def gain(d):
        gap = np.abs(x[:, None] + d - found[None, :])
        return (w[:, None] * np.log1p(z)[None, :] * np.exp(-0.5 * (gap / (tolerance / 2)) ** 2)).max(axis=1).sum() - 0.02 * bin_x * abs(d)
    trial = np.arange(-max_shift, max_shift + 0.1, 0.5) / bin_x
    return float(trial[int(np.argmax([gain(d) for d in trial]))])


def fit_group(residual, variance, mask, track, columns: Sequence[float], *, max_shift: float = 6.0, bin_x: int = 1) -> List[Dict]:
    """Fit all objects at ``columns`` (mid-frame) along one track shape; components as for ``extract_joint``."""
    n = residual.shape[0]
    mid = track[n // 2]
    lo, hi = min(columns) - mid - GROUP / bin_x, max(columns) - mid + GROUP / bin_x
    lo, hi = max(lo, 1 - track.min()), min(hi, residual.shape[1] - 3 - track.max())
    offsets, rows = np.arange(np.ceil(lo), np.floor(hi) + 1), np.arange(n // 14, n - n // 20)
    profile, error = stacked_profile(residual, variance, mask, track, offsets, rows)
    error = np.maximum(error, 1.4826 * np.median(np.abs(np.diff(profile))) / np.sqrt(2))
    return fit_blend(offsets, profile, error, [c - mid for c in columns], extended=-1, max_shift=max_shift / bin_x, bin_x=bin_x)


def _on_star(obj: ImageObject, field, solution, radius: float) -> bool:
    """Peaks in the glare of a saturated star are not objects; the star itself is found by the searches."""
    from ..quality.bright_stars import find_bright_stars
    if not hasattr(field, "_stars"):
        field._stars = find_bright_stars(field.cube, field.bands)
    cy, cx = (np.array(field.cube.shape[1:]) - 1) / 2
    e, n = solution.offsets(obj.column)
    return any(np.hypot((cx - s.x) * field.pixscale - e, (s.y - cy) * field.pixscale - n) <= radius for s in field._stars)


def _best_track(residual, variance, mask, own, columns, shifts=(0.0,), max_shift: float = 6.0, bin_x: int = 1) -> Tuple[np.ndarray, List[Dict]]:
    """Track shape (the neighbour's own, or a straight lean) that collects most light, and the fit along it.

    ``shifts`` : common offsets of all start positions to try. The position a search gives for a blend lies between its members,
    but the image fixes their distance.
    """
    n, best = residual.shape[0], None
    u = np.linspace(-0.5, 0.5, n)
    for track in [own] + [own[n // 2] + lean / bin_x * u for lean in LEANS]:
        for d in shifts:
            parts = fit_group(residual, variance, mask, track, [c + d / bin_x for c in columns], max_shift=max_shift, bin_x=bin_x)
            score = sum(p["amplitude"] * abs(p["amplitude"]) / max(p["amplitude_err"], 1e-9) ** 2 for p in parts)
            if best is None or score > best[0]:
                best = score, track, parts
    return best[1], best[2]


def add_image_candidates(rows: List[dict], field, solution, residual, variance, mask, defects, config: Optional[dict] = None,
                         bin_x: int = 1):
    """Mark rows the image shows too, and append objects only the image shows. Returns the solution moved onto the candidates.

    All lengths here and in the settings are detector pixels; ``bin_x`` converts them to columns of the frame.
    """
    tolerance, group = 6.0 / bin_x, GROUP / bin_x
    cfg = dict(DEFAULTS, **(config or {}))
    columns = np.arange(solution.col_min, solution.col_max + 1, dtype=float)
    objects = image_objects(field, solution, columns, bin_x)
    shift = anchor(objects, rows, defects, cfg["max_shift"], tolerance, bin_x)
    solution = replace(solution, col_ref=solution.col_ref + shift)
    objects = [ImageObject(o.column + shift, o.strength) for o in sorted(objects, key=lambda o: -o.strength)]
    free, seen, matched = list(rows), [], []
    for o in objects:
        near = [r for r in free if abs(r["column"] - o.column) <= tolerance]
        if near:
            r = min(near, key=lambda r: abs(r["column"] - o.column))
            free.remove(r)
            r["flags"] = r["flags"] + ["in_image"]
            matched.append((o, r))
        else:
            seen.append(o)
    clean = [(o, r) for o, r in matched if all(abs(r["column"] - c) > 8 / bin_x for c, _ in defects or ())]
    per_strength = float(np.median([_z(r) / o.strength for o, r in clean])) if clean else cfg["min_expected_z"] / 20.0
    lean, n, strength = 8.0 / bin_x, residual.shape[0], {id(r): o.strength for o, r in matched}
    predicted = {id(r): o.column for o, r in matched}
    for o in seen:
        expected = per_strength * o.strength
        beside = max((strength[id(r)] for r in rows if id(r) in strength and abs(r["column"] - o.column) <= group), default=np.inf)
        # A companion of a detected object is listed whatever its expected z: a blend is what the searches cannot show
        if (expected < cfg["min_expected_z"] and o.strength < cfg["companion_share"] * beside) or _on_star(o, field, solution, cfg["star_radius"]):
            continue
        close = [r for r in rows if abs(r["column"] - o.column) <= group and "in_image" in r["flags"]]
        host = min(close, key=lambda r: abs(r["column"] - o.column)) if close else None
        own = host["track"] if host else o.column + lean * np.linspace(-0.5, 0.5, n)
        start = [o.column] + [predicted[id(r)] for r in close]
        track, parts = _best_track(residual, variance, mask, own, start, (-6.0, -3.0, 0.0, 3.0, 6.0), 4.0, bin_x) if close else \
            _best_track(residual, variance, mask, own, start, bin_x=bin_x)
        new, mid = parts[0], track[n // 2]
        column = float(mid + new["offset"])
        taken = [r for r in rows if abs(r["column"] - column) < tolerance]
        if taken:                                   # the fit ended on an object that is listed already
            column = o.column
            if any(abs(r["column"] - column) < tolerance for r in rows):
                continue
        z = float(new["amplitude"] / new["amplitude_err"]) if new["amplitude_err"] > 0 else 0.0
        rows.append(dict(column=column, found_by="image", status="CANDIDATE", z_loop=np.nan, z_joint=np.nan, z_image=0.0 if taken else z,
                         fwhm=float(2.355 * new["description"][1]), n_negative=-1, flags=["in_image"] + (["blended"] if host else []),
                         track=track - mid + column, trace=None, extracted=False, decision="", note=""))
        predicted[id(rows[-1])], strength[id(rows[-1])] = column, o.strength
        logger.info(f"  the image shows an object at column {column:.0f}" + (f", {abs(column - host['column']):.0f} px from column "
                    f"{host['column']:.0f}" if host else "") + f": z={z:.1f}, expected about {expected:.0f}")
    return solution


def image_step(name: str, ra: str, dec: str, rows, track, residual, sky, variance, mask, defects, config: dict, images_dir, slit_pa, binning=(1, 1)):
    """Place the slit on the image and add the objects it shows. ``track``: the brightest object. Returns the placement or None; never raises
    for a missing or unusable image."""
    from ..quality.field_image import load_field_image
    from ..quality.slit_identify import place_slit
    cfg = dict(DEFAULTS, **(config.get("image_candidates") or {}))
    if not cfg["enabled"]:
        return None
    try:
        field = load_field_image(config.get("identify") or {}, dict(FIELDRA=ra, FIELDDEC=dec), images_dir)
        if field is None:
            return None
        slit = place_slit(residual, mask.astype(float), sky, track, field, slit_pa, name, binning)
        if not (slit.secure or slit.from_header):
            return None
        return add_image_candidates(rows, field, slit, residual, variance, mask, defects, cfg, binning[0])
    except (OSError, ValueError) as exc:
        logger.warning(f"{name}: no candidates from the image ({exc})")
        return None


def add_targets(rows: List[dict], unmatched: List[dict], n_rows: int, n_cols: int, bin_x: int = 1) -> List[dict]:
    """Rows for places clicked on the image. Returns the decisions that still match nothing."""
    left = []
    for d in unmatched:
        if not d.get("target") or not 0 < d["column"] < n_cols - 1:
            left.append(d)
            continue
        near = min(rows, key=lambda r: abs(r["column"] - d["column"]), default=None)
        shape = near["track"] - near["track"][n_rows // 2] if near is not None and abs(near["column"] - d["column"]) <= GROUP / bin_x else \
            8.0 / bin_x * np.linspace(-0.5, 0.5, n_rows)
        rows.append(dict(column=float(d["column"]), found_by="click", status="CANDIDATE", z_loop=np.nan, z_joint=np.nan, fwhm=6.0 / bin_x,
                         n_negative=-1, flags=[], track=shape + d["column"], trace=None, extracted=False, decision=d["decision"],
                         note=d["note"], target=d["target"]))
    return left


def joint_groups(rows: Sequence[dict], reach: float) -> List[List[dict]]:
    """Groups to extract together: two or more extracted objects that the image shows (or were clicked), closer than ``reach`` px."""
    keep = [r for r in rows if r["decision"] not in ("not_real", "same") and (
        r["extracted"] or r["found_by"] in ("image", "click", "stack") or "in_image" in r["flags"])]
    keep.sort(key=lambda r: r["column"])
    groups, run = [], []
    for r in keep:
        if run and r["column"] - run[-1]["column"] >= reach:
            groups.append(run)
            run = []
        run.append(r)
    groups.append(run)
    return [g for g in groups if sum(bool(r["extracted"]) and (r["found_by"] in ("image", "click", "stack") or "in_image" in r["flags"]) for r in g) > 1]


def extract_groups(rows, residual, variance, mask, reach: float, bin_x: int = 1) -> Dict[int, dict]:
    """``id(row)`` -> flux, error, trace, profile for every extracted member of a close group."""
    out = {}
    for group in joint_groups(rows, reach):
        lead = max(group, key=_z)
        track, parts = _best_track(residual, variance, mask, lead["track"], [r["column"] for r in group], bin_x=bin_x)
        order = np.argsort([p["offset"] for p in parts])
        if np.min(np.diff(np.array([p["offset"] for p in parts])[order])) < 5 / bin_x:       # fit merged two objects: keep the listed columns
            parts = fit_group(residual, variance, mask, track, [r["column"] for r in group], max_shift=1.0, bin_x=bin_x)
        flux, err = extract_joint(residual, variance, mask, track, parts, pad=15.0 / bin_x)
        for r, p, f, e in zip(group, parts, flux, err):
            if not r["extracted"]:
                continue
            out[id(r)] = dict(flux=f, error=e, track=track + p["offset"], amplitude=p["amplitude"], amplitude_err=p["amplitude_err"],
                              fwhm=2.355 * p["description"][1], profile=p["profile"],
                              others=",".join(f"{track[track.size // 2] + q['offset']:.0f}" for q in parts if q is not p))
    return out


def group_trace(trace: Trace, part: dict) -> Trace:
    """Move ``trace`` onto the joint fit."""
    trace.spatial_positions = part["track"]
    trace.spatial_profile = SpatialProfile("gaussian", 0.0, part["fwhm"], max(part["amplitude"], 1e-6), part["profile"], 1.0)
    trace.fwhm = part["fwhm"]
    return trace
