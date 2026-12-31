"""Evidence against a candidate, for the observer's decision (004 US2, US3).

Flags describe; they never change significance, order or extraction, and never remove a candidate.
"""

import warnings
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import median_filter

BLOCK = 512       # rows
WIDTH = 31        # columns; structure broader than this is not a defect
JOINT_REACH = 8   # columns either side of the joint between the two amplifiers


def flat_defects(response: np.ndarray, saturated: np.ndarray, geometry, *, depth: float) -> Optional[List[Tuple[int, float]]]:
    """(column, depth) of narrow dips in the flat response, or None if too much of the flat is saturated to tell.

    A defect is a dip deeper than ``depth`` in at least half of the usable blocks of rows.
    """
    c0, c1 = geometry.col_min, geometry.col_max + 1
    dips, block, width = [], geometry.rows(BLOCK), geometry.odd_px(WIDTH)
    for i in range(0, response.shape[0] - block + 1, block):
        good_rows = saturated[i:i + block, c0:c1].mean(axis=1) < 0.001
        if good_rows.sum() < block // 4:
            continue
        level = np.median(response[i:i + block, c0:c1][good_rows], axis=0)
        dips.append(1 - level / median_filter(level, width, mode="nearest"))
    if len(dips) < 2:
        return None
    dips = np.array(dips)
    bad, size, out = np.mean(dips > depth, axis=0) >= 0.5, np.median(dips, axis=0), []
    for col in np.flatnonzero(bad):
        if out and col - out[-1][-1] == 1:
            out[-1].append(col)
        else:
            out.append([col])
    return [(int(c0 + max(run, key=lambda c: size[c])), float(size[run].max())) for run in out]


def _strength(a: dict, b: dict) -> Tuple[float, float]:
    if np.isfinite(a["z_joint"]) and np.isfinite(b["z_joint"]):
        return a["z_joint"], b["z_joint"]
    if not np.isfinite([a["z_loop"], a["z_joint"]]).any() or not np.isfinite([b["z_loop"], b["z_joint"]]).any():
        return tuple(float(np.nanmax([0.0, r["z_loop"], r["z_joint"], r.get("z_image", np.nan)])) for r in (a, b))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmax([a["z_loop"], a["z_joint"]]), np.nanmax([b["z_loop"], b["z_joint"]])


def add_stars(rows: List[dict], east, north, stars, field, radius: float) -> None:
    """Add ``bright_star`` to rows within ``radius`` arcsec of a saturated star, in place. Replaces an earlier check.

    ``stars`` is None if there was no image or no secure slit match: then "star" is noted as not checked.
    """
    cy, cx = (np.array(field.cube.shape[1:]) - 1) / 2 if stars is not None else (0, 0)
    for i, r in enumerate(rows):
        flags = [f for f in str(r["flags"] or "").split(",") if f and f != "bright_star"]
        missing = [f for f in str(r.get("not_checked") or "").split(",") if f and f != "star"]
        r.update(star_distance=np.nan, star_pixels=0)
        if stars is None:
            missing.append("star")
        elif stars:
            d = [np.hypot((cx - s.x) * field.pixscale - east[i], (s.y - cy) * field.pixscale - north[i]) for s in stars]
            k = int(np.argmin(d))
            if d[k] <= radius:
                r.update(star_distance=float(d[k]), star_pixels=int(stars[k].n_flat))
                flags.append("bright_star")
        r.update(flags=",".join(flags), not_checked=",".join(missing))


def add_evidence(rows: List[dict], defects: Optional[List[Tuple[int, float]]], config: dict, bin_x: int = 1) -> None:
    """Add flags and their numbers to the candidate rows in place."""
    for r in rows:
        if abs(r["column"] - r.get("amplifier_joint", -np.inf)) <= JOINT_REACH / bin_x:
            r["flags"] = r["flags"] + ["amplifier_joint"]
        r.update(defect_col=np.nan, defect_depth=np.nan, overlap_with=np.nan, overlap_share=np.nan,
                 not_checked=["defect"] if defects is None else [])
        near = [(float(np.mean(np.abs(r["track"] - c) <= config["defect_distance"] / bin_x)), d, c) for c, d in defects or ()]
        near = [n for n in near if n[0] >= config["defect_share"]]
        if near:
            _, r["defect_depth"], r["defect_col"] = max(near, key=lambda n: n[1])
            r["flags"] = r["flags"] + ["defective_column"]
    for i, a in enumerate(rows):
        shares = []
        for j, b in enumerate(rows):
            if i == j:
                continue
            za, zb = _strength(a, b)
            if za < zb or (za == zb and i > j):
                close = np.abs(a["track"] - b["track"]) < 0.5 * (a["fwhm"] + b["fwhm"])
                shares.append((float(np.mean(close)), b["column"]))
        if shares and max(shares)[0] >= config["overlap_share"]:
            a["overlap_share"], a["overlap_with"] = max(shares)
            a["flags"] = a["flags"] + ["shares_light"]
