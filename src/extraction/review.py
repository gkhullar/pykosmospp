"""Candidate list for human review: everything either search found, and the decisions made about it (003)."""

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from astropy.table import Table

from ..models import SpatialProfile, Trace
from .deblend import moffat_or_gauss
from .joint_search import JointResult, joint_search
from .tracefit import _legendre_fit

logger = logging.getLogger(__name__)

DECISIONS = ("real", "not_real", "same", "unsure")     # same: the light of another candidate
MATCH_TOLERANCE = 6.0      # detector px; candidates, traces and decisions closer than this are the same object


def run_joint_search(frame, mask, geometry, fo, config: Dict) -> Optional[JointResult]:
    """Joint search on a calibrated frame, using the sky model and traces of ``find_objects_single``."""
    cfg = config.get("joint") or {}
    if not cfg.get("enabled", False):
        return None
    sky = fo.sky.model if fo.sky.illum_term is None else fo.sky.model - fo.sky.illum_term
    bright = sorted((t for t in fo.traces if t.channel == "continuum" and t.sign > 0 and t.trace_method == "direct"
                     and t.snr_estimate >= cfg.get("mask_z", 25.0)), key=lambda t: -t.snr_estimate)
    try:
        return joint_search(frame.data - sky, sky, frame.variance, mask, geometry,
                            bright_tracks=[t.spatial_positions for t in bright],
                            reference=bright[0].spatial_positions if bright else None,
                            snr_thresh=cfg.get("snr_thresh", 5.0), default_drift=cfg.get("default_drift", 17.0))
    except ValueError as exc:
        logger.warning(f"Joint search not possible: {exc}")
        return None


def build_candidates(fo, joint: Optional[JointResult], n_rows: int, tolerance: float = MATCH_TOLERANCE) -> List[dict]:
    """Union of both searches (continuum, positive), strongest first. ``track`` is the column at every row."""
    rows, mid, y = [], n_rows // 2, np.arange(n_rows)
    traces = {t.candidate_id: t for t in fo.traces}
    for c in fo.candidates:
        if c.channel != "continuum" or c.sign < 0:
            continue
        t = traces.get(c.cand_id)
        track = np.asarray(c.x_track(y, n_rows) if t is None else t.spatial_positions, float)
        zj = np.nan if joint is None else joint.z_at(track[mid])
        rows.append(dict(column=float(track[mid]), found_by="loop", status=c.status, z_loop=float(c.z),
                         z_joint=zj, fwhm=float(c.fwhm), n_negative=joint.n_negative(zj) if np.isfinite(zj) else -1, flags=list(c.flags), track=track, trace=t))
    for d in joint.detections if joint is not None else ():
        near = [r for r in rows if abs(r["column"] - d.x_mid) <= tolerance and r["found_by"] != "joint"]
        if near:
            r = min(near, key=lambda r: abs(r["column"] - d.x_mid))
            r.update(found_by="both", n_negative=d.n_negative, z_joint=d.z, flags=r["flags"] + d.flags)
            if r["trace"] is None:           # the joint track is curved, the loop's is a straight line
                r.update(track=d.track, column=float(d.track[mid]), fwhm=d.fwhm)
        else:
            rows.append(dict(column=d.x_mid, found_by="joint", status="CANDIDATE", z_loop=np.nan, z_joint=d.z,
                             fwhm=d.fwhm, n_negative=d.n_negative, flags=list(d.flags), track=d.track, trace=None))
    rows.sort(key=lambda r: -np.nanmax([r["z_loop"], r["z_joint"]]))
    for r in rows:
        r.update(extracted=False, decision="", note="")
    return rows


def candidate_table(rows: List[dict]) -> Table:
    """Review table; the track is stored as Legendre coefficients over the whole frame."""
    numbers = ("z_image", "same_as", "defect_col", "defect_depth", "overlap_with", "overlap_share")
    names = ("column", "found_by", "status", "z_loop", "z_joint", "n_negative", "fwhm", "extracted", "decision", "note",
             *numbers, "flags", "not_checked", "target", "track")
    rows = [dict(dict.fromkeys(numbers, np.nan), **dict(dict(not_checked=[], target=""), **r)) for r in rows]
    out = {k: [] for k in names}
    for r in rows:
        n = r["track"].size
        coeffs = _legendre_fit(np.arange(n)[::16].astype(float), r["track"][::16], None, 5, (0.0, n - 1.0))
        for k in names:
            out[k].append(coeffs if k == "track" else ",".join(r[k]) if k in ("flags", "not_checked") else r[k])
    t = Table(out, names=names) if rows else Table(names=names[:-1], dtype=[float, "U5", "U9", float, float, int, float, bool,
                                                                           "U8", "U80", *[float] * len(numbers), "U80", "U80", "U9"])
    for k in ("column", "z_loop", "z_joint", "z_image", "fwhm"):
        t[k].info.format = ".1f"
    return t


# --- decisions -------------------------------------------------------------------------------------------

def decisions_path(output_dir, frame: str) -> Path:
    return Path(output_dir) / "review" / f"{frame}_decisions.csv"


def read_decisions(path) -> List[dict]:
    """Rows of a decisions file (columns ``column``, ``decision``, ``note``); empty list if there is none."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not {"column", "decision"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path} needs the columns 'column' and 'decision'")
        for r in reader:
            d = (r["decision"] or "").strip().lower().replace(" ", "_")
            if not d:
                continue
            if d not in DECISIONS:
                raise ValueError(f"{path}: decision '{r['decision']}' is not one of {', '.join(DECISIONS)}")
            out.append(dict(column=float(r["column"]), decision=d, note=(r.get("note") or "").strip()))
            if (r.get("target") or "").strip():                      # clicked on the image
                out[-1].update(target=r["target"].strip(), **{k: float(r[k]) for k in ("ra", "dec") if (r.get(k) or "").strip()})
            if d == "same":
                if not (r.get("same_as") or "").strip():
                    raise ValueError(f"{path}: 'same' at column {r['column']} needs the other object's column in 'same_as'")
                out[-1]["same_as"] = float(r["same_as"])
    return out


def match_tolerance(table) -> float:
    """``MATCH_TOLERANCE`` in the columns of the frame a candidate table belongs to."""
    return MATCH_TOLERANCE / int(table.meta.get("binx", 1))


def write_decisions(path, decisions: List[dict], date_obs: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["column", "decision", "same_as", "note", "date_obs", "target", "ra", "dec"], restval="", extrasaction="ignore")
        w.writeheader()
        for d in sorted(decisions, key=lambda d: d["column"]):
            w.writerow(dict(d, same_as="" if d.get("same_as") is None else d["same_as"], date_obs=date_obs))


def merge_decisions(old: List[dict], new: List[dict], tolerance: float = MATCH_TOLERANCE) -> List[dict]:
    """``new`` replaces old decisions about the same column."""
    return [o for o in old if all(abs(o["column"] - n["column"]) > tolerance for n in new)] + list(new)


def apply_decisions(rows: List[dict], decisions: List[dict], tolerance: float = MATCH_TOLERANCE) -> List[dict]:
    """Attach each decision to the nearest candidate. Returns decisions that match no candidate."""
    unmatched = []
    for d in decisions:
        near = [r for r in rows if abs(r["column"] - d["column"]) <= tolerance]
        if near:
            min(near, key=lambda r: abs(r["column"] - d["column"])).update(
                decision=d["decision"], note=d["note"], same_as=np.nan if d.get("same_as") is None else d["same_as"], target=d.get("target", ""))
        else:
            unmatched.append(d)
    return unmatched


def check_same(rows: List[dict], tolerance: float = MATCH_TOLERANCE) -> None:
    """Raise ValueError unless every 'same' points to another candidate that is not itself rejected."""
    for r in rows:
        if r["decision"] != "same":
            continue
        near = [q for q in rows if abs(q["column"] - r["same_as"]) <= tolerance]
        target = min(near, key=lambda q: abs(q["column"] - r["same_as"])) if near else None
        what = ("no candidate" if target is None else "itself" if target is r else
                f"a candidate marked '{target['decision']}'" if target["decision"] in ("not_real", "same") else None)
        if what:
            raise ValueError(f"Column {r['column']:.0f} is marked 'same' as {r['same_as']:.0f}, which is {what}")


def review_state(rows: List[dict]) -> str:
    """none, partial or complete. A frame without candidates needs no review."""
    done = sum(bool(r["decision"]) for r in rows)
    return "complete" if done == len(rows) else "partial" if done else "none"


def _date_of(path: Path) -> Optional[str]:
    """``date_obs`` of a decisions file, '' if it has none, None if this is not a decisions file."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            if not {"column", "decision"} <= set(reader.fieldnames or ()):
                return None
            return next(((r.get("date_obs") or "").strip() for r in reader), "")
    except (OSError, UnicodeDecodeError, csv.Error):
        return None


def collect_decision_files(sources, frames: Dict[str, str]) -> Tuple[Dict[str, List[dict]], List[str]]:
    """Decisions per frame from files and folders, and the files that were ignored with the reason.

    ``frames`` : frame name -> DATE-OBS. In a folder only files whose observing time fits are used, because frame numbers
    repeat on other nights; the newest of several copies wins. A file that is named directly may lack the time (v0.3).
    """
    found, ignored = {}, []
    for source in (Path(s).expanduser() for s in sources):
        if not source.exists():
            raise FileNotFoundError(f"{source} does not exist")
        named = source.is_file()
        for path in [source] if named else sorted(source.glob("*_decisions*.csv")):
            frame = next((f for f in sorted(frames, key=len, reverse=True) if path.name.startswith(f + "_")), None)
            when = _date_of(path)
            reason = ("not a decisions file" if when is None else "no frame of this folder" if frame is None else
                      "from another exposure" if when and when != frames[frame] else
                      "has no observing time; name it directly to use it" if not when and not named else "")
            if reason and named:
                raise ValueError(f"{path}: {reason}")
            if reason:
                ignored.append(f"{path.name}: {reason}")
                continue
            age = path.stat().st_mtime
            if frame in found and found[frame][0] >= age:
                ignored.append(f"{path.name}: a newer copy exists")
                continue
            if frame in found:
                ignored.append(f"{found[frame][1].name}: a newer copy exists")
            found[frame] = (age, path)
    return {f: read_decisions(p) for f, (_, p) in found.items()}, ignored


def traces_to_extract(default: List[Trace], rows: List[dict], tolerance: float = MATCH_TOLERANCE) -> List[Trace]:
    """``default`` traces minus those judged not real, plus every candidate judged real."""
    def row_of(trace):
        near = [r for r in rows if abs(r["column"] - trace.x_at(r["track"].size // 2)) <= tolerance]
        return min(near, key=lambda r: (r["trace"] is not trace, abs(r["column"] - trace.x_at(r["track"].size // 2)))) if near else None

    kept, used = [], []
    for t in default:
        r = row_of(t)
        if r is not None:
            used.append(id(r))
            if r["decision"] in ("not_real", "same"):
                continue
            r["extracted"] = True
        kept.append(t)
    for r in rows:
        if r["decision"] != "real" or id(r) in used:
            continue
        t = r["trace"]
        if t is None:
            n = r["track"].size
            t = Trace(1 + max((k.trace_id for k in kept), default=-1), r["track"], np.arange(n), float(np.nanmax([0.0, r["z_loop"], r["z_joint"], r.get("z_image", np.nan)])),
                      trace_method="joint", fwhm=r["fwhm"], user_selected=True)
        if r["found_by"] == "stack":             # one frame has too little light to measure the profile
            t.spatial_profile = SpatialProfile("gaussian", 0.0, r["fwhm"], 1.0, moffat_or_gauss("gauss", r["fwhm"] / 2.355), 1.0)
        t.status, t.user_selected, r["extracted"] = "REVIEWED", True, True
        kept.append(t)
    return kept
