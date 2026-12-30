"""Candidate list for human review: everything either search found, and the decisions made about it (003)."""

import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from astropy.table import Table

from ..models import Trace
from .joint_search import JointResult, joint_search
from .tracefit import _legendre_fit

logger = logging.getLogger(__name__)

DECISIONS = ("real", "not_real", "unsure")
MATCH_TOLERANCE = 6.0      # px; candidates, traces and decisions closer than this are the same object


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


def build_candidates(fo, joint: Optional[JointResult], n_rows: int) -> List[dict]:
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
        near = [r for r in rows if abs(r["column"] - d.x_mid) <= MATCH_TOLERANCE and r["found_by"] != "joint"]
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
    names = ("column", "found_by", "status", "z_loop", "z_joint", "n_negative", "fwhm", "extracted", "decision", "note", "flags",
             "track")
    out = {k: [] for k in names}
    for r in rows:
        n = r["track"].size
        coeffs = _legendre_fit(np.arange(n)[::16].astype(float), r["track"][::16], None, 5, (0.0, n - 1.0))
        for k in names:
            out[k].append(coeffs if k == "track" else ",".join(r["flags"]) if k == "flags" else r[k])
    t = Table(out, names=names) if rows else Table(names=names[:-1], dtype=[float, "U5", "U9", float, float, int, float, bool,
                                                                           "U8", "U80", "U80"])
    for k in ("column", "z_loop", "z_joint", "fwhm"):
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
    return out


def write_decisions(path, decisions: List[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["column", "decision", "note"])
        w.writeheader()
        w.writerows(sorted(decisions, key=lambda d: d["column"]))


def merge_decisions(old: List[dict], new: List[dict]) -> List[dict]:
    """``new`` replaces old decisions about the same column."""
    return [o for o in old if all(abs(o["column"] - n["column"]) > MATCH_TOLERANCE for n in new)] + list(new)


def apply_decisions(rows: List[dict], decisions: List[dict]) -> List[dict]:
    """Attach each decision to the nearest candidate. Returns decisions that match no candidate."""
    unmatched = []
    for d in decisions:
        near = [r for r in rows if abs(r["column"] - d["column"]) <= MATCH_TOLERANCE]
        if near:
            min(near, key=lambda r: abs(r["column"] - d["column"])).update(decision=d["decision"], note=d["note"])
        else:
            unmatched.append(d)
    return unmatched


def traces_to_extract(default: List[Trace], rows: List[dict]) -> List[Trace]:
    """``default`` traces minus those judged not real, plus every candidate judged real."""
    def row_of(trace):
        near = [r for r in rows if abs(r["column"] - trace.x_at(r["track"].size // 2)) <= MATCH_TOLERANCE]
        return min(near, key=lambda r: (r["trace"] is not trace, abs(r["column"] - trace.x_at(r["track"].size // 2)))) if near else None

    kept, used = [], []
    for t in default:
        r = row_of(t)
        if r is not None:
            used.append(id(r))
            if r["decision"] == "not_real":
                continue
            r["extracted"] = True
        kept.append(t)
    for r in rows:
        if r["decision"] != "real" or id(r) in used:
            continue
        t = r["trace"]
        if t is None:
            n = r["track"].size
            t = Trace(1 + max((k.trace_id for k in kept), default=-1), r["track"], np.arange(n), float(np.nanmax([r["z_loop"], r["z_joint"]])),
                      trace_method="joint", fwhm=r["fwhm"], user_selected=True)
        t.status, t.user_selected, r["extracted"] = "REVIEWED", True, True
        kept.append(t)
    return kept
