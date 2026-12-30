"""
Injection-recovery bookkeeping and grids (002 User Story 1, tasks T018/T019).

Per specs/002-faint-trace-detection/spec.md (Success Criteria preamble =
matching rule), research.md §8 (decision D9), data-model.md §8.

Matching rule
-------------
An injected source is *recovered* by a candidate with ``status == 'CONFIRMED'``
and ``sign == +1`` such that::

    |cand.x_track(cand.y_ref) - x_src(cand.y_ref)| <= max(2 px, 0.5 * FWHM)

and, for ``line_blob`` sources, ``|cand.y_ref - y_line| <= max(3 rows, fwhm_spec)``.
The closest qualifying candidate is used. A *false positive* is a CONFIRMED
sign +1 candidate that lies within the spatial tolerance of no injected source
trace (at its own reference row) and outside every ``known_sources`` zone.

Completeness intervals are Wilson score intervals at 68.27% (z = 1).
"""

from __future__ import annotations

import dataclasses
import time
import zlib
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..extraction.findobj_types import DetectionCandidate, FindObjConfig, FindObjectsResult
from .injection import (
    FrameSpec,
    InjectedFrame,
    SourceSpec,
    inject_into_real,
    make_blank_frame,
    make_injected_frame,
    skyline_rows,
)

WILSON_Z = 1.0   # 68.27% two-sided

# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------

FAST_GRID: Dict = {
    "classes": ["continuum", "line_blob"],
    "modes": ["single", "ab"],
    "snr": {"continuum": [5, 8, 15], "line_blob": [6, 10, 15]},
    "fwhm": {"continuum": [5], "line_blob": [4]},
    "fwhm_spec": [5],
    "drift": {"continuum": [8], "line_blob": [0]},
    "cont_snr_opt": {"line_blob": 1.0},
    "dither": [60],
    "n_frames": 2,
    "sources_per_frame": 3,
    "blank_frames": 3,
    # 1024 x 700 crop: template rows 2400-3423 contain 6300 A (row 223) and 5577 A (row 986)
    "frame": {"shape": (1024, 700), "col_min": 50, "col_max": 649, "row_offset": 2400,
              "smile_rows": 8.0},
}

FULL_GRID: Dict = {
    "classes": ["continuum", "line_blob"],
    "modes": ["single", "ab"],
    "snr": [3, 4, 5, 6, 8, 10, 15, 20, 30],
    "fwhm": {"continuum": [3, 5, 8, 12, 20], "line_blob": [3, 5, 8]},
    "fwhm_spec": [2, 5, 10],
    # SourceSpec.drift is the HALF excursion (x0 + drift*u, u in [-1, 1]); end-to-end = 2*drift.
    # [0, 5, 10] -> 0/10/20 px end-to-end, matching findobj.max_drift = 20 (end-to-end).
    "drift": {"continuum": [0, 5, 10], "line_blob": [0]},
    "cont_snr_opt": {"line_blob": 1.0},
    "dither": [80],
    "n_frames": 17,            # 17 frames x 3 sources ~ 50 injections per cell
    "sources_per_frame": 3,
    "blank_frames": 20,
    "frame": {"shape": (4096, 2148), "col_min": 446, "col_max": 1682, "row_offset": 0,
              "smile_rows": 8.0},
}

GRIDS = {"fast": FAST_GRID, "full": FULL_GRID}


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass
class InjectionRecord:
    """Outcome for one injected source (data-model §8) plus its cell keys."""

    frame_id: str
    cell_id: str
    mode: str
    cls: str
    snr: float
    fwhm: float
    x0: float
    drift: float = 0.0
    curvature: float = 0.0
    fwhm_spec: float = float("nan")
    y_line: float = float("nan")
    cont_snr_opt: float = 0.0
    dither: float = 0.0
    on_skyline: Optional[bool] = None
    amplitude: float = float("nan")
    seed: int = 0
    real: bool = False
    recovered: bool = False
    matched_cand_id: Optional[int] = None
    dx: float = float("nan")
    dy: float = float("nan")
    z: float = float("nan")
    trace_rms: float = float("nan")
    neg_found: Optional[bool] = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _tol_x(fwhm: float) -> float:
    return max(2.0, 0.5 * float(fwhm))


def _tol_y(fwhm_spec: Optional[float]) -> float:
    return max(3.0, float(fwhm_spec or 0.0))


def _x_src(src: dict, y) -> np.ndarray:
    xt = np.asarray(src["x_trace"], dtype=float)
    return np.interp(y, np.arange(xt.size, dtype=float), xt)


def _cand_x(c: DetectionCandidate, n_rows: int) -> float:
    return float(c.x_track(c.y_ref, n_rows))


def _matches(c: DetectionCandidate, src: dict, n_rows: int, dx_shift: float = 0.0,
             use_rows: bool = True) -> Tuple[bool, float]:
    """(qualifies, |dx|) for candidate ``c`` against source ``src`` (shifted by ``dx_shift``)."""
    dx = _cand_x(c, n_rows) - (float(_x_src(src, c.y_ref)) + dx_shift)
    ok = abs(dx) <= _tol_x(src["fwhm"])
    if ok and use_rows and src["cls"] == "line_blob":
        ok = abs(c.y_ref - float(src["y_line"])) <= _tol_y(src["fwhm_spec"])
    return ok, abs(dx)


def _trace_rms(result: FindObjectsResult, cand_id: int, src: dict, n_rows: int) -> float:
    tr = [t for t in result.traces if getattr(t, "candidate_id", None) == cand_id]
    if not tr:
        return float("nan")
    if src["cls"] == "line_blob":
        half = 2.0 * float(src["fwhm_spec"])
        lo = max(int(np.floor(src["y_line"] - half)), 0)
        hi = min(int(np.ceil(src["y_line"] + half)) + 1, n_rows)
    else:
        lo, hi = 50, n_rows - 50
    rows = np.arange(lo, hi, dtype=float)
    if rows.size == 0:
        return float("nan")
    d = np.asarray(tr[0].x_at(rows), dtype=float) - _x_src(src, rows)
    return float(np.sqrt(np.mean(d ** 2)))


def match(result: FindObjectsResult, frame: InjectedFrame, *, frame_id: str = "",
          cell_id: str = "", extra: Optional[Sequence[dict]] = None) -> List[InjectionRecord]:
    """Match detections to injected sources (spec SC preamble).

    Parameters
    ----------
    result : FindObjectsResult
        Detector output for ``frame``.
    frame : InjectedFrame
        Frame with ``sources`` (dicts with ``x_trace``).
    frame_id, cell_id : str
        Bookkeeping keys copied to the records.
    extra : list of dict, optional
        Per-source extra fields (e.g. ``on_skyline``) merged into the records.

    Returns
    -------
    list of InjectionRecord, one per injected source.
    """
    n_rows = frame.n_rows
    ab = frame.mode == "ab"
    pos = [c for c in result.candidates if c.status == "CONFIRMED" and int(c.sign) == 1]
    neg = [c for c in result.candidates if int(c.sign) == -1 and c.status != "REJECTED"]
    records = []
    for i, src in enumerate(frame.sources):
        rec = InjectionRecord(
            frame_id=frame_id, cell_id=cell_id, mode=frame.mode, cls=src["cls"],
            snr=float(src["snr_opt"]), fwhm=float(src["fwhm"]), x0=float(src["x0"]),
            drift=float(src.get("drift", 0.0)), curvature=float(src.get("curvature", 0.0)),
            fwhm_spec=float(src["fwhm_spec"]) if src.get("fwhm_spec") is not None else float("nan"),
            y_line=float(src["y_line"]) if src.get("y_line") is not None else float("nan"),
            cont_snr_opt=float(src.get("cont_snr_opt", 0.0)), dither=float(frame.dither) if ab else 0.0,
            amplitude=float(src.get("amplitude", np.nan)), seed=int(frame.seed),
            real=frame.sky_model is None,
        )
        if extra is not None and i < len(extra):
            for k, v in extra[i].items():
                setattr(rec, k, v)
        best, best_d = None, np.inf
        for c in pos:
            ok, d = _matches(c, src, n_rows)
            if ok and d < best_d:
                best, best_d = c, d
        if best is not None:
            rec.recovered = True
            rec.matched_cand_id = int(best.cand_id)
            rec.dx = _cand_x(best, n_rows) - float(_x_src(src, best.y_ref))
            if src["cls"] == "line_blob":
                rec.dy = float(best.y_ref - src["y_line"])
            rec.z = float(best.z)
            rec.trace_rms = _trace_rms(result, best.cand_id, src, n_rows)
        if ab:
            found = best is not None and best.pair_id is not None
            if not found:
                found = any(_matches(c, src, n_rows, dx_shift=frame.dither)[0] for c in neg)
            rec.neg_found = bool(found)
        records.append(rec)
    return records


def false_positives(result: FindObjectsResult, frame: InjectedFrame) -> List[DetectionCandidate]:
    """CONFIRMED sign +1 candidates not associated with any injected or known source.

    A candidate is associated with an injected source when it lies within the
    spatial tolerance max(2, 0.5 FWHM) of the source trace at the candidate's
    reference row (row agreement not required: a mislocated line detection of
    a real injected object is not a spurious object). Known-source zones
    (col_lo, col_hi) are inclusive.
    """
    n_rows = frame.n_rows
    out = []
    for c in result.candidates:
        if c.status != "CONFIRMED" or int(c.sign) != 1:
            continue
        if any(_matches(c, s, n_rows, use_rows=False)[0] for s in frame.sources):
            continue
        x = _cand_x(c, n_rows)
        if any(lo <= x <= hi for lo, hi in frame.known_sources):
            continue
        out.append(c)
    return out


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_interval(k: int, n: int, z: float = WILSON_Z) -> Tuple[float, float]:
    """Wilson score interval for k successes in n trials (default 68.27%)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(centre - half, 0.0)
    hi = 1.0 if k == n else min(centre + half, 1.0)
    return float(lo), float(hi)


def _group(items: Iterable, keys: Sequence[str], get) -> Dict[tuple, list]:
    groups: Dict[tuple, list] = {}
    for it in items:
        groups.setdefault(tuple(get(it, k) for k in keys), []).append(it)
    def skey(v):
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return (0, float(v), "")
        return (1, 0.0, str(v))
    return dict(sorted(groups.items(), key=lambda kv: tuple(skey(v) for v in kv[0])))


@dataclass
class RecoveryTable:
    """Per-injection records plus per-frame false-positive counts."""

    records: List[InjectionRecord] = field(default_factory=list)
    frames: List[dict] = field(default_factory=list)   # frame_id, cell_id, mode, cls, blank, real, n_fp, fp_x
    meta: dict = field(default_factory=dict)

    def extend(self, other: "RecoveryTable") -> None:
        self.records.extend(other.records)
        self.frames.extend(other.frames)

    def completeness(self, group_by: Sequence[str] = ("cls", "mode", "snr")) -> List[dict]:
        """Rows with group keys, n, k, frac, lo68, hi68 (Wilson)."""
        rows = []
        for key, recs in _group(self.records, group_by, getattr).items():
            n = len(recs)
            k = sum(bool(r.recovered) for r in recs)
            lo, hi = wilson_interval(k, n)
            row = dict(zip(group_by, key))
            row.update(n=n, k=k, frac=k / n if n else float("nan"), lo68=lo, hi68=hi)
            if any(r.neg_found is not None for r in recs):
                rec_ab = [r for r in recs if r.recovered and r.neg_found is not None]
                row["neg_frac"] = (sum(r.neg_found for r in rec_ab) / len(rec_ab)) if rec_ab else float("nan")
            rows.append(row)
        return rows

    def false_positives_per_frame(self, group_by: Sequence[str] = ("mode",), *,
                                  blank_only: bool = True) -> List[dict]:
        """Rows with group keys, n_frames, n_fp, fp_per_frame (blank frames by default)."""
        frames = [f for f in self.frames if f["blank"] or not blank_only]
        rows = []
        for key, fr in _group(frames, group_by, lambda f, k: f.get(k)).items():
            n_fp = int(sum(f["n_fp"] for f in fr))
            row = dict(zip(group_by, key))
            row.update(n_frames=len(fr), n_fp=n_fp, fp_per_frame=n_fp / len(fr) if fr else float("nan"))
            rows.append(row)
        return rows

    def position_stats(self, group_by: Sequence[str] = ("cls", "mode", "snr")) -> List[dict]:
        """Bias and scatter of dx (and dy), median trace RMS over recovered sources."""
        rows = []
        for key, recs in _group(self.records, group_by, getattr).items():
            rec = [r for r in recs if r.recovered]
            dx = np.array([r.dx for r in rec], dtype=float)
            dy = np.array([r.dy for r in rec], dtype=float)
            rms = np.array([r.trace_rms for r in rec], dtype=float)
            row = dict(zip(group_by, key))
            row.update(
                n_recovered=len(rec),
                dx_bias=float(np.mean(dx)) if dx.size else float("nan"),
                dx_scatter=float(np.std(dx, ddof=1)) if dx.size > 1 else float("nan"),
                dy_bias=float(np.nanmean(dy)) if np.isfinite(dy).any() else float("nan"),
                dy_scatter=float(np.nanstd(dy, ddof=1)) if np.isfinite(dy).sum() > 1 else float("nan"),
                trace_rms_median=float(np.nanmedian(rms)) if np.isfinite(rms).any() else float("nan"),
            )
            rows.append(row)
        return rows

    def to_csv(self, directory) -> Dict[str, Path]:
        """Write recovery.csv, completeness.csv, false_positives.csv (and position_stats.csv)."""
        import pandas as pd
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        paths = {
            "recovery": d / "recovery.csv",
            "completeness": d / "completeness.csv",
            "false_positives": d / "false_positives.csv",
            "position_stats": d / "position_stats.csv",
        }
        rec_cols = [f.name for f in dataclasses.fields(InjectionRecord)]
        pd.DataFrame([r.to_dict() for r in self.records], columns=rec_cols).to_csv(paths["recovery"], index=False)
        pd.DataFrame(self.completeness()).to_csv(paths["completeness"], index=False)
        fp_cols = ["frame_id", "cell_id", "mode", "cls", "blank", "real", "n_fp", "fp_x"]
        pd.DataFrame([{k: f.get(k) for k in fp_cols} for f in self.frames], columns=fp_cols).to_csv(
            paths["false_positives"], index=False)
        pd.DataFrame(self.position_stats()).to_csv(paths["position_stats"], index=False)
        return paths

    def plot(self, path) -> Path:
        """Completeness vs S/N_opt per class and mode (Wilson 68% error bars)."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        rows = self.completeness(("cls", "mode", "snr"))
        classes = sorted({r["cls"] for r in rows}) or ["none"]
        fig = Figure(figsize=(5.0 * len(classes), 4.0))
        FigureCanvasAgg(fig)
        styles = {"single": dict(color="#1f77b4", marker="o"), "ab": dict(color="#d62728", marker="s")}
        for i, cls in enumerate(classes):
            ax = fig.add_subplot(1, len(classes), i + 1)
            for mode in sorted({r["mode"] for r in rows if r["cls"] == cls}):
                sel = sorted((r for r in rows if r["cls"] == cls and r["mode"] == mode), key=lambda r: r["snr"])
                x = np.array([r["snr"] for r in sel], float)
                y = np.array([r["frac"] for r in sel], float)
                lo = np.array([r["lo68"] for r in sel], float)
                hi = np.array([r["hi68"] for r in sel], float)
                yerr = np.vstack([np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)])
                ax.errorbar(x.tolist(), y.tolist(), yerr=yerr.tolist(), capsize=3, label=mode,
                            **styles.get(mode, {}))
            ax.axhline(0.9, color="0.6", ls="--", lw=0.8)
            ax.axhline(0.5, color="0.6", ls=":", lw=0.8)
            ax.set_xscale("log")
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("S/N_opt (one exposure)")
            ax.set_ylabel("completeness")
            ax.set_title(cls)
            ax.legend(loc="lower right")
        fig.tight_layout()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=110)
        return path


# ---------------------------------------------------------------------------
# Reference detectors
# ---------------------------------------------------------------------------

def _empty_result(frame: InjectedFrame, candidates: List[DetectionCandidate]) -> FindObjectsResult:
    ab = frame.mode == "ab" and frame.data_b is not None
    residual = frame.data - frame.data_b if ab else frame.data
    variance = frame.variance + frame.variance_b if ab else frame.variance
    return FindObjectsResult(
        candidates=candidates, traces=[], sky=None, residual=residual, variance=variance,
        passes=[], z_profiles={}, dither_offset=float(frame.dither) if ab else None,
        dither_source="config" if ab else None,
        status="DETECTED" if any(c.status == "CONFIRMED" for c in candidates) else "NO_DETECTION",
        best_z=0.0, best_x=float("nan"), config=FindObjConfig().to_dict(), mode=frame.mode,
        log=[],
    )


def oracle_detector(frame: InjectedFrame) -> FindObjectsResult:
    """Return one CONFIRMED +1 candidate per injected source at its true position.

    In A/B mode a paired CONFIRMED -1 candidate is added at x + dither.
    """
    n_rows = frame.n_rows
    cands: List[DetectionCandidate] = []
    for src in frame.sources:
        line = src["cls"] == "line_blob"
        y_ref = float(src["y_line"]) if line else 0.5 * n_rows
        xt = np.asarray(src["x_trace"], float)
        drift = (xt[-1] - xt[0]) * n_rows / max(n_rows - 1, 1)
        x_ref = float(_x_src(src, y_ref))
        fs = src.get("fwhm_spec")
        rw = (int(y_ref - 2 * fs), int(y_ref + 2 * fs)) if line else None
        kw = dict(channel="line" if line else "continuum", y_ref=y_ref, fwhm=float(src["fwhm"]),
                  z=float(src["snr_opt"]), drift=float(drift), fwhm_spec=fs if line else None,
                  row_window=rw, status="CONFIRMED")
        pid = len(cands)
        cands.append(DetectionCandidate(cand_id=pid, sign=+1, x_ref=x_ref, **kw))
        if frame.mode == "ab":
            nid = len(cands)
            cands.append(DetectionCandidate(cand_id=nid, sign=-1, x_ref=x_ref + frame.dither,
                                            pair_id=pid, **kw))
            cands[pid].pair_id = nid
    return _empty_result(frame, cands)


def null_detector(frame: InjectedFrame) -> FindObjectsResult:
    """Detector that never finds anything."""
    return _empty_result(frame, [])


def make_detector(detection_mode: str = "bank", overrides: Optional[dict] = None
                  ) -> Callable[[InjectedFrame], FindObjectsResult]:
    """Detector callable running ``src.extraction.findobj_loop.find_objects``.

    ``overrides`` is a config dict by section (``{'findobj': {...}, ...}``);
    ``findobj.detection_mode`` is set to ``detection_mode``. The import is
    deferred to call time.
    """
    if detection_mode not in ("pypeit", "bank"):
        raise ValueError(f"detection_mode must be 'pypeit' or 'bank', got {detection_mode!r}")
    sections = {k: dict(v) for k, v in (overrides or {}).items()}
    sections.setdefault("findobj", {})["detection_mode"] = detection_mode
    cfg = FindObjConfig.from_dict(sections)

    def detector(frame: InjectedFrame) -> FindObjectsResult:
        from ..extraction.findobj_loop import find_objects
        return find_objects(frame.to_findobj_input(cfg))

    detector.detection_mode = detection_mode
    detector.config = cfg
    return detector


# ---------------------------------------------------------------------------
# Grid runner
# ---------------------------------------------------------------------------

def _per_class(grid: dict, key: str, cls: str, default):
    v = grid.get(key, default)
    if isinstance(v, dict):
        v = v.get(cls, default)
    return v


def _as_list(v) -> list:
    if v is None:
        return [None]
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _cells(grid: dict, modes: Sequence[str]) -> List[dict]:
    cells = []
    for mode in modes:
        dithers = _as_list(grid.get("dither", [0])) if mode == "ab" else [0.0]
        for cls in grid.get("classes", ["continuum", "line_blob"]):
            snrs = _as_list(_per_class(grid, "snr", cls, [10]))
            fwhms = _as_list(_per_class(grid, "fwhm", cls, [5]))
            drifts = _as_list(_per_class(grid, "drift", cls, [0]))
            fspecs = _as_list(_per_class(grid, "fwhm_spec", cls, [5])) if cls == "line_blob" else [None]
            cont = float(_per_class(grid, "cont_snr_opt", cls, 0.0) or 0.0) if cls == "line_blob" else 0.0
            curv = float(_per_class(grid, "curvature", cls, 0.0) or 0.0)
            for snr, fwhm, drift, fs, dith in product(snrs, fwhms, drifts, fspecs, dithers):
                cell = dict(mode=mode, cls=cls, snr=float(snr), fwhm=float(fwhm), drift=float(drift),
                            fwhm_spec=None if fs is None else float(fs), dither=float(dith),
                            cont_snr_opt=cont, curvature=curv)
                parts = [mode, cls, f"snr{snr:g}", f"fwhm{fwhm:g}", f"drift{drift:g}"]
                if fs is not None:
                    parts.append(f"fs{fs:g}")
                if mode == "ab":
                    parts.append(f"dith{dith:g}")
                cell["cell_id"] = "_".join(parts)
                cells.append(cell)
    return cells


def _frame_seed(seed: int, key: str, index: int) -> int:
    ss = np.random.SeedSequence([int(seed), zlib.crc32(key.encode()), int(index)])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def _place_sources(cell: dict, n: int, col_lo: float, col_hi: float, rng: np.random.Generator,
                   known: Sequence[Tuple[float, float]], max_fwhm: float) -> List[float]:
    """Rejection-sample ``n`` x0 values satisfying the separation rules.

    Rules: whole trace (x0 +- excursion) and, in A/B, its B image inside
    [col_lo + fwhm, col_hi - fwhm]; |x_i - x_j| and |x_i - (x_j + dither)| >
    4 max_fwhm for i != j; A and B positions farther than 4 max_fwhm from known
    source zones.
    """
    dith = cell["dither"] if cell["mode"] == "ab" else 0.0
    exc = abs(cell["drift"]) + abs(cell["curvature"]) + cell["fwhm"]
    lo = col_lo + exc - min(dith, 0.0)
    hi = col_hi - exc - max(dith, 0.0)
    sep = 4.0 * max_fwhm
    if hi <= lo:
        raise ValueError(f"No room for sources in cell {cell['cell_id']}")
    for _ in range(200):
        xs: List[float] = []
        tries = 0
        while len(xs) < n and tries < 2000:
            tries += 1
            x = float(rng.uniform(lo, hi))
            pos = [x, x + dith] if dith else [x]
            if any(z_lo - sep <= p <= z_hi + sep for p in pos for z_lo, z_hi in known):
                continue
            ok = True
            for xj in xs:
                d = [abs(x - xj)]
                if dith:
                    d += [abs(x - (xj + dith)), abs(xj - (x + dith))]
                if min(d) <= sep:
                    ok = False
                    break
            if ok:
                xs.append(x)
        if len(xs) == n:
            return xs
    raise ValueError(f"Could not place {n} sources in cell {cell['cell_id']}")


def _line_rows(cell: dict, n: int, n_rows: int, row_offset: int, rng: np.random.Generator,
               start_index: int) -> Tuple[List[float], List[bool]]:
    """Line-centre rows (tilt coordinate) alternating on / off bright sky-line rows."""
    margin = int(np.ceil(3 * (cell["fwhm_spec"] or 5) + 5))
    on, off = skyline_rows(row_offset, n_rows, margin=margin)
    rows, flags = [], []
    for i in range(n):
        on_line = (start_index + i) % 2 == 0
        pool = on if (on_line and on.size) else off
        rows.append(float(pool[int(rng.integers(0, pool.size))]))
        flags.append(bool(on_line and on.size))
    return rows, flags


def _evaluate(detector, frame, frame_id, cell_id, extra=None, cls=None, blank=False):
    result = detector(frame)
    recs = match(result, frame, frame_id=frame_id, cell_id=cell_id, extra=extra)
    fps = false_positives(result, frame)
    finfo = dict(frame_id=frame_id, cell_id=cell_id, mode=frame.mode, cls=cls or "blank",
                 blank=blank, real=frame.sky_model is None, n_fp=len(fps),
                 fp_x=";".join(f"{c.x_ref:.1f}" for c in fps))
    return recs, finfo


def run_grid(grid: Optional[dict], detector: Callable[[InjectedFrame], FindObjectsResult], *,
             tier: str = "fast", seed: int = 0, modes: Optional[Sequence[str]] = None,
             real: Optional[dict] = None) -> RecoveryTable:
    """Run an injection-recovery grid.

    Parameters
    ----------
    grid : dict or None
        Keys: classes, modes, snr, fwhm, fwhm_spec, drift, cont_snr_opt,
        curvature, dither (lists; a dict ``{cls: list}`` gives per-class values),
        n_frames, sources_per_frame, blank_frames (per mode), frame
        (FrameSpec overrides). ``None`` selects ``GRIDS[tier]``.
    detector : callable
        ``detector(InjectedFrame) -> FindObjectsResult``.
    tier : str
        Label recorded in ``meta`` (and default grid selector).
    seed : int
        Base seed; frame seeds derive from (seed, cell id, frame index).
    modes : list of str, optional
        Override ``grid['modes']``.
    real : dict, optional
        Inject into real frame(s) instead of synthetic ones: keys ``data``,
        ``variance``, ``mask``, ``geometry``, optional ``data_b``,
        ``variance_b``, ``mask_b``, ``known_sources``, ``readnoise``. A/B cells
        need ``data_b``. Each mode's blank evaluation uses the uninjected real
        frame once.

    Returns
    -------
    RecoveryTable (``meta`` has tier, seed, timing).
    """
    grid = GRIDS[tier] if grid is None else grid
    modes = list(modes or grid.get("modes", ["single"]))
    if real is not None and real.get("data_b") is None:
        modes = [m for m in modes if m != "ab"]
    n_frames = int(grid.get("n_frames", 1))
    n_src = int(grid.get("sources_per_frame", 1))
    n_blank = int(grid.get("blank_frames", 0))
    fdefaults = dict(grid.get("frame", {}))
    table = RecoveryTable(meta=dict(tier=tier, seed=int(seed), real=real is not None,
                                    modes=modes, grid={k: v for k, v in grid.items()}))
    t_gen, n_gen, t_det = 0.0, 0, 0.0
    cells = _cells(grid, modes)

    if real is not None:
        geom = real["geometry"]
        n_rows = real["data"].shape[0]
        col_lo, col_hi = geom.col_min + 10, geom.col_max - 10
        known = list(real.get("known_sources", []))
        row_offset = 0
    else:
        base = FrameSpec(**fdefaults)
        geom = base.geometry()
        n_rows = base.shape[0]
        col_lo, col_hi = geom.col_min + 10, geom.col_max - 10
        known = []
        row_offset = base.row_offset

    for cell in cells:
        max_fwhm = cell["fwhm"]
        for fi in range(n_frames):
            fseed = _frame_seed(seed, cell["cell_id"], fi)
            rng = np.random.default_rng(np.random.SeedSequence([fseed, 0xB0B]))
            xs = _place_sources(cell, n_src, col_lo, col_hi, rng, known, max_fwhm)
            extra = [{} for _ in xs]
            ylines: List[Optional[float]] = [None] * n_src
            if cell["cls"] == "line_blob":
                trows, flags = _line_rows(cell, n_src, n_rows, row_offset, rng, fi * n_src)
                for j in range(n_src):
                    extra[j]["on_skyline"] = flags[j]
                    ylines[j] = trows[j]
            t0 = time.perf_counter()
            if real is None:
                spec = dataclasses.replace(base, mode=cell["mode"],
                                           dither=cell["dither"] if cell["mode"] == "ab" else 0.0,
                                           seed=fseed)
                tilt = spec.tilt()
            else:
                tilt = None
            sources = []
            for j, x in enumerate(xs):
                kw = dict(cls=cell["cls"], x0=x, fwhm=cell["fwhm"], snr_opt=cell["snr"], drift=cell["drift"],
                          curvature=cell["curvature"])
                if cell["cls"] == "line_blob":
                    t_line = ylines[j]
                    # sky line at column x lies at row t + Delta(x, t) (smile)
                    y_line = t_line + (float(tilt.delta(x, t_line)) if tilt is not None else 0.0)
                    kw.update(y_line=y_line, fwhm_spec=cell["fwhm_spec"], cont_snr_opt=cell["cont_snr_opt"])
                sources.append(SourceSpec(**kw))
            if real is None:
                frame = make_injected_frame(spec, sources)
            else:
                ab = cell["mode"] == "ab"
                frame = inject_into_real(
                    real["data"], real["variance"], sources, geom, fseed,
                    data_b=real.get("data_b") if ab else None,
                    variance_b=real.get("variance_b") if ab else None,
                    dither=cell["dither"] if ab else None, known_sources=known,
                    mask=real.get("mask"), mask_b=real.get("mask_b") if ab else None,
                    readnoise=real.get("readnoise", 3.7))
            t_gen += time.perf_counter() - t0
            n_gen += 1
            frame_id = f"{cell['cell_id']}_f{fi}"
            t1 = time.perf_counter()
            recs, finfo = _evaluate(detector, frame, frame_id, cell["cell_id"], extra, cls=cell["cls"])
            t_det += time.perf_counter() - t1
            table.records.extend(recs)
            table.frames.append(finfo)

    for mode in modes:
        dith = _as_list(grid.get("dither", [0]))[0] if mode == "ab" else 0.0
        nb = n_blank if real is None else (1 if n_blank > 0 else 0)
        for bi in range(nb):
            key = f"blank_{mode}"
            fseed = _frame_seed(seed, key, bi)
            t0 = time.perf_counter()
            if real is None:
                spec = dataclasses.replace(base, mode=mode, dither=float(dith), seed=fseed)
                frame = make_blank_frame(spec)
            else:
                ab = mode == "ab"
                frame = inject_into_real(real["data"], real["variance"], [], geom, fseed,
                                         data_b=real.get("data_b") if ab else None,
                                         variance_b=real.get("variance_b") if ab else None,
                                         dither=float(dith) if ab else None, known_sources=known,
                                         mask=real.get("mask"), mask_b=real.get("mask_b") if ab else None,
                                         readnoise=real.get("readnoise", 3.7))
            t_gen += time.perf_counter() - t0
            n_gen += 1
            t1 = time.perf_counter()
            _, finfo = _evaluate(detector, frame, f"{key}_f{bi}", key, blank=True)
            t_det += time.perf_counter() - t1
            table.frames.append(finfo)

    table.meta.update(n_frames=n_gen, t_generate_s=t_gen, t_detect_s=t_det,
                      t_generate_per_frame_s=t_gen / max(n_gen, 1))
    return table
