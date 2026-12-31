"""
Data types and configuration for 002 object finding.

Per specs/002-faint-trace-detection/data-model.md §4, §6, §7 and
contracts/findobj-config.yaml. Parameter names follow PypeIt 3.0 FindObjPar /
SkySubPar where an equivalent exists (constitution II).
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field, asdict
from typing import Sequence, Any, Dict, List, Optional, Tuple

import numpy as np

from ..conventions import binned

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Dict[str, Any]] = {
    "findobj": {
        "detection_mode": "bank",
        "snr_thresh": 5.0,
        "candidate_thresh": 3.5,
        "find_fwhm": [3.0, 5.0, 8.0, 12.0],
        "pypeit_fwhm": 5.0,
        "find_trim_edge": [5, 5],
        "find_min_max": None,
        "maxnumber_sci": 10,
        "find_negative": None,
        "skip_second_find": False,
        "max_find_iter": 3,
        "n_spec_blocks": 16,
        "max_drift": 20.0,
        "straight_max_drift": 8.0,      # px end to end; at S/N_opt 8 absorption still matters at 6 px
        "clip_sigma": 5.0,
        "highpass_window": 301,
        "z_renormalize": True,
        "z_scale_flag": 1.5,
        "z_renorm_min": 1.1,
        "blend_sep_fwhm": 2.0,
        "wide_flag_frac": 0.30,
        "line_search": True,
        "line_snr_thresh": 6.0,
        "line_fwhm_spat": [3.0, 5.0, 8.0, 12.0],
        "line_fwhm_spec": [2.0, 4.0, 8.0, 15.0],
        "line_cr_dominance": 0.6,
        "line_bg_window": 61,
        "keep_candidates": False,
        "manual": [],
    },
    "trace": {
        "trace_npoly": 5,
        "trace_maxdev": 2.0,
        "trace_maxshift": 1.0,
        "trace_min_max": None,
        "find_numiterfit": 9,
        "block_z_min": 3.0,
        "max_trace_blocks": 64,
        "min_trace_blocks": 4,
        "max_redchi2": 4.0,
        "use_std_trace": True,
        "std_trace_file": None,
        "use_bright_crutch": True,
    },
    "skysub": {
        "bspline_spacing": 0.3,
        "sky_sigrej": 3.0,
        "no_poly": False,
        "sky_spatial_order": 2,
        "sky_niter": 3,
        "superblock_rows": 256,
        "local_maskwidth": 4.0,
        "min_mask_halfwidth": 6,
        "max_mask_frac": 0.8,
        "skip_final_global": None,
        "sky_sys_rows": None,
        "illum_columns": None,
        "user_regions": None,
    },
    "tilt": {
        "tilt_order_spat": 3,
        "tilt_order_spec": 2,
        "tilt_nlines": 25,
        "tilt_bin_cols": 20,
        "tilt_max_rms": 0.6,
    },
    "ab": {
        "pairing": "auto",
        "pairs": [],
        "dither_offset_px": None,
        "min_dither": 15,
        "max_dither": 300,
        "pair_tol_fwhm": 0.5,
        "measure_without_prior": False,
    },
}

_DEPRECATED_ALIASES = {
    ("trace_detection", "min_snr"): ("findobj", "snr_thresh"),
    ("trace_detection", "max_traces"): ("findobj", "maxnumber_sci"),
    (None, "expected_fwhm"): ("findobj", "find_fwhm"),
    (None, "max_traces"): ("findobj", "maxnumber_sci"),
    (None, "min_snr"): ("findobj", "snr_thresh"),
}

# Lengths along the slit and along the dispersion; all other parameters do not depend on binning
_COLUMNS = (("findobj", "find_fwhm"), ("findobj", "pypeit_fwhm"), ("findobj", "find_trim_edge"), ("findobj", "max_drift"),
            ("findobj", "straight_max_drift"), ("findobj", "highpass_window"), ("findobj", "line_fwhm_spat"),
            ("findobj", "line_bg_window"), ("trace", "trace_maxdev"), ("trace", "trace_maxshift"), ("skysub", "min_mask_halfwidth"),
            ("tilt", "tilt_bin_cols"), ("ab", "min_dither"), ("ab", "max_dither"))
_ROWS = (("findobj", "line_fwhm_spec"), ("skysub", "superblock_rows"), ("skysub", "bspline_spacing"))
_FLOATS = {("findobj", "max_drift"), ("findobj", "straight_max_drift"), ("findobj", "pypeit_fwhm")}


class FindObjConfig:
    """Resolved configuration for object finding.

    Access sections as attributes returning dicts: ``cfg.findobj['snr_thresh']``.
    """

    SECTIONS = ("findobj", "trace", "skysub", "tilt", "ab")

    def __init__(self, sections: Optional[Dict[str, Dict[str, Any]]] = None):
        self._d = copy.deepcopy(DEFAULT_CONFIG)
        if sections:
            for sec, vals in sections.items():
                if sec not in self._d:
                    raise KeyError(f"Unknown config section '{sec}'")
                for k, v in vals.items():
                    if k not in self._d[sec]:
                        raise KeyError(f"Unknown parameter '{sec}.{k}'")
                    self._d[sec][k] = v

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._d[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "FindObjConfig":
        """Build from a (possibly 001-style) config dict, honouring deprecated aliases."""
        d = copy.deepcopy(d or {})
        sections: Dict[str, Dict[str, Any]] = {}
        for (old_sec, old_key), (new_sec, new_key) in _DEPRECATED_ALIASES.items():
            src = d.get(old_sec, {}) if old_sec else d
            if isinstance(src, dict) and old_key in src and src[old_key] is not None:
                warnings.warn(
                    f"Config key '{(old_sec + '.') if old_sec else ''}{old_key}' is deprecated; "
                    f"use '{new_sec}.{new_key}' (specs/002 contracts/findobj-config.yaml)",
                    DeprecationWarning, stacklevel=2)
                sections.setdefault(new_sec, {})[new_key] = src[old_key]
        for sec in cls.SECTIONS:
            if isinstance(d.get(sec), dict):
                sections.setdefault(sec, {}).update(d[sec])
        return cls(sections)

    def resolved(self, mode: str) -> "FindObjConfig":
        """Return a copy with auto (None) values resolved for ``mode`` ('single'|'ab')."""
        new = FindObjConfig(self._d)
        if new._d["findobj"]["find_negative"] is None:
            new._d["findobj"]["find_negative"] = (mode == "ab")
        if new._d["skysub"]["skip_final_global"] is None:
            new._d["skysub"]["skip_final_global"] = (mode == "ab")
        return new

    def widths(self) -> List[float]:
        """FWHM list used by the continuum channel for the current detection mode."""
        f = self._d["findobj"]
        if f["detection_mode"] == "pypeit":
            ff = f["find_fwhm"]
            return [float(ff)] if np.isscalar(ff) else [float(f["pypeit_fwhm"])]
        ff = f["find_fwhm"]
        return [float(ff)] if np.isscalar(ff) else [float(x) for x in ff]

    def binned(self, bin_x: int, bin_y: int) -> "FindObjConfig":
        """Copy with every length, given in detector pixels, converted to pixels of a binned frame (005 FR-008)."""
        new = FindObjConfig(self._d)
        for keys, factor in ((_COLUMNS, bin_x), (_ROWS, bin_y)):
            for sec, key in keys:
                value = new._d[sec].get(key)
                if value is not None and factor != 1:
                    value = float(value) if (sec, key) in _FLOATS else value
                    new._d[sec][key] = binned(value, factor)
        return new

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return copy.deepcopy(self._d)


# ---------------------------------------------------------------------------
# Detection candidates and results
# ---------------------------------------------------------------------------

STRAIGHT_FLAG = "straight_trace"


@dataclass
class DetectionCandidate:
    """One positive or negative detection in one channel (data-model §4)."""

    cand_id: int
    sign: int
    channel: str                 # "continuum" | "line"
    x_ref: float                 # column at y_ref
    y_ref: float                 # reference row
    fwhm: float
    z: float
    drift: float = 0.0           # end-to-end drift of detection track (px over the frame)
    fwhm_spec: Optional[float] = None
    row_window: Optional[Tuple[int, int]] = None
    z_history: List[float] = field(default_factory=list)
    z_pair: Optional[float] = None
    pair_id: Optional[int] = None
    status: str = "CANDIDATE"    # CONFIRMED | CANDIDATE | REJECTED
    flags: List[str] = field(default_factory=list)

    def x_track(self, rows, n_rows: int) -> np.ndarray:
        """Straight detection track x(row) implied by x_ref, y_ref and drift."""
        rows = np.asarray(rows, dtype=float)
        return self.x_ref + self.drift * (rows - self.y_ref) / float(n_rows)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FindObjectsInput:
    """Inputs for :func:`find_objects` (data-model §6). Fluxes in electrons."""

    data: np.ndarray
    variance: np.ndarray
    mask: Optional[np.ndarray] = None
    geometry: Any = None                      # SlitGeometry
    mode: str = "single"                      # "single" | "ab"
    data_b: Optional[np.ndarray] = None
    variance_b: Optional[np.ndarray] = None
    mask_b: Optional[np.ndarray] = None
    tilt: Any = None                          # TiltModel
    reference_trace: Any = None               # Trace
    readnoise: float = 3.7
    config: Optional[FindObjConfig] = None
    header_dither_px: Optional[float] = None  # predicted dither from headers (px)
    known: Sequence = ()                       # (track, fwhm) of certain objects, kept out of the sky fits (006)
    seed: int = 0


@dataclass
class FindObjectsResult:
    """Output of :func:`find_objects` (data-model §6)."""

    candidates: List[DetectionCandidate]
    traces: list
    sky: Any                                  # SkyModel
    residual: np.ndarray
    variance: np.ndarray
    passes: List[Dict[str, Any]]
    z_profiles: Dict[int, Dict[float, np.ndarray]]
    dither_offset: Optional[float]
    dither_source: Optional[str]
    status: str                               # DETECTED | NO_DETECTION
    best_z: float
    best_x: float
    config: Dict[str, Any]
    mode: str = "single"
    log: List[str] = field(default_factory=list)

    @property
    def confirmed(self) -> List[DetectionCandidate]:
        return [c for c in self.candidates if c.status == "CONFIRMED"]

    def to_header_cards(self) -> List[Tuple[str, Any, str]]:
        """FITS header cards (constitution III; spec FR-012)."""
        cards = [
            ("FOBSTAT", self.status, "002 object finding status"),
            ("FOBMODE", self.mode, "single | ab"),
            ("FOBDETM", self.config["findobj"]["detection_mode"], "pypeit | bank"),
            ("FOBNTRC", len(self.traces), "number of traces"),
            ("FOBBESTZ", float(np.round(self.best_z, 3)), "highest z (any status)"),
            ("FOBBESTX", float(np.round(self.best_x, 2)), "column of highest z"),
        ]
        if self.dither_offset is not None:
            cards.append(("FOBDITH", float(np.round(self.dither_offset, 2)), f"A-B dither px ({self.dither_source})"))
        for i, t in enumerate(self.traces[:99], start=1):
            cards += [
                (f"TRCMET{i:02d}", t.trace_method, f"trace {i} method"),
                (f"TRCSTA{i:02d}", t.status, f"trace {i} status"),
                (f"TRCZ{i:02d}", float(np.round(t.snr_estimate, 3)), f"trace {i} detection z"),
                (f"TRCCHN{i:02d}", t.channel, f"trace {i} channel"),
                (f"TRCSGN{i:02d}", int(t.sign), f"trace {i} sign"),
            ]
        return cards

    def to_table(self):
        """astropy Table with one row per trace. Straight sources absorbed by the sky model are in the metadata."""
        from astropy.table import Table
        rows = []
        for t in self.traces:
            rows.append(dict(
                trace_id=t.trace_id, sign=t.sign, status=t.status, method=t.trace_method,
                channel=t.channel, z=float(t.snr_estimate), fwhm=float(t.fwhm), rms=float(t.rms),
                x_mid=float(t.x_at(len(t.spectral_pixels) // 2)),
                row_lo=-1 if t.row_window is None else int(t.row_window[0]),
                row_hi=-1 if t.row_window is None else int(t.row_window[1]),
                offset=float(t.offset), n_blocks=int(t.n_blocks_used),
                coeffs=np.pad(np.asarray(t.legendre_coeffs if t.legendre_coeffs is not None else [], float),
                              (0, max(0, 8 - len(t.legendre_coeffs if t.legendre_coeffs is not None else []))))[:8],
            ))
        table = Table(rows=rows) if rows else Table()
        straight = self.straight_candidates()
        if straight:
            table.meta["straight_candidates"] = [dict(x=round(float(c.x_ref), 1), z=round(float(c.z), 1),
                                                      drift=round(float(c.drift), 1)) for c in straight]
        return table

    def straight_candidates(self) -> List[DetectionCandidate]:
        """Possible sources parallel to the columns, which the illumination term absorbed."""
        return [c for c in self.candidates if STRAIGHT_FLAG in c.flags]

    def to_yaml(self, path) -> None:
        """Per-frame YAML log (constitution III)."""
        import yaml

        def clean(o):
            if isinstance(o, dict):
                return {str(k): clean(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [clean(v) for v in o]
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, np.ndarray):
                return clean(o.tolist())
            return o

        doc = dict(
            status=self.status, mode=self.mode, best_z=self.best_z, best_x=self.best_x,
            dither_offset=self.dither_offset, dither_source=self.dither_source,
            candidates=[c.to_dict() for c in self.candidates],
            traces=[dict(trace_id=t.trace_id, sign=t.sign, status=t.status, method=t.trace_method,
                         channel=t.channel, z=t.snr_estimate, fwhm=t.fwhm, rms=t.rms, offset=t.offset,
                         row_window=t.row_window, flags=t.flags,
                         legendre_coeffs=None if t.legendre_coeffs is None else list(t.legendre_coeffs),
                         legendre_domain=t.legendre_domain) for t in self.traces],
            passes=self.passes, config=self.config, log=self.log,
        )
        with open(path, "w") as fh:
            yaml.safe_dump(clean(doc), fh, sort_keys=False)
