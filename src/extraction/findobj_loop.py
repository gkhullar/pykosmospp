"""
002 object-finding loop (spec FR-001..FR-012; research.md §2, decision D1)::

    S0  assemble input: single frame, or D = A - B (V = V_A + V_B, mask = OR)
    S1  preliminary sky model, no object mask      (single: sky; A/B: residual sky)
    S2  preliminary detection  (continuum + line channels; negatives in A/B)
    S3  object mask from candidates
    S4  sky model with objects masked
    S5  final detection on the new residual; repeat S3-S5 until stable / max_find_iter
    S6  confirmation (single: passes threshold after its own masked sky refit;
        A/B: negative counterpart at the dither offset)
    S7  trace fitting (direct, or reference-shape crutch + offset)
    S8  single mode, skip_final_global=False: model-based variance

PypeIt 3.0 does exactly two finds (global sky -> find -> masked global sky ->
find); we iterate to convergence (default max_find_iter=3). skip_second_find=True
reproduces PypeIt's single-pass quick-look behaviour.

Conventions: rows = spectral, columns = spatial (constitution IV).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from ..conventions import SlitGeometry
from ..models import Trace
from .findobj import detect_continuum, detect_lines
from .findobj_types import STRAIGHT_FLAG, DetectionCandidate, FindObjConfig, FindObjectsInput, FindObjectsResult
from .skymodel import fit_global_sky, object_mask
from .tracefit import crutch_trace, fit_trace, load_reference_trace


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _thresholds(cfg: FindObjConfig, mode: str) -> Dict[str, float]:
    f = cfg.findobj
    if mode == "ab":
        line_floor = f["line_snr_thresh"] / np.sqrt(2.0)
    else:
        line_floor = f["line_snr_thresh"] - 1.0
    return dict(cont_floor=f["candidate_thresh"], cont=f["snr_thresh"],
                line_floor=max(line_floor, f["candidate_thresh"]), line=f["line_snr_thresh"])




def _detect_all(R, V, mask, geom, cfg, mode, exclude) -> List[DetectionCandidate]:
    f = cfg.findobj
    th = _thresholds(cfg, mode)
    out: List[DetectionCandidate] = []
    signs = [1, -1] if f["find_negative"] else [1]
    zprof = {}
    for s in signs:
        ex = [c for c in (exclude or []) if c.sign == s]
        cands, cz = detect_continuum(R, V, mask, geom, cfg, sign=s, exclude=ex,
                                     threshold=th["cont_floor"], id_start=len(out))
        if s == 1:
            zprof = cz.zero_drift_profiles()
            zprof["scales"] = cz.scales
        out.extend(cands)
        if f["line_search"]:
            lines = detect_lines(R, V, mask, geom, cfg, sign=s, threshold=th["line_floor"],
                                 id_start=len(out), continuum=cands)
            out.extend(lines)
    for i, c in enumerate(out):
        c.cand_id = i
    return out, zprof


def _same(a: DetectionCandidate, b: DetectionCandidate, n_rows: int) -> bool:
    if a.sign != b.sign or a.channel != b.channel:
        return False
    tol = max(2.0, 0.5 * max(a.fwhm, b.fwhm))
    if abs(a.x_track(a.y_ref, n_rows) - b.x_track(a.y_ref, n_rows)) > tol:
        return False
    if a.channel == "line":
        return abs(a.y_ref - b.y_ref) <= max(3.0, a.fwhm_spec or 0.0, b.fwhm_spec or 0.0)
    return True


def _significant(cands, th, mode):
    out = []
    for c in cands:
        floor = th["cont_floor"] if c.channel == "continuum" else th["line_floor"]
        full = th["cont"] if c.channel == "continuum" else th["line"]
        if mode == "ab":
            if c.z >= floor:
                out.append(c)
        elif c.z >= full - 1.0:
            out.append(c)
    return out


def _converged(prev, cur, n_rows) -> bool:
    if prev is None or len(prev) != len(cur):
        return False
    used = set()
    for c in cur:
        hit = None
        for j, p in enumerate(prev):
            if j not in used and _same(c, p, n_rows) and abs(c.x_ref - p.x_ref) <= 0.5 + 0.25 * c.fwhm:
                hit = j
                break
        if hit is None:
            return False
        used.add(hit)
    return True


def measure_dither(cands: List[DetectionCandidate], cfg: FindObjConfig, n_rows: int,
                   header_dither: Optional[float] = None):
    """Dither offset (px, B position - A position) from positive/negative pairs.

    Returns (offset, source) with source in {"config", "header+measured", "header",
    "measured", None}.
    """
    ab = cfg.ab
    if ab["dither_offset_px"] is not None:
        return float(ab["dither_offset_px"]), "config"
    pos = [c for c in cands if c.sign > 0 and c.channel == "continuum"]
    neg = [c for c in cands if c.sign < 0 and c.channel == "continuum"]
    offs, wts = [], []
    for p in pos:
        for q in neg:
            d = q.x_track(p.y_ref, n_rows) - p.x_track(p.y_ref, n_rows)
            if ab["min_dither"] <= abs(d) <= ab["max_dither"]:
                offs.append(d)
                wts.append(min(p.z, q.z))
    offs, wts = np.asarray(offs), np.asarray(wts)
    if header_dither is not None:
        if offs.size:
            near = np.abs(offs - header_dither) <= 5.0
            if near.any():
                return float(np.average(offs[near], weights=wts[near])), "header+measured"
        return float(header_dither), "header"
    if not ab.get("measure_without_prior", False) or offs.size == 0:
        # Real-frame test (science.0025 - science.0028, same pointing): offsets measured from
        # data alone locked onto coincidental pairs of different variable sources (98.5 px, then
        # 298 px). The dither must come from config or headers; data only refine it.
        return None, None
    # cluster offsets (2-px bins); pick the cluster with the largest summed weight
    # Without a header prediction, at least two consistent pairs are required: on the real
    # same-pointing pair science.0025/0028 a single coincidental pair of two different
    # variable sources produced a spurious 98.5-px "dither".
    best, best_w = None, 0.0
    for d in offs:
        sel = np.abs(offs - d) <= 2.0
        w = wts[sel].sum()
        if sel.sum() >= 2 and w > best_w and wts[sel].max() >= 5.0:
            best, best_w = float(np.average(offs[sel], weights=wts[sel])), w
    return (best, "measured") if best is not None else (None, None)


def _confirm_single(cands, th, masked_ids):
    for c in cands:
        full = th["cont"] if c.channel == "continuum" else th["line"]
        if c.z >= full:
            c.status = "CONFIRMED"
            if c.cand_id not in masked_ids:
                c.flags.append("not_masked_in_final_sky")
        else:
            c.status = "CANDIDATE"


def _confirm_ab(cands, th, cfg, dither, geom, n_rows):
    ab = cfg.ab
    for c in cands:
        c.status = "CANDIDATE"
    if dither is None:
        for c in cands:
            c.flags.append("no_dither")
        return
    pos = [c for c in cands if c.sign > 0]
    neg = [c for c in cands if c.sign < 0]
    used = set()
    for p in sorted(pos, key=lambda c: -c.z):
        floor = th["cont_floor"] if p.channel == "continuum" else th["line_floor"]
        full = th["cont"] if p.channel == "continuum" else th["line"]
        x_exp = p.x_track(p.y_ref, n_rows) + dither
        if not (geom.col_min <= x_exp <= geom.col_max):
            p.flags.append("pair_offslit")
            continue
        tol = max(2.0, ab["pair_tol_fwhm"] * p.fwhm)
        best = None
        for q in neg:
            if q.cand_id in used or q.channel != p.channel:
                continue
            if abs(q.x_track(p.y_ref, n_rows) - x_exp) > tol:
                continue
            if p.channel == "line" and abs(q.y_ref - p.y_ref) > max(3.0, p.fwhm_spec or 0.0):
                continue
            if best is None or q.z > best.z:
                best = q
        if best is None:
            continue
        zp = (p.z + best.z) / np.sqrt(2.0)
        p.z_pair = best.z_pair = float(zp)
        p.pair_id, best.pair_id = best.cand_id, p.cand_id
        if p.z >= floor and best.z >= floor and zp >= full:
            p.status = best.status = "CONFIRMED"
            used.add(best.cand_id)


def _attach_history(final, history, n_rows):
    for c in final:
        hist = []
        for pass_cands in history:
            z = next((p.z for p in pass_cands if _same(c, p, n_rows)), float("nan"))
            hist.append(float(z))
        c.z_history = hist


def _detection_variance(var, sky_model, tilt, cfg, mode):
    """Variance used for DETECTION: V + (sigma_t * dM/dy)^2 in single mode.

    sigma_t is the tilt-model uncertainty in rows (skysub.sky_sys_rows; null = tilt.rms). A
    sub-row tilt/flexure error leaves coherent residuals on the steep edges of the flat-topped
    KOSMOS sky lines; propagating it into the noise model down-weights exactly those pixels
    (real-frame test: z ~ 15 false line blobs on 5577 A at the slit edge). Not used in A/B mode
    (the difference cancels the sky to first order) nor for extraction.
    """
    sys_rows = cfg.skysub.get("sky_sys_rows")
    if mode != "single":
        return var
    if sys_rows is None:
        sys_rows = float(getattr(tilt, "rms", 0.0) or 0.0) if tilt is not None else 0.0
    if sys_rows <= 0:
        return var
    grad = np.gradient(sky_model, axis=0)
    return var + (sys_rows * grad) ** 2


def _parse_manual(entries, n_rows):
    out = []
    for e in entries or []:
        parts = [float(v) for v in str(e).split(":")]
        spat = parts[0]
        spec = parts[1] if len(parts) > 1 else n_rows / 2.0
        fwhm = parts[2] if len(parts) > 2 else 5.0
        out.append((spat, spec, fwhm))
    return out


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------

def find_objects(inp: FindObjectsInput) -> FindObjectsResult:
    """Run the 002 object-finding loop (S0-S8). See module docstring."""
    mode = inp.mode
    cfg = (inp.config or FindObjConfig()).resolved(mode)
    f, sk = cfg.findobj, cfg.skysub
    log: List[str] = []

    # S0 assemble
    data = np.asarray(inp.data, dtype=float)
    var = np.asarray(inp.variance, dtype=float)
    mask = np.zeros(data.shape, bool) if inp.mask is None else np.asarray(inp.mask, bool).copy()
    if mode == "ab":
        if inp.data_b is None or inp.variance_b is None:
            raise ValueError("A/B mode requires data_b and variance_b")
        data = data - np.asarray(inp.data_b, float)
        var = var + np.asarray(inp.variance_b, float)
        if inp.mask_b is not None:
            mask |= np.asarray(inp.mask_b, bool)
        log.append("S0: D = A - B, V = V_A + V_B")
    else:
        log.append("S0: single frame")
    n_rows, n_cols = data.shape
    geom = inp.geometry or SlitGeometry.full(data.shape)
    mask |= ~np.isfinite(data) | ~np.isfinite(var) | (var <= 0)
    t_image = inp.tilt.tilt_image(data.shape) if inp.tilt is not None else None
    sky_kw = dict(bspline_spacing=sk["bspline_spacing"], sky_sigrej=sk["sky_sigrej"], no_poly=sk["no_poly"],
                  sky_spatial_order=sk["sky_spatial_order"], sky_niter=sk["sky_niter"],
                  superblock_rows=sk["superblock_rows"], max_mask_frac=sk["max_mask_frac"],
                  illum_columns=(mode == "single") if sk.get("illum_columns") is None else bool(sk["illum_columns"]))
    th = _thresholds(cfg, mode)
    known = np.zeros(data.shape, bool)
    for track, fwhm in inp.known:
        known |= np.abs(np.arange(n_cols)[None, :] - np.asarray(track, float)[:, None]) <= max(1.5 * fwhm, geom.px(sk["min_mask_halfwidth"]))
    if len(inp.known):
        log.append(f"S0: {len(inp.known)} known objects kept out of the sky fits")

    # S1 preliminary sky (no object mask)
    sky = fit_global_sky(data, var, mask | known, geom, inp.tilt, t_image=t_image, pass_index=0, **sky_kw)
    log.append(f"S1: preliminary sky (pass 0), flags={sky.params.get('flags')}")
    passes, history, zprofiles = [], [], {}
    prev_sig = None
    masked_ids = set()
    cands: List[DetectionCandidate] = []
    n_pass_max = 1 if f["skip_second_find"] else max(2, int(f["max_find_iter"]))
    for p in range(n_pass_max):
        R = data - sky.model
        var_det = _detection_variance(var, sky.model, inp.tilt, cfg, mode)
        cands, zprof = _detect_all(R, var_det, mask, geom, cfg, mode, exclude=prev_sig)
        zprofiles[p] = zprof
        sig = _significant(cands, th, mode)
        history.append([c for c in cands])
        passes.append(dict(pass_index=p, step="S2" if p == 0 else "S5", n_candidates=len(cands),
                           n_significant=len(sig), sky_pass=sky.pass_index,
                           z_scales={str(k): float(v) for k, v in zprof.get("scales", {}).items()},
                           top=[(c.sign, c.channel, round(c.x_ref, 2), round(c.z, 2)) for c in
                                sorted(cands, key=lambda c: -c.z)[:8]]))
        log.append(f"{'S2' if p == 0 else 'S5'}: pass {p}: {len(cands)} candidates, {len(sig)} significant")
        if p > 0 and _converged(prev_sig, sig, n_rows):
            log.append(f"converged after pass {p}")
            break
        if p == n_pass_max - 1:
            log.append("max_find_iter reached")
            break
        # S3 object mask + S4 masked sky
        mobj = object_mask(data.shape, sig, geom, local_maskwidth=sk["local_maskwidth"],
                           min_halfwidth=sk["min_mask_halfwidth"])
        masked_ids = {c.cand_id for c in sig}
        masked_sig = sig
        sky = fit_global_sky(data, var, mask | mobj | known, geom, inp.tilt, t_image=t_image, pass_index=p + 1, **sky_kw)
        log.append(f"S3/S4: masked {int(mobj.sum())} px for {len(sig)} objects; sky pass {p + 1}")
        prev_sig = sig

    # map final candidates to "was masked in the final sky fit"
    final_masked = set()
    if prev_sig:
        for c in cands:
            if any(_same(c, q, n_rows) for q in prev_sig):
                final_masked.add(c.cand_id)
    _attach_history(cands, history, n_rows)

    # S6 confirmation
    dither, dsrc = (None, None)
    if mode == "ab":
        dither, dsrc = measure_dither(cands, cfg, n_rows, inp.header_dither_px)
        _confirm_ab(cands, th, cfg, dither, geom, n_rows)
        log.append(f"S6: A/B confirmation, dither={dither} ({dsrc})")
    else:
        _confirm_single(cands, th, final_masked)
        log.append("S6: single-frame confirmation (post-mask threshold)")

    # Sources parallel to the columns are absorbed by the per-column illumination term. Search
    # again with that term put back, and list what only appears there. In one frame such a source
    # cannot be told from column structure, so it is reported, never confirmed.
    absorbed = set()
    if mode == "single" and sky.illum_term is not None:
        back, _ = detect_continuum(data - sky.model + sky.illum_term,
                                   _detection_variance(var, sky.model, inp.tilt, cfg, mode), mask, geom, cfg,
                                   sign=1, exclude=[c for c in cands if c.status == "CONFIRMED"],
                                   threshold=f["snr_thresh"], id_start=len(cands))
        straight = []
        for c in back:
            known = [q for q in cands if _same(c, q, n_rows)]
            if abs(c.drift) > f["straight_max_drift"] or any(q.status == "CONFIRMED" for q in known):
                continue
            if known:                                   # already a weak candidate: only flag it
                c = known[0]
            else:
                c.cand_id, c.status = len(cands), "CANDIDATE"
                cands.append(c)
                absorbed.add(c.cand_id)
            c.flags.append(STRAIGHT_FLAG)
            straight.append(c)
        if straight:
            log.append(f"S6: {len(straight)} straight candidate(s) absorbed by the illumination term, at x = "
                       + ", ".join(f"{c.x_ref:.0f}" for c in straight))

    # maxnumber per sign among confirmed
    if f["maxnumber_sci"] is not None:
        for s in (1, -1):
            conf = sorted([c for c in cands if c.sign == s and c.status == "CONFIRMED"], key=lambda c: -c.z)
            for c in conf[int(f["maxnumber_sci"]):]:
                c.status = "CANDIDATE"
                c.flags.append("maxnumber")

    # S7 traces
    R = data - sky.model
    var_det = _detection_variance(var, sky.model, inp.tilt, cfg, mode)
    reference, ref_method = None, "std_crutch"
    tc = cfg.trace
    if tc["use_std_trace"] and tc["std_trace_file"]:
        reference = load_reference_trace(tc["std_trace_file"])
        ref_method = "std_crutch"
    elif tc["use_std_trace"] and inp.reference_trace is not None:
        reference, ref_method = inp.reference_trace, "std_crutch"
    traces: List[Trace] = []
    want = [c for c in cands if c.status == "CONFIRMED" or (f["keep_candidates"] and c.status == "CANDIDATE")]
    want = [c for c in want if c.cand_id not in absorbed]
    want.sort(key=lambda c: (c.channel != "continuum", -c.z))
    traced_cont = []
    for c in want:
        if c.channel == "line" and any(fl.startswith("on_continuum") for fl in c.flags):
            host = next((t for t, cc in traced_cont if cc.sign == c.sign
                         and abs(t.x_at(c.y_ref) - c.x_ref) < max(2.0, cc.fwhm)), None)
            if host is not None:
                host.flags.append(f"line_at_row:{c.y_ref:.0f}")
                continue
        t = fit_trace(R, var_det, mask, geom, c, cfg, reference=reference, reference_method=ref_method,
                      trace_id=len(traces))
        t.status = c.status
        traces.append(t)
        if c.channel == "continuum":
            traced_cont.append((t, c))
        if reference is None and tc["use_bright_crutch"] and t.trace_method == "direct" and c.sign > 0:
            reference, ref_method = t, "bright_crutch"
    for spat, spec, fwhm in _parse_manual(f["manual"], n_rows):
        mc = DetectionCandidate(cand_id=len(cands), sign=1, channel="continuum", x_ref=spat, y_ref=spec,
                                fwhm=fwhm, z=float("nan"), status="MANUAL", flags=["manual"])
        cands.append(mc)
        t = crutch_trace(R, var_det, mask, geom, mc, reference, cfg, reference_method="manual",
                         trace_id=len(traces))
        t.trace_method, t.status = "manual", "MANUAL"
        traces.append(t)
    log.append(f"S7: {len(traces)} traces")

    # S8 final variance (single mode)
    var_out = var
    if mode == "single" and not sk["skip_final_global"]:
        var_out = np.maximum(sky.model, 0.0) + inp.readnoise ** 2 + np.maximum(ndimage.median_filter(R, 3), 0.0)
        var_out = np.where(mask, var, var_out)
        log.append("S8: model-based variance")

    finite = [c for c in cands if np.isfinite(c.z)]
    best = max(finite, key=lambda c: c.z) if finite else None
    status = "DETECTED" if any(c.status in ("CONFIRMED", "MANUAL") for c in cands) else "NO_DETECTION"
    return FindObjectsResult(candidates=cands, traces=traces, sky=sky, residual=R, variance=var_out,
                             passes=passes, z_profiles=zprofiles, dither_offset=dither, dither_source=dsrc,
                             status=status, best_z=float(best.z) if best else 0.0,
                             best_x=float(best.x_ref) if best else float("nan"),
                             config=cfg.to_dict(), mode=mode, log=log)


def find_objects_single(data, variance, mask=None, *, geometry=None, tilt=None, config=None,
                        reference_trace=None, readnoise=3.7, known=()) -> FindObjectsResult:
    """Convenience wrapper for single-frame object finding. ``known``: (column at every row, FWHM) of objects that are certain from
    elsewhere, e.g. marked on a stack; they are kept out of every sky fit."""
    return find_objects(FindObjectsInput(data=data, variance=variance, mask=mask, geometry=geometry,
                                         mode="single", tilt=tilt, reference_trace=reference_trace,
                                         readnoise=readnoise, config=config, known=known))


def find_objects_ab(data_a, var_a, data_b, var_b, mask_a=None, mask_b=None, *, geometry=None, tilt=None,
                    config=None, reference_trace=None, readnoise=3.7, header_dither_px=None) -> FindObjectsResult:
    """Convenience wrapper for A-B object finding (positive = A position, negative = B position)."""
    return find_objects(FindObjectsInput(data=data_a, variance=var_a, mask=mask_a, data_b=data_b,
                                         variance_b=var_b, mask_b=mask_b, geometry=geometry, mode="ab",
                                         tilt=tilt, reference_trace=reference_trace, readnoise=readnoise,
                                         config=config, header_dither_px=header_dither_px))
