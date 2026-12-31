"""Extract wavelength-calibrated 1D spectra for the traces of one science frame."""

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from astropy.table import Table
from scipy.ndimage import median_filter

from .extract import extract_optimal
from ..conventions import binned
from ..wavelength.arc import correct_to_sky, extract_along_trace, fit_arc


@dataclass
class ObjectSpectrum:
    """One extracted object: spectrum table plus the objects used to make it."""
    table: Table
    trace: object
    solution: object
    aperture_width: int
    meta: dict = field(default_factory=dict)


def select_traces(traces, candidates=(), min_z: float = 0.0, min_separation: float = 6.0) -> List:
    """Traces worth extracting: secure continuum detections and all manual traces.

    Drops negative and line-channel traces, detections below ``min_z``, detections
    that were never masked in a sky fit (they appeared only in the last pass), and
    duplicates closer than ``min_separation`` px to a more significant trace.
    """
    late = {c.cand_id for c in candidates if "not_masked_in_final_sky" in c.flags}
    want = [t for t in traces if t.sign > 0 and (t.status == "MANUAL" or (
        t.channel == "continuum" and t.snr_estimate >= min_z and t.candidate_id not in late))]
    want.sort(key=lambda t: (t.status != "MANUAL", -np.nan_to_num(t.snr_estimate, nan=0.0)))
    kept = []
    for t in want:
        if all(np.median(np.abs(t.spatial_positions - k.spatial_positions)) >= min_separation for k in kept):
            kept.append(t)
    return kept


def local_background(residual, mask, trace, others, *, inner: float = 14.0, outer: float = 60.0,
                     smooth_rows: int = 101) -> np.ndarray:
    """Slowly varying residual level beside a trace, other traces excluded (one value per row).

    The mean of the pixels within 5 sigma of the median: the median itself lies below the mean of a Poisson sky."""
    n_rows, n_cols = residual.shape
    offsets = np.arange(-int(outer), int(outer) + 1)
    cols = np.rint(trace.spatial_positions).astype(int)[:, None] + offsets[None, :]
    bad = (np.abs(offsets)[None, :] < inner) | (cols < 0) | (cols >= n_cols)
    cc = np.clip(cols, 0, n_cols - 1)
    rows = np.arange(n_rows)[:, None]
    bad = bad | mask[rows, cc]
    for o in others:
        bad |= np.abs(cc - o.spatial_positions[:, None]) < inner
    v = np.where(bad, np.nan, residual[rows, cc])
    ok = np.isfinite(v).sum(axis=1) >= 10
    if ok.sum() < smooth_rows:
        return np.zeros(n_rows)
    v = v[ok]
    middle = np.nanmedian(v, axis=1)[:, None]
    far = np.abs(v - middle) > 5 * 1.4826 * np.nanmedian(np.abs(v - middle), axis=1)[:, None]
    level = np.interp(np.arange(n_rows), np.flatnonzero(ok), np.nanmean(np.where(far, np.nan, v), axis=1))
    return median_filter(level, smooth_rows, mode="nearest")


def extract_object(frame, sky, mask, trace, others, arc, *, aperture_width: int = 24, arc_order: int = 5, arc_frame=None,
                   joint: dict = None, template: Tuple[str, str] = ("Red", "2.0-low"), binning: Tuple[int, int] = (1, 1)) -> ObjectSpectrum:
    """Extract one object.

    frame : CalibratedFrame; sky : sky model (flat-fielded e-); arc : bias-subtracted
    arc (ADU), or a dict of one arc per group of lamps, ``{("Kr",): frame, ...}``. ``template`` is (arm, grating) of the
    pyKOSMOS arc template. Lengths in detector pixels are converted with ``binning``. Flux is total electrons per spectral
    pixel in the exposure.
    joint : result of ``extract_groups`` for an object fitted together with its close neighbours.
    """
    bx, by = binning
    aperture_width, half = 2 * binned(aperture_width // 2, bx), binned(4, bx)
    residual = frame.data - sky
    bkg = local_background(residual, mask, trace, others, inner=binned(14.0, bx), outer=binned(60.0, bx),
                           smooth_rows=101 if by == 1 else binned(101, by) | 1)
    if joint is None:
        obj = residual - bkg[:, None]
        variance = frame.model_variance(sky, median_filter(np.where(mask, 0.0, obj), 5))
        if trace.spatial_profile is None:                # known already for objects marked on a stack
            trace.fit_profile(obj, variance, aperture_width=aperture_width, mask=mask)
        spec = extract_optimal(obj, variance, trace, aperture_width=aperture_width, mask=mask)
        flux, err = spec.flux.value, spec.uncertainty.array
    else:
        flux, err = joint["flux"], joint["error"]

    arcs = arc if isinstance(arc, dict) else {("Ne", "Ar", "Kr"): arc}
    solution = fit_arc({k: extract_along_trace(a, trace.spatial_positions, half) for k, a in arcs.items()}, order=arc_order,
                       arc_frame=arc_frame, arm=template[0], grating=template[1], bin_rows=by)
    sky_spec = extract_along_trace(sky, trace.spatial_positions, half)
    correct_to_sky(sky_spec, solution)
    wave = solution.wavelength(np.arange(flux.size))
    lo, hi = solution.calibrated_range

    t = Table(dict(wavelength=wave, flux=flux, error=err, sky=sky_spec, background=bkg,
                   good=np.isfinite(flux) & np.isfinite(err),
                   wave_extrapolated=(wave < lo) | (wave > hi),
                   row=np.arange(flux.size), column=np.asarray(trace.spatial_positions)))[::-1]
    for c, unit in dict(wavelength="Angstrom", flux="electron", error="electron", sky="electron",
                        background="electron").items():
        t[c].unit = unit
    with np.errstate(invalid="ignore"):
        snr = float(np.nanmedian(t["flux"] / t["error"]))
    p = trace.spatial_profile
    meta = dict(TRACEID=trace.trace_id, TRCX=round(float(trace.x_at(flux.size / 2)), 2),
                TRCZ=round(float(trace.snr_estimate), 2), TRCSTAT=trace.status, TRCMETH=trace.trace_method,
                PROFTYPE=p.profile_type, PROFFWHM=round(float(abs(p.width)), 2), APWIDTH=aperture_width,
                WAVERMS=round(solution.rms_residual, 4), WAVENLIN=solution.n_lines_identified,
                SKYRMS=round(solution.sky_rms, 3) if np.isfinite(solution.sky_rms) else -1.0,
                SKYNLIN=len(solution.sky_lines[0]), SKYORDER=solution.sky_order,
                WAVEMIN=round(lo, 1), WAVEMAX=round(hi, 1),
                WAVEREF="sky" if solution.sky_order >= 0 else "arc only", AIRVAC="air", FLUXCAL=False, MEDSNR=round(snr, 2))
    if joint is not None:
        meta["JOINTFIT"] = joint["others"]           # columns of the objects fitted at the same time
    t.meta.update(meta)
    return ObjectSpectrum(t, trace, solution, aperture_width, meta)
