"""
DEPRECATED trace detection entry point (v0.2.1 API), kept for backward compatibility.

The v0.2.1 cross-correlation detector (001 research §1) failed injection tests: it had no sky
subtraction before collapsing, used per-pixel noise for a collapsed profile, discarded ~90% of
pixels with a gradient "emission mask" and locked onto sky gradients (002 research §9).

It is superseded by the 002 object-finding loop
(:func:`src.extraction.findobj_loop.find_objects_single` / ``find_objects_ab``). This wrapper
calls that loop and returns its traces; ``variance_2d`` is now optional.
"""

import warnings
from typing import List, Optional

import numpy as np


def detect_traces_cross_correlation(data_2d: np.ndarray,
                                    variance_2d: Optional[np.ndarray] = None,
                                    min_snr: Optional[float] = None,
                                    expected_fwhm: Optional[float] = None,
                                    mask: Optional[np.ndarray] = None,
                                    exclude_emission_gradient: Optional[float] = None,
                                    max_traces: Optional[int] = None,
                                    geometry=None, tilt=None, config=None) -> List:
    """Deprecated: run 002 single-frame object finding and return CONFIRMED/MANUAL traces.

    Parameters map to 002 configuration: ``min_snr`` -> ``findobj.snr_thresh``,
    ``expected_fwhm`` -> ``findobj.find_fwhm`` (scalar), ``max_traces`` -> ``findobj.maxnumber_sci``.
    ``exclude_emission_gradient`` is ignored (emission masking removed; see module docstring).
    If ``variance_2d`` is None a Poisson + 3.7 e- read-noise variance is assumed (data in e-).
    """
    warnings.warn("detect_traces_cross_correlation is deprecated; use "
                  "src.extraction.findobj_loop.find_objects_single (spec 002)",
                  DeprecationWarning, stacklevel=2)
    from .findobj_loop import find_objects_single
    from .findobj_types import FindObjConfig

    data = np.asarray(data_2d, dtype=float)
    var = (np.clip(data, 0, None) + 3.7 ** 2) if variance_2d is None else np.asarray(variance_2d, float)
    if config is None:
        sec = {}
        if min_snr is not None:
            sec["snr_thresh"] = float(min_snr)
        if expected_fwhm is not None:
            sec["find_fwhm"] = float(expected_fwhm)
        if max_traces is not None:
            sec["maxnumber_sci"] = int(max_traces)
        config = FindObjConfig({"findobj": sec} if sec else None)
    res = find_objects_single(data, var, mask, geometry=geometry, tilt=tilt, config=config)
    return list(res.traces)
