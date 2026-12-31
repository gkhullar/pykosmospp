"""
Cosmic ray detection using LA Cosmic algorithm.

Per research.md §9 and FR-013: Use LA Cosmic for single frames.
Uses astroscrappy (McCully et al.), the reference L.A.Cosmic implementation.
"""

import numpy as np
from astropy.nddata import CCDData

from ..conventions import MEASURED_GAIN, MEASURED_READNOISE


def detect_cosmic_rays(data: CCDData,
                       sigma_clip: float = 5.0,
                       contrast: float = 3.0,
                       max_iterations: int = 5,
                       readnoise: float = MEASURED_READNOISE,
                       gain: float = MEASURED_GAIN) -> np.ndarray:
    """
    Detect cosmic rays in science frame using LA Cosmic algorithm.
    
    Per config-schema.yaml: sigma_clip=5.0, contrast=3.0, max_iterations=5
    Based on van Dokkum 2001 (PASP 113, 1420).
    
    Parameters
    ----------
    data : CCDData
        Science frame to check for cosmic rays
    sigma_clip : float, optional
        Detection threshold in sigma (default: 5.0)
    contrast : float, optional
        L.A.Cosmic ``objlim``: contrast against fine structure (default: 3.0)
    max_iterations : int, optional
        Maximum detection iterations (default: 5)
    readnoise : float, optional
        Read noise in e- (default: 6.3, measured)
    gain : float, optional
        CCD gain in e-/ADU (default: 0.6, measured)
        
    Returns
    -------
    np.ndarray (bool)
        Boolean mask with True for cosmic ray pixels
    """
    import astroscrappy

    mask, _ = astroscrappy.detect_cosmics(
        np.ascontiguousarray(data.data, dtype=np.float32),
        sigclip=sigma_clip, sigfrac=0.3, objlim=contrast, niter=max_iterations,
        gain=gain, readnoise=readnoise, satlevel=np.inf, cleantype='medmask')
    return np.asarray(mask, dtype=bool)
