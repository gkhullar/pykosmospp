.. _algorithm_optimal_extraction:

==================
Optimal Extraction
==================

Spectra are extracted with the weights of Horne (1986). For spatial profile :math:`P` (normalised to 1), data
:math:`D` and variance :math:`V`, at each row:

.. math::

   f = \frac{\sum_x P D / V}{\sum_x P^2 / V}, \qquad \sigma_f^2 = \frac{1}{\sum_x P^2 / V}

* **Profile**: measured from the data along the trace with sub-pixel sampling. If the fit fails, an empirical profile
  is used.
* **Variance**: read noise plus Poisson noise of the *sky model and smoothed object*, not of the noisy pixels
  themselves, which would bias the flux low.
* **Local background**: a slowly varying residual level beside the trace, with other traces excluded.
* **Masked pixels** (cosmic rays, saturation) are left out of both sums. A row in which less than half of the profile is
  usable is set to NaN.

Between repeated exposures the scatter is 0.7--1.1 times the predicted error. The errors do not include
residuals of strong OH lines, which dominate redward of about 7200 Å.

.. _faint_neighbours:

Faint sources next to bright ones
=================================

A trace close to a brighter one needs a joint fit, otherwise its aperture collects the neighbour's light.
:mod:`pykosmospp.extraction.deblend` fits all objects in each row at once:

.. code-block:: python

    import numpy as np
    from astropy.io import fits
    from astropy.table import Table
    from pykosmospp.extraction.deblend import coadd, extract_joint, fit_blend, stacked_profile

    with fits.open("reduced/reduced_2d/science.0001_skysub.fits") as h:
        data, var, mask = (h[k].data.astype(float) for k in ("SKYSUB", "VARIANCE", "MASK"))
    bright = Table.read("reduced/spectra_1d/science.0001_x0900.fits")
    bright.sort("row")
    track = np.array(bright["column"])

    offsets = np.arange(-60, 46)                       # columns relative to the bright trace
    rows = np.arange(500, 3500)
    profile, error = stacked_profile(data, var, mask > 0, track, offsets, rows)
    parts = fit_blend(offsets, profile, error, guesses=[0, -26, -38])   # bright object first
    for p in parts:
        print(p["offset"], p["amplitude"], p["amplitude_err"])

    flux, flux_error = extract_joint(data, var, mask > 0, track, parts)  # one row per object

Repeat this for each exposure. A real source appears at the same offset, with the same width, in all of them.

Combining exposures
===================

.. code-block:: python

    wave = np.arange(5000.0, 8900.0, 1.03)
    flux, error, scale = coadd(wave, [(w1, f1, e1), (w2, f2, e2)])

Exposures are scaled to a common flux level, because slit losses change, and averaged with inverse-variance weights.
With two exposures, pixels that disagree by more than 5σ keep the lower value, which removes missed cosmic rays.

.. note::

   Interpolation onto a common grid correlates neighbouring pixels. The error of a sum over several pixels is therefore
   slightly larger than the quadrature sum.

Reference: Horne, K. 1986, PASP, 98, 609.
