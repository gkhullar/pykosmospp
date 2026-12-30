.. _algorithm_wavelength_fitting:

======================
Wavelength Calibration
======================

Arc lines curve by 10--18 rows across the slit, so every trace gets its own solution
(:mod:`pykosmospp.wavelength.arc`).

1. The arc closest in time is extracted along the path of the trace.
2. It is aligned to the pyKOSMOS lamp template (Ne + Ar + Kr) by cross-correlation. If the correlation is below 0.4 the
   reduction stops rather than return a wrong solution.
3. Line centres are matched to isolated laboratory lines (NIST, wavelengths in air). The centre is the midpoint of the
   half-maximum crossings, because wide-slit lines are flat-topped and the brightest are saturated.
4. A Chebyshev polynomial of order ``wavelength.poly_order`` is fitted with outlier rejection.
5. The solution is corrected with the night-sky lines of the science frame.

Why the sky correction is not a constant
========================================

Sky lines differ from the arc scale by −2.5 to +1.2 Å, smoothly with wavelength. A constant flexure shift leaves a
leave-one-out error of 1.3 Å; a quadratic leaves 0.17 Å.

Typical accuracy
================

.. list-table::
   :widths: 60 40

   * - Arc lines used
     - 31--36
   * - Arc residual (RMS)
     - 0.02--0.06 Å
   * - Sky lines used
     - 17
   * - Sky-line residual (RMS)
     - 0.11--0.14 Å

Calibrated range
================

The solution is constrained between the first and last matched line, about 5461--8854 Å for the low-resolution red
setup. Outside it, ``wave_extrapolated`` is set in the output table. In the frames tested so far, the [N I] 5199 Å sky
line came out within 0.5 Å; check a sky line in your own data before relying on extrapolated wavelengths.

Wavelengths are in air and are not corrected to the barycentre.

.. note::

   Only the low-resolution red setup (``2.0-low``, red) with all three lamps on has been tested.
