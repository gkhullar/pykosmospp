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

.. _setups:

Set-ups
=======

The slit position sets the wavelength range, so each set-up uses the pyKOSMOS template taken at the same position:

.. list-table::
   :header-rows: 1

   * - Set-up
     - Template
     - Arc lines cover
     - Error of left-out arc lines
   * - red, 2.0-low, 1×1
     - ``Red2.0-low``
     - 5461--8928 Å
     - see above
   * - red, 2.10-ctr, 1×1
     - ``Red1.18-ctr``
     - 5502--9618 Å
     - at most 0.08 Å
   * - blue, 2.05-high, 1×1
     - ``Blue0.86-high``
     - 4135--7042 Å
     - at most @B11@ Å
   * - blue, 2.05-high, 2×2
     - ``Blue0.86-high``, averaged by 2
     - 4135--7041 Å
     - at most 0.15 Å

Any other set-up stops with a message. ``2.0-high`` and ``2.1-ctr`` are other names of ``2.05-high`` and ``2.10-ctr``.

**One lamp per frame.** If no arc shows neon, argon and krypton together, single-lamp frames less than 10 minutes apart form a set. Each
frame is compared only with the lines of its own lamp. Incomplete sets are not used; the log names them.

**Few sky lines.** The blue grism has 6--7 usable sky lines. With fewer than 8, or if they span less than 1500 Å, the arc solution
is shifted by a constant instead of a quadratic. Without any, ``WAVEREF`` is ``arc only``.

**Second order.** Without an order-blocking filter, light of 3700 Å and redder also appears at twice its wavelength. Red frames
without a filter carry ``ORDER2 = 7400``: beyond this wavelength (Å) a blue object may be contaminated. The size of the effect
has not been measured.

**Check your own arcs** with ``python scripts/arc_check.py SORTED_NIGHT``.
