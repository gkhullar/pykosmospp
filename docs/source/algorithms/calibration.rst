.. _algorithm_calibration:

====================
Detector Calibration
====================

Each science frame goes from raw ADU to flat-fielded electrons in this order
(:mod:`pykosmospp.calibration.detector`):

1. subtract the master bias (median of the bias frames);
2. subtract the overscan drift, separately for the two amplifiers, and trim the overscan;
3. subtract the additive pedestal, measured outside the illuminated slit;
4. divide by the flat response;
5. multiply by the gain.

The order matters. Long exposures carry a pedestal of 100--150 ADU (30 min) from dark current and scattered
light. The flat does not modulate it, so dividing by the flat first *adds* column structure to the frame.

Flat response
=============

The quartz lamp and the sky illuminate the slit differently (up to 50% at one edge), so the flat is used only for
structure narrower than 101 columns. Larger-scale illumination is part of the sky model.

Pixels above ``detector.flat_saturate`` are excluded. If a flat is saturated over part of the detector, that part
gets no pixel-level correction, and the log reports the fraction. Red-disperser flats often saturate redward of
about 7500 Å; take shorter ones as well.

Measured detector constants
===========================

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Quantity
     - Value
     - How it was measured
   * - Gain
     - 0.60 e⁻/ADU
     - Photon transfer on a pair of flats, below 70 kADU, both amplifiers
   * - Read noise
     - 6.3 e⁻ (10.5 ADU)
     - Difference of bias pairs
   * - Raw saturation
     - 255 000 ADU
     - 18-bit converter
   * - Spatial scale
     - 0.259 arcsec/pixel
     - Matching slit profiles to sky images (:ref:`slit_identification`)

Versions before 0.3 used 1.4 e⁻/ADU, 3.7 e⁻ and 0.29 arcsec/pixel. The first two made the reported errors too small.

.. warning::

   These values come from one night (February 2025, red disperser). Check them if your readout mode differs.
