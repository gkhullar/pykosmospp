.. _algorithm_cosmic_ray_detection:

====================
Cosmic-Ray Detection
====================

Cosmic rays are found with L.A.Cosmic (van Dokkum 2001), as implemented in
`astroscrappy <https://astroscrappy.readthedocs.io>`_. It runs on calibrated counts in electrons, with the flat-field
response and the pedestal put back so that the noise model is correct.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Setting (``calibration.cosmic_rays``)
     - Default
     - Meaning
   * - ``sigma_clip``
     - 4.5
     - Detection threshold in units of the noise
   * - ``contrast``
     - 5.0
     - Minimum contrast with the fine structure. Raise it if sky lines or bright traces are flagged.
   * - ``max_iterations``
     - 4
     - Maximum number of passes

Flagged pixels are masked, never interpolated. The mask is saved in ``reduced_2d/<frame>_skysub.fits``.

Reference: van Dokkum, P. G. 2001, PASP, 113, 1420.
