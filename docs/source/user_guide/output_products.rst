.. _output_products:

===============
Output Products
===============

.. code-block:: text

    reduced/
    ├── calibrations/
    │   ├── master_bias.fits
    │   └── flat_response.fits
    ├── spectra_1d/
    │   ├── science.0001_x0917.fits            one file per object
    │   └── science.0001_objects.ecsv          from "identify"
    ├── reduced_2d/
    │   ├── science.0001_skysub.fits
    │   └── science.0001_candidates.ecsv
    ├── diagnostic_plots/
    │   ├── science.0001_spectra.png
    │   ├── science.0001_2d.png
    │   ├── science.0001_arc.png
    │   └── science.0001_slit_identification.png   from "identify"
    └── images/                                    cached sky images, from "identify"

1D spectra
==========

The number after ``x`` is the detector column of the trace at mid-frame. The file is a FITS table, sorted by increasing
wavelength:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Column
     - Unit
     - Meaning
   * - ``wavelength``
     - Å
     - In air, not barycentric
   * - ``flux``
     - e⁻
     - Object electrons per spectral pixel in the whole exposure. **Not flux-calibrated.**
   * - ``error``
     - e⁻
     - 1σ uncertainty
   * - ``sky``
     - e⁻
     - Sky model at the trace, per spatial pixel
   * - ``background``
     - e⁻
     - Local residual level that was removed
   * - ``good``
     -
     - False where the flux is undefined
   * - ``wave_extrapolated``
     -
     - True outside the range covered by arc lines
   * - ``row``, ``column``
     - pixel
     - Position on the detector

.. code-block:: python

    from astropy.table import Table

    t = Table.read("reduced/spectra_1d/science.0001_x0917.fits")
    ok = t["good"] & ~t["wave_extrapolated"]
    print(t.meta["TRCZ"], t.meta["MEDSNR"])

Header keywords
---------------

.. list-table::
   :widths: 30 70

   * - ``TRCX``, ``TRCZ``
     - Column at mid-frame; detection significance
   * - ``PROFFWHM``, ``APWIDTH``
     - Profile width and aperture (pixels)
   * - ``WAVERMS``, ``WAVENLIN``
     - Arc-fit residual (Å) and number of lines
   * - ``SKYRMS``, ``SKYNLIN``
     - Sky-line residual (Å) and number of lines
   * - ``WAVEMIN``, ``WAVEMAX``
     - Range covered by arc lines (Å)
   * - ``MEDSNR``
     - Median signal-to-noise per pixel
   * - ``ARCFILE``, ``GAIN``, ``RDNOISE``
     - Arc frame and detector constants used

2D frame
========

``<frame>_skysub.fits`` has the extensions ``SKYSUB``, ``VARIANCE``, ``SKY`` and ``MASK`` (1 = bad), in flat-fielded
electrons. Rows are spectral, and wavelength decreases with row.

Candidate table
===============

``<frame>_candidates.ecsv`` lists every trace that was found, including those not extracted, with its significance
``z``, detection channel and position ``x_mid``.

Figures
=======

* ``_spectra.png``: all extracted spectra with their errors
* ``_2d.png``: a strip of the 2D frame around each trace. Check that the trace follows the light.
* ``_arc.png``: arc and sky-line residuals. They should show no trend.
