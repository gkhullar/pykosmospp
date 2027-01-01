.. _output_products:

===============
Output Products
===============

.. code-block:: text

    reduced/
    ├── provenance_<time>.yaml                 settings, software versions and input files of each run
    ├── calibrations/
    │   ├── master_bias.fits
    │   └── flat_response.fits
    ├── spectra_1d/
    │   ├── science.0001_x0917.fits            one file per object
    │   └── science.0001_objects.ecsv          from "identify"
    ├── reduced_2d/
    │   ├── science.0001_skysub.fits
    │   └── science.0001_candidates.ecsv
    ├── review/
    │   ├── index.html                         start here
    │   ├── science.0001_review.html           open in a browser
    │   ├── science.0001_candidates.ecsv       list shown on the page
    │   └── science.0001_decisions.csv         your decisions
    ├── sheets/                                from "sheets"
    │   ├── <target>.pdf                       one page per object
    │   └── <target>.ecsv                      the numbers on the pages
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
   * - ``REVIEW``
     - Your decision about the object (``real``, ``unsure``), or empty
   * - ``TARGET``
     - ``primary`` or ``secondary``, if you clicked the object on the image
   * - ``JOINTFIT``
     - Columns of the neighbours fitted together with this object
   * - ``PIPEVER``
     - Version of this pipeline
   * - ``FIELDRA``, ``FIELDDEC``
     - Pointing from the raw header
   * - ``SETUP``, ``BINX``, ``BINY``
     - Disperser, slit and binning. In binned frames all columns and rows are those of the file
   * - ``ARCDT``
     - Minutes from the middle of the exposure to the arcs
   * - ``WAVEREF``
     - ``sky``: arc corrected with the frame's own sky lines; ``arc only``: no sky line was found
   * - ``ORDER2``
     - Wavelength (Å) beyond which light of the second order is possible (:ref:`setups`)
   * - ``ARCFILE``, ``GAIN``, ``RDNOISE``
     - Arc frame and detector constants used

2D frame
========

``<frame>_skysub.fits`` has the extensions ``SKYSUB``, ``VARIANCE``, ``SKY`` and ``MASK`` (1 = bad), in flat-fielded
electrons. Rows are spectral, and wavelength decreases with row.

Candidate tables
================

``reduced_2d/<frame>_candidates.ecsv`` lists every trace of the main search, including those not extracted, with its
significance ``z``, detection channel and position ``x_mid``.

``review/<frame>_candidates.ecsv`` is the list to review: the positive continuum traces of both searches. ``z_loop`` and
``z_joint`` are the significances in the main and the joint search. ``n_negative`` is the number of negative peaks in the
same frame that are at least as strong. ``z_image`` is the significance at a place given by the image, ``target`` your label. ``track`` holds the Legendre coefficients of the trace. ``flags`` lists the warnings and
``not_checked`` the checks that were impossible, for example the star check without an image. Warnings never remove a candidate.

Two header keywords describe the frame: ``REVSTAT`` (``none``, ``partial`` or ``complete`` review) and ``WARMDET`` (true if a warm
detector hides faint sources).

Figures
=======

* ``_spectra.png``: all extracted spectra with their errors
* ``_2d.png``: a strip of the 2D frame around each trace. Check that the trace follows the light.
* ``_arc.png``: arc and sky-line residuals. They should show no trend.
