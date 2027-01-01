.. _changelog:

===========
What Is New
===========

Version 0.6.0 (December 2026)
=============================

Includes everything listed under 0.4.0 and 0.5.0, which were not released separately.

**New**

* ``kosmos-reduce sheets``: one PDF per target with a page per object: spectra, sky image with the slit, magnitudes, colours from image and
  spectrum, and the public DESI spectrum (:ref:`object_sheets`)
* A check whether a spectrum has more light than the image shows at its place, on the sheets and review pages
* :ref:`What pyKOSMOS++ takes from PypeIt <from_pypeit>`, and the numbers of both codes side by side in the :ref:`comparison <comparison>`
* Experimental: ``kosmos-reduce stack``: repeated exposures are aligned, searched and reviewed together, and marked objects are extracted from every frame
  into one spectrum (:ref:`stacking`)

**Corrected**

* The slit was placed on wrong objects if the telescope pointed more than 21 arcsec from the middle of the slit
* Galaxies looked green where one survey image has a gap; that band is now taken from the previous data release
* The flux of faint objects scattered more than their errors, because the sky under an object was interpolated from two single columns. It
  now uses up to 15 columns on each side
* The sky level beside an object was a median, which lies slightly below the mean of the counts. Faint spectra were a little too bright

Version 0.5.0 (not released separately)
=======================================

**New**

* Blue grism with the 2.05-high slit, unbinned and binned 2×2; red grism with the 2.10-ctr slit (:ref:`setups`)
* Arcs taken one lamp at a time
* The target name follows the telescope position
* The review page shows set-up, binning and arcs

**Changed**

* A flat far more saturated than the others of the night is left out
* Red frames without an order-blocking filter are marked

Version 0.4.0 (not released separately)
=======================================

**New**

* Review in four steps: every run ends with what to do next, and ``kosmos-reduce apply`` carries out your marks. There is a
  :ref:`tutorial <review_tutorial>` on a synthetic night
* Click your targets on the sky image; objects that the image shows on the slit are candidates too (:ref:`details <image_candidates>`)
* Warnings for defective columns, shared light, bright stars and a warm detector
* ``kosmos-reduce inventory`` lists and sorts nights of raw data

**Corrected**

* ``kosmos-reduce calibrate`` and ``--validate-only`` failed
* A repeated reduction could leave older spectra in the folder
* The slit could be drawn at a wrong angle on faint fields

**Changed**

* All bias frames of a night are used, each levelled on its own overscan
* A set-up that was not tested stops with a message

Version 0.3.0
=============

The pipeline was rebuilt so that it runs from raw frames to 1D spectra on real KOSMOS data.

**New**

* Detector calibration with overscan, pedestal and saturated-flat handling (:ref:`algorithm_calibration`)
* Object finding and sky subtraction in one loop, tested by injecting artificial sources
  (:ref:`algorithm_trace_detection`)
* A wavelength solution for every trace, corrected with night-sky lines (:ref:`algorithm_wavelength_fitting`)
* ``kosmos-reduce identify``: match traces to Legacy Surveys images (:ref:`slit_identification`)
* A second search for faint sources against the detector's column structure, and a page to decide which candidates are real
  (:ref:`review`)
* The slit can be matched to your own images as well (:ref:`image_sources`)
* Joint extraction of close neighbours, and combination of exposures (:ref:`faint_neighbours`)
* ``--science`` to reduce selected frames

**Corrected**

* Gain (1.4 → 0.6 e⁻/ADU), read noise (3.7 → 6.3 e⁻) and spatial scale (0.29 → 0.259 arcsec/pixel). Errors from earlier
  versions are too small.
* The bias level was counted as photon noise.
* Extraction weights did not follow Horne (1986).
* Sky lines and nearby sources could be mistaken for the target.
* The lamp templates the pipeline needs were missing from the repository.
* ``kosmos-reduce calibrate`` could not be started.

**Changed**

* The output layout is new (:ref:`output_products`). Quality grades and YAML reports are no longer written.
* ``PipelineRunner.run()`` returns ``FrameResult`` objects.

**Known limits**

* Only the low-resolution red setup has been tested, on two exposures from one night.
* No flux calibration.
* Dithered pairs are supported in the Python API only, and have not been tested on real dithered data.
* Part of the older test suite still fails; see
  `KNOWN_ISSUES.md <https://github.com/gkhullar/pykosmospp/blob/main/KNOWN_ISSUES.md>`_.

Earlier versions are described in `CHANGELOG.md <https://github.com/gkhullar/pykosmospp/blob/main/CHANGELOG.md>`_.
