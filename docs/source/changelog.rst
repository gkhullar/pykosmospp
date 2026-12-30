.. _changelog:

===========
What Is New
===========

Version 0.3.0 (in development)
==============================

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
