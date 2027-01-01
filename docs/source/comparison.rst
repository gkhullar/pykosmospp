.. _comparison:

===================================
Comparison with pyKOSMOS and PypeIt
===================================

pyKOSMOS++ is built on `pyKOSMOS <https://github.com/jradavenport/pykosmos>`_, which was made for bright targets and works well
on them. This page shows where faint targets need more, and where they do not. Its structure and many of its methods come from
PypeIt: see :ref:`from_pypeit`.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Question
     - pyKOSMOS 0.3.8.1
     - pyKOSMOS++
   * - Bright source: is the trace right?
     - Yes
     - Yes
   * - Trace of a source at S/N\ :sub:`opt` = 60
     - 15 of 48 right, **given** the position
     - 44 of 48 right, position not given
   * - Is there a faint source?
     - Not a feature: ``trace`` always returns a trace
     - 37 of 40 listed at S/N\ :sub:`opt` = 30, with false candidates
   * - S/N of the spectrum between sky lines
     - Similar, with wide sky windows
     - Similar
   * - S/N of the spectrum on sky lines
     - **Better**
     - Worse
   * - Quoted errors
     - 3–7 times too small
     - 1.3–1.4 times too small

How it was tested
=================

All tests use two real 1800 s exposures (low resolution, red, 2 arcsec slit). pyKOSMOS receives the same frames
as our own code: flat-fielded, in electrons, with cosmic rays already replaced, and cropped to the slit. Artificial sources are
added to empty parts of the slit, with the curved shapes of real traces. Their strength is S/N\ :sub:`opt`, the
signal-to-noise of the whole spectrum for a perfect extraction. S/N\ :sub:`opt` = 64 is a median of about 1 per spectral pixel.

pyKOSMOS traces and extracts with `specreduce <https://specreduce.readthedocs.io>`_ (here 1.4.1). Tracing in the current
version, 1.9.0, differs only in how it handles masked pixels.

Without a position, what does pyKOSMOS follow?
==============================================

``pykosmos.trace(image)`` returns a smooth trace even if no position is given. On these frames it is 92–96 pixels (rms)
away from the brightest object. To see what it follows, we ran it three times: on the frame, on the frame with **every known object
erased**, and on the **sky model alone**, which contains no object. pyKOSMOS++ gets the same frame, also without a position.

.. figure:: _static/comparison/no_position.png
   :alt: pyKOSMOS++ trace on the brightest object; pyKOSMOS traces of the observed frame, the frame without objects, and the sky model, all with the same bumps

   Dashed: pyKOSMOS++, on the brightest object. The same bumps appear in pyKOSMOS without any object. The trace of the observed frame correlates with that of the sky model at
   r = 0.90 and 0.95, and with that of the erased frame at r = 0.82 and 0.89.

The reason is in the method. ``trace`` splits the frame into 20 blocks of rows, adds up each block, and fits **one Gaussian plus a
constant across the whole slit**. It then draws a spline through the 20 centres. Sky light covers the whole slit and is brighter than
the object, so the best single Gaussian describes the sky.

.. figure:: _static/comparison/one_block.png
   :alt: Left, light along the slit in one block with a very broad fitted Gaussian. Right, trace error against object brightness

   *Left*: one block. The fitted Gaussian is wider than 13,000 pixels in every block; the slit has 1234. Its centre (dotted) is
   the centre of the sky light, not of an object. *Right*: the brightest object made artificially brighter. At 30 times its real
   brightness, pyKOSMOS follows it to 0.2 pixels. Black: pyKOSMOS++ at the real brightness.

.. list-table:: Trace error of the brightest object (pixels rms, no position given)
   :header-rows: 1

   * - Brightness multiplied by
     - 1
     - 3
     - 10
     - 30
     - 100
   * - pyKOSMOS, frame 1
     - 96
     - 76
     - 9.9
     - 0.09
     - 0.09
   * - pyKOSMOS, frame 2
     - 92
     - 81
     - 30
     - 0.19
     - 0.20
   * - **pyKOSMOS++, frame 1 / frame 2**
     - **0.09 / 0.20**
     - not run
     - not run
     - not run
     - not run

pyKOSMOS errors are distances to the pyKOSMOS++ trace of the real frame. At 100 times the brightness both codes must agree with the true
trace, and they agree with each other to 0.09 and 0.20 pixels. That is the error given for pyKOSMOS++.

So "follows the sky" means: **it fits the uneven illumination of the slit by the sky.** The objects do pull on the fit, which is why
the curves are not identical. For a star tens of times brighter than this galaxy the method works, with no position needed.

More blocks do not help: with ``nbins=55``, the error is 127 and 91 pixels.

With a position
===============

Always give pyKOSMOS a position and a window: ``trace(image, guess=917, window=20)``. The brightest object is then traced to 0.3 and
3.1 pixels in the two frames. Fainter objects are harder, because the sky still slopes inside the window:

.. figure:: _static/comparison/real_objects.png
   :alt: Straightened 2D strips of five real objects with pyKOSMOS traces drawn on them

   Five real objects in one exposure, with positions given. The strips follow our trace, so an object on it is a
   horizontal line. Subtracting our sky model first (dashed) repairs most pyKOSMOS traces.

Artificial sources, whose true trace is known, give the statistics:

.. figure:: _static/comparison/tracing.png
   :alt: Percentage of traces right to 2 pixels against signal-to-noise, for this pipeline and pyKOSMOS

   Traces within 2 pixels (rms) of the truth; 48 sources per point, 68% intervals. pyKOSMOS is given the true position and a
   ±20 pixel window, and 8 blocks, which did better than 20 for faint sources.

.. list-table:: Traces right to 2 pixels, of 48
   :header-rows: 1

   * - S/N\ :sub:`opt`
     - 30
     - 60
     - 125
     - 250
     - 500
     - 1000
   * - Peak of the source / sky
     - 5%
     - 10%
     - 21%
     - 41%
     - 82%
     - 165%
   * - pyKOSMOS++, no position given
     - 39
     - 44
     - 47
     - 48
     - 48
     - 48
   * - pyKOSMOS, position given
     - 5
     - 15
     - 14
     - 27
     - 33
     - 46
   * - pyKOSMOS, position given, our sky subtracted first
     - 1
     - 14
     - 33
     - 46
     - 47
     - 48

Most of the gain at medium brightness therefore comes from the sky model. At low brightness the likely reason is that we use the curve of a bright trace
instead of fitting each source freely.

Finding faint sources
=====================

pyKOSMOS traces what you point at; it does not test whether something is there. pyKOSMOS++ lists candidates, and
:ref:`you decide <review>` which are real.

.. figure:: _static/comparison/detection.png
   :alt: Percentage of artificial sources listed, against signal-to-noise

   Artificial sources whose position is unknown to the code; 40 per point, 68% intervals.

At S/N\ :sub:`opt` = 30, 37 of 40 are listed; the :ref:`joint search <joint_search>` doubles what the main search finds. The price is false candidates.
With nothing added, the two frames list 13 and 12 candidates besides the extracted objects. Sources parallel
to the detector columns remain hard: 6 of 8 are listed at S/N\ :sub:`opt` = 30.

Extraction
==========

Both codes were given the true trace.

.. figure:: _static/comparison/extraction.png
   :alt: Signal-to-noise per pixel relative to this pipeline, and ratio of real scatter to quoted errors

   Median of 24 sources per point. *Wide sky windows*: ``apwidth=8, skysep=16, skywidth=14``.

.. list-table:: The same results in numbers (medians)
   :header-rows: 1

   * - S/N\ :sub:`opt` of the source
     - 60
     - 125
     - 250
     - 500
   * - S/N per pixel between sky lines: pyKOSMOS++
     - 0.77
     - 1.52
     - 2.96
     - 5.85
   * - pyKOSMOS, wide sky windows
     - 0.97
     - 1.49
     - 2.76
     - 5.43
   * - pyKOSMOS, default settings
     - 0.68
     - 0.96
     - 1.62
     - 3.14
   * - S/N per pixel on sky lines: pyKOSMOS++
     - 0.34
     - 0.67
     - 1.31
     - 2.57
   * - pyKOSMOS, wide sky windows
     - 0.59
     - 0.90
     - 1.57
     - 2.98
   * - pyKOSMOS, default settings
     - 0.54
     - 0.75
     - 1.22
     - 2.20
   * - Real scatter / quoted error: pyKOSMOS++
     - 1.42
     - 1.41
     - 1.37
     - 1.31
   * - pyKOSMOS, wide sky windows
     - 5.48
     - 5.03
     - 4.02
     - 2.99
   * - pyKOSMOS, default settings
     - 7.02
     - 6.81
     - 6.03
     - 4.71

* **Depth is not improved.** With wide sky windows, pyKOSMOS is within 10% of our S/N between sky lines, and better at the
  faintest point. On sky lines it is 1.2 to 1.7 times better, because sky measured beside the object removes line residuals that our global sky
  model leaves. This is an open issue here.
* **The default sky windows cost S/N**: they are only 3 pixels wide.
* **Errors are the real gain.** pyKOSMOS computes its error after the sky is subtracted and leaves the noise of the sky out
  (its source says ``sigB = 1 ... not available yet``). For faint sources the sky is most of the noise.

.. warning::

   In pyKOSMOS 0.3.8.1, ``skysep`` is measured from the **centre of the trace**, although its documentation says from the
   aperture. A small value puts the sky windows on the object. For a source of 6 pixels FWHM without noise,
   ``apwidth=10, skysep=3, skywidth=2`` returns only 15% of the flux; the defaults return 84%. Keep ``skysep`` larger than
   ``apwidth``.

Limits of this comparison
=========================

* Two exposures of one field in one night. The thresholds of the joint search were chosen on the same frames.
* The artificial sources are smooth and curve like real traces of this field, which suits our method.
* We wrote both the pipeline and the test. The script is public, so please check it.
* Measured at version 0.3. Since 0.6 the sky under objects is estimated differently for extraction; the extraction numbers were not repeated.

.. _from_pypeit:

What comes from PypeIt
======================

`PypeIt <https://pypeit.readthedocs.io/en/stable/>`_ does not support KOSMOS, so no PypeIt code runs here and there is **no numerical
comparison** with it. Its documentation (3.0.1) was the model for the steps, the names of the settings and many choices. Before each feature
we check its latest release.

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Step
     - Taken from PypeIt
     - Changed for KOSMOS and faint targets
   * - Order of finding objects
     - Sky, find, mask the objects, sky again, find again
     - Repeated until the list is stable (at most 3 rounds)
   * - Detection
     - S/N of the collapsed slit, smoothed, above ``snr_thresh``; available as ``detection_mode: pypeit``
     - Default ``bank``: filters of several widths and drifts, threshold 5 instead of 10; a second, joint search for faint neighbours
   * - Tracing
     - Legendre fit with ``trace_npoly``, ``trace_maxdev``, ``trace_maxshift``; a reference trace for faint objects (``use_std_trace``)
     - The reference is the brightest object of the same frame; no standard star is needed
   * - Sky model
     - B-spline in wavelength over the whole slit (``bspline_spacing``), fitted to the tilted lines without rectifying the frame
     - Finer knots (0.3 instead of 0.6), illumination of each column
   * - Optimal extraction
     - Horne weights with a measured profile
     - Close neighbours are fitted together
   * - User choices
     - Positions by hand (``manual``, same syntax), then run again
     - Marks on a page with the sky image, then ``kosmos-reduce apply``
   * - Known positions
     - Slit-mask objects that were not detected are extracted at their expected place
     - Expected places come from an image; such objects are listed first, extracted when marked
   * - Repeated exposures
     - Shifts, weights and 2D stacks as a separate step; constant weights at low S/N for 1D
     - Objects are found on the stack, but extracted from each frame (experimental)

Not taken over: flexure from sky-line templates, telluric correction, flux calibration with standard stars.

Reproduce it
============

You need a reduced data set of your own with a few traced objects:

.. code-block:: bash

    pip install pykosmos
    python scripts/compare_pykosmos.py run data/ reduced/ results/
    python scripts/compare_pykosmos.py plot results/ figures/

The full run takes 10 to 20 minutes on 8 cores. All numbers on this page are written to ``results/summary.json``. Details:
`report of feature 003
<https://github.com/gkhullar/pykosmospp/blob/main/specs/003-joint-detection-review/report.md>`_.
