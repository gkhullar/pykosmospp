.. _algorithm_trace_detection:

==================================
Object Finding and Sky Subtraction
==================================

Finding faint traces and subtracting the sky depend on each other, so they are done together
(:func:`pykosmospp.extraction.findobj_loop.find_objects_single`). The order follows PypeIt:

1. fit a preliminary sky model;
2. detect objects in the residual;
3. mask them and refit the sky;
4. detect again, and repeat until the list is stable (at most ``findobj.max_find_iter`` passes);
5. confirm candidates and fit their traces.

Geometry
========

Rows are the spectral axis and columns the spatial axis. **Wavelength decreases with increasing row.** A trace is a
column position as a function of row.

Sky model
=========

Sky lines are tilted and curved across the slit. The tilt is measured from the sky lines of the science frame itself;
the arc is the fallback. The sky is then one b-spline in tilt-corrected row, using every column that is not masked, plus
a per-column illumination term (single frames only). This samples the sky-line profile much more finely than single rows do.

.. warning::

   The illumination term also absorbs a source that stays in the same columns. In synthetic single frames, traces drifting
   less than about 3 pixels from end to end were missed even at S/N\ :sub:`opt` = 30. KOSMOS traces measured so far drift by
   10--19 pixels. If yours are straight, set ``skysub.illum_columns: false``; expect more false candidates.

Detection
=========

The residual is collapsed along the spectral axis in blocks and filtered with Gaussian kernels of several widths
(``findobj.find_fwhm``: 3, 5, 8 and 12 pixels). Trial slopes allow the trace to drift by up to ``findobj.max_drift``
pixels. The statistic *z* is the matched-filter signal-to-noise, rescaled by the measured off-source scatter.

Do not add much wider kernels without testing: a 20-pixel kernel merged two sources 26 pixels apart.

A second channel searches for isolated emission-line blobs without continuum. On single frames most of its
detections are sky residuals; they are listed in the candidate table but not extracted.

Which traces are extracted
==========================

Positive continuum traces with *z* of at least ``extraction.min_z`` (15), plus any in ``findobj.manual``. All others stay
in ``reduced_2d/<frame>_candidates.ecsv``. **Look at this table**: in one frame, a faint source and a systematic residual can
have the same *z*. Only independent exposures separate them (:ref:`faint_neighbours`).

Dithered pairs
==============

:func:`pykosmospp.extraction.findobj_loop.find_objects_ab` works on A−B differences and requires the
negative counterpart. The dither offset must be supplied; it is never guessed from the data. The command-line pipeline
reduces single frames only.

How it is tested
================

``kosmos-reduce injection-test`` adds artificial sources to synthetic or real frames and reports completeness, false
positives and position errors. The single-frame limit on real data is several times worse than on synthetic
frames, because additive column structure in the detector looks like faint continuum.
