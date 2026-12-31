.. _configuration:

=============
Configuration
=============

Copy the whole of ``config/kosmos_defaults.yaml``, edit it, and pass it with ``--config``. The pipeline uses these settings:

.. list-table::
   :header-rows: 1
   :widths: 38 17 45

   * - Setting
     - Default
     - Meaning
   * - ``detector.gain``
     - 0.6
     - e⁻/ADU
   * - ``detector.readnoise``
     - 6.3
     - e⁻
   * - ``detector.saturate``
     - 255000
     - Raw saturation of science frames (ADU)
   * - ``detector.by_binning``
     - 2x2: gain 0.55, readnoise 5.6
     - Values that replace those above for binned frames. All other settings in pixels are detector pixels and are converted
   * - ``detector.flat_saturate``
     - 235000
     - Flats are not used above this level (ADU, bias subtracted)
   * - ``calibration.cosmic_rays.*``
     - 4.5, 5.0, 4
     - See :ref:`algorithm_cosmic_ray_detection`
   * - ``findobj.snr_thresh``
     - 5.0
     - Threshold for confirming a candidate
   * - ``findobj.find_fwhm``
     - [3, 5, 8, 12]
     - Kernel widths (pixels)
   * - ``findobj.max_drift``
     - 20
     - Maximum trace drift, end to end (pixels)
   * - ``findobj.maxnumber_sci``
     - 10
     - Maximum number of objects
   * - ``findobj.manual``
     - []
     - Positions to extract regardless, as ``"spat:spec:fwhm"`` (PypeIt syntax)
   * - ``skysub.bspline_spacing``
     - 0.3
     - Sky-model knot spacing (rows)
   * - ``skysub.illum_columns``
     - null
     - Per-column illumination term. Null means on for single frames, off for A−B. See
       :ref:`straight_traces`.
   * - ``extraction.min_z``
     - 15
     - Extract continuum traces above this significance
   * - ``extraction.aperture_width``
     - 24
     - Full width (pixels)
   * - ``joint.enabled``
     - true
     - Second search for faint sources (:ref:`joint_search`)
   * - ``joint.snr_thresh``
     - 5.0
     - List joint-search peaks above this significance
   * - ``joint.mask_z``
     - 25
     - Traces above this are masked while the joint search looks for faint ones
   * - ``joint.default_drift``
     - 17
     - Drift assumed if no bright trace gives the curve (pixels, end to end)
   * - ``review.enabled``
     - true
     - Write a review page for every frame (:ref:`review`)
   * - ``review.blind``
     - false
     - Hide significances and warnings on the page
   * - ``evidence.defect_depth``
     - 0.03
     - Warn about a column this much below its surroundings in the flat
   * - ``evidence.overlap_share``
     - 0.3
     - Warn if a track shares its light with a stronger one over this part of the frame
   * - ``evidence.star_radius``
     - 11
     - Warn within this distance (arcsec) of a saturated star in the image
   * - ``coadd2d.offsets``
     - auto
     - Shifts between repeated exposures: ``auto`` (common objects, then the image, then the header) or ``header`` (:ref:`stacking`)
   * - ``coadd2d.weights``
     - auto
     - ``auto`` (signal over variance of each frame) or ``uniform``
   * - ``coadd2d.strip_tolerance``
     - 1.0
     - Steps across the slit up to this size (arcsec) still show the same strip of sky
   * - ``coadd2d.max_disagreement``
     - 1.0
     - Tell the observer if measured and header shift differ by more (arcsec)
   * - ``image_candidates.enabled``
     - true
     - List objects that the image shows on the slit (:ref:`details <image_candidates>`)
   * - ``image_candidates.min_expected_z``
     - 3.0
     - List an image object if it should reach this significance
   * - ``image_candidates.companion_share``
     - 0.25
     - Always list a neighbour (within 40 pixels) at least this bright compared with a detected object
   * - ``image_candidates.max_shift``
     - 15
     - Largest common correction of the predicted columns (pixels)
   * - ``image_candidates.star_radius``
     - 11
     - Ignore image peaks within this distance (arcsec) of a saturated star
   * - ``identify.image_source``
     - none
     - ``none``, ``legacy``, ``file`` or ``directory`` (:ref:`image_sources`)
   * - ``identify.image_path``
     - null
     - Your FITS file or directory
   * - ``identify.ra``, ``identify.dec``
     - null
     - Field centre in degrees; null reads the header of the science frame
   * - ``identify.layer``
     - ls-dr10
     - Legacy Surveys layer
   * - ``identify.image_pixscale``
     - null
     - arcsec per pixel, only for an image without WCS
   * - ``identify.image_zeropoint``
     - null
     - AB zeropoint, if the image header has none
   * - ``wavelength.poly_order``
     - 5
     - Chebyshev order of the arc solution

Finding fainter objects
=======================

Look at the review page and mark the real ones (:ref:`review`). Lowering ``extraction.min_z`` to 5--8 extracts every
weak candidate instead, including the false ones: the default of 15 was chosen on two frames, where everything above 17
was seen in both and most of what lay below was not.

Old setting names
=================

``trace_detection.min_snr``, ``expected_fwhm`` and ``max_traces`` still work, with a deprecation warning. The new names are
``findobj.snr_thresh``, ``find_fwhm`` and ``maxnumber_sci``.
