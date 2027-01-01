.. _slit_identification:

================================
Which Object Is Which Trace?
================================

``kosmos-reduce identify`` matches the light along the slit to an image of the field, and gives the sky position of every
trace.

.. code-block:: bash

    kosmos-reduce identify reduced/ --frame science.0001 --image-source legacy
    kosmos-reduce identify reduced/ --frame science.0001 --image my_r_band.fits
    kosmos-reduce identify reduced/ --frame science.0001 --image tonight/

The field centre is read from the header of the science frame. Within about 20 arcsec is enough; override it with ``--ra``
and ``--dec`` (degrees). To match every frame during the reduction, set the image in the configuration file instead.

.. _image_sources:

Choosing the image
==================

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ``identify.image_source``
     - Image
   * - ``none`` (default)
     - No image and no slit match
   * - ``legacy``
     - Cutout in *griz* (6.5 arcmin), downloaded from the `Legacy Surveys <https://www.legacysurvey.org>`_ and kept in
       ``<reduced>/images``
   * - ``file``
     - One FITS file, ``identify.image_path``: an image or a cube
   * - ``directory``
     - All FITS files in ``identify.image_path``, for example one per filter. Files in the same filter are averaged.

Your own images may have any orientation and pixel scale if they have a WCS. They must cover the field centre; ideally they
cover the whole slit (about 5 arcmin). Filters are read from ``FILTER`` or ``BAND``, zeropoints from ``MAGZERO``,
``MAGZP`` or ``PHOTZP``. Without a zeropoint, no magnitudes are given.

An image **without WCS** also works, one file only, if you set ``identify.image_pixscale``. The slit is matched, but the
angle is relative to the image and no sky positions are given.

Method
======

1. **Image.** Every source is put on one grid: north up, 0.262 arcsec pixels.
2. **Observed profile.** The sky-subtracted frame is collapsed along the spectral axis, following the drift of the
   brightest trace.
3. **Model profiles.** The *r* image (or the nearest filter available) is sampled through a 2 arcsec slit at every position angle (2° steps), offsets up
   to 20 arcsec, and both directions.
4. **Match.** The normalised cross-correlation of the two profiles is computed for all positions along the slit. The five
   best distinct placements are refined in angle, offset and pixel scale.
5. **Identification.** Each trace column is converted to RA and Dec, and magnitudes are measured there.

The position angle in the FITS header is **not** used, so it is an independent check. Only if this match is not secure
(faint fields) is the search repeated with angle and direction fixed by the header (up to 75 arcsec along the slit): detector columns increase towards
position angle ``OBJANGLE`` + 90 degrees.

Is the match right?
===================

The match is reported as *secure* if its correlation is above 0.7 and exceeds that of every different placement by more
than 0.08. Otherwise it is reported as *AMBIGUOUS*.

On 18 synthetic fields with many sources, 17 placements were right to better than 1 arcsec and called secure; the other was
wrong and called ambiguous. None of 18 comparisons with the *wrong* field was called secure. A slit with only one or two
objects is usually ambiguous.

Also check that:

* red objects in the image have red spectra;
* the angle agrees with the header;
* every exposure gives the same placement.

Outputs
=======

* ``spectra_1d/<frame>_objects.ecsv``: column, RA, Dec, offsets and magnitudes. The slit solution is in the metadata.
* ``diagnostic_plots/<frame>_slit_identification.png``: the whole slit on a colour image, and a thumbnail of each object.

``--extra-column 890`` marks an additional detector column, for example a faint trace that was not extracted.

Privacy
=======

Only ``legacy`` uses the network: it sends the field centre to legacysurvey.org. If your target is confidential, use your
own image. ``--ra`` and ``--dec`` without any image option also mean ``legacy``. The server limits
the request rate; the command waits and retries when asked to.

From Python
===========

.. code-block:: python

    from pykosmospp.quality.slit_identify import identify_frame

    slit, objects = identify_frame("reduced", "science.0001", image="my_r_band.fits")
    print(slit.pa, slit.correlation, slit.runner_up, slit.secure)
    print(slit.sky(1015.0))        # RA, Dec of any detector column
