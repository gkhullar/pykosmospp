.. _slit_identification:

================================
Which Object Is Which Trace?
================================

``kosmos-reduce identify`` compares the light along the slit with an image of the field. It finds where the slit was, then
gives the sky position of every trace.

.. code-block:: bash

    kosmos-reduce identify reduced/ --frame science.0001 --ra 150.0 --dec 2.0

``--ra`` and ``--dec`` are the approximate field centre in degrees. Within about 20 arcsec is enough.

Method
======

1. **Image.** A griz cutout (6.5 arcmin) is downloaded from the `Legacy Surveys <https://www.legacysurvey.org>`_ and kept in
   ``<reduced>/images``. Use ``--image`` for a local file instead.
2. **Observed profile.** The sky-subtracted frame is collapsed along the spectral axis, following the drift of the
   brightest trace.
3. **Model profiles.** The *r* image is sampled through a 2 arcsec slit at every position angle (2° steps), offsets up
   to 20 arcsec, and both directions.
4. **Match.** The normalised cross-correlation of the two profiles is computed for all positions along the slit. The five
   best distinct placements are refined in angle, offset and pixel scale.
5. **Identification.** Each trace column is converted to RA and Dec, and *griz* magnitudes are measured there.

The position angle in the FITS header is **not** used, so you can compare it with the result as an independent check.

Is the match right?
===================

The match is reported as *secure* if its correlation is above 0.7 and exceeds that of every different placement by more
than 0.08. Otherwise it is reported as *AMBIGUOUS*.

On 18 synthetic fields with many sources, 17 placements were recovered to better than 1 arcsec and called secure;
the other was wrong and correctly called ambiguous. None of 18 comparisons with the *wrong* field was called secure. A
slit with only one or two objects will usually be ambiguous.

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

The coordinates you give are sent to legacysurvey.org. If your target is confidential, use ``--image``. The server limits
the request rate; the command waits and retries when asked to.

From Python
===========

.. code-block:: python

    from pykosmospp.quality.slit_identify import identify_frame

    slit, objects = identify_frame("reduced", "science.0001", ra=150.0, dec=2.0)
    print(slit.pa, slit.correlation, slit.runner_up, slit.secure)
    print(slit.sky(1015.0))        # RA, Dec of any detector column
