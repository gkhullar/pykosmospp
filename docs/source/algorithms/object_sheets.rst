.. _object_sheets:

====================
One Sheet per Object
====================

``kosmos-reduce sheets`` writes one PDF per target, with one page per object:

.. code-block:: bash

    kosmos-reduce sheets reduced/
    kosmos-reduce sheets reduced/ --target J1234+5678 --no-desi

The files are ``reduced/sheets/<target>.pdf`` and a table with the same numbers, ``<target>.ecsv``. Objects you marked *not real* or *same*
are left out; those without a mark say "not reviewed".

What a page shows
=================

* **Left, black**: the spectrum in each frame, the best first. A feature in every frame is real; one in a single frame usually is not.
  Grey bands are strong sky lines and telluric absorption.
* **Left, blue**: the public DESI spectrum of the same object, if there is one, with its redshift. Orange lines mark spectral
  features at that redshift in all panels.
* **Right**: a 24 arcsec cutout with the slit and the object, and below it the whole slit.
* **In the cutout**: *r* magnitude and colours. "Spectrum" is the same colour measured on the APO spectrum.

Is it the right object?
=======================

The place on the sky follows from the :ref:`match of the slit to the image <slit_identification>`. Three checks are independent of it:

1. **Light.** Slit losses and clouds make a spectrum fainter than the image predicts, never brighter. If the brightest spectrum is more than
   2 mag too bright for its place, the placement is refused: no magnitudes and no DESI spectrum are given. For a single
   weak spectrum the page says "more light than the image shows".
2. **Colour** of the spectrum against that of the image.
3. **DESI**, if the object was observed.

The circle is orange if the match is secure and red if it is not.

Magnitudes and colours
======================

Magnitudes are total AB magnitudes from the Legacy Surveys catalogue (DR10, in the north DR9), or 1.25 arcsec apertures if the catalogue
has no source there. They are not corrected for Milky Way dust.

Colours of spectra need no flux calibration: counts are summed through the Dark Energy Camera filters, and one constant per set-up
stands for the response of the instrument.

.. list-table::
   :header-rows: 1

   * - Set-up
     - Colour
     - Error, S/N per pixel above 5
     - Error below 5
   * - red 2.0-low
     - *r−i*
     - 0.10
     - 0.30
   * - red 2.0-low
     - *r−z*, with 42% of the *z* band
     - 0.15
     - 0.45
   * - red 2.10-ctr
     - *r−z*, with 78% of the *z* band
     - 0.08, from two objects only
     - 0.24
   * - blue 2.05-high
     - *g−r*
     - 0.06
     - 0.18

DESI spectra
============

Spectra come from the Early Data Release and Data Release 1. The fibre must lie within 1 arcsec of the object. Only that spectrum is read from the
public file, not the whole file. Wavelengths are converted to air. The two spectra are **not** scaled to each other: compare lines and breaks, not shapes.

If you publish a DESI spectrum, follow the `DESI acknowledgment <https://data.desi.lbl.gov/doc/acknowledgments/>`_ (CC BY 4.0).

Network
=======

Catalogues and DESI spectra are requested only if the sky image comes from the Legacy Surveys (``identify.image_source: legacy``, or
``--image-source legacy``). The position of the field is sent to legacysurvey.org, and the file name of a spectrum to
data.desi.lbl.gov. Answers are kept in ``reduced/images/``.
