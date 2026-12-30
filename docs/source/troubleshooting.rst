.. _troubleshooting:

===============
Troubleshooting
===============

Missing calibration or science data
===================================

The input directory needs ``biases/``, ``flats/``, ``arcs/`` and ``science/`` with at least 3, 1, 1 and 1 frames. Files must end in
``.fits`` or ``.fit``. The header keyword ``IMAGETYP`` decides the type:

.. code-block:: bash

    fitsheader -k IMAGETYP data/*/*.fits

Configuration file or arc template not found
============================================

Install from a clone with ``pip install -e .``. A regular ``pip install .`` does not include ``config/`` and ``resources/``.

"Arc does not match the template"
=================================

The arc is compared with Ne + Ar + Kr in the low-resolution red setup. Another disperser, slit position or lamp set will fail.
For those, call :func:`pykosmospp.wavelength.arc.fit_arc` with ``lamps``, ``grating`` and ``arm``; this has not been tested.

An object is missing
====================

1. Look for it in ``reduced_2d/<frame>_candidates.ecsv``. If it is there, lower ``extraction.min_z``.
2. If it is not, add its position to ``findobj.manual``.
3. If it is close to a brighter object, extract both together: :ref:`faint_neighbours`.

A trace is not real
===================

Single frames contain column structure that looks like faint continuum. Check that the trace appears in another exposure and
has a counterpart in an image (:ref:`slit_identification`). Raise ``extraction.min_z`` to remove it.

Narrow spikes in the spectrum
=============================

* The same wavelength in all objects: residuals of a sky line. Compare with the ``sky`` column.
* One exposure only: a missed cosmic ray. Combine exposures with :func:`pykosmospp.extraction.deblend.coadd`.

The slit match is ambiguous
===========================

There are too few objects on the slit, or the field centre is off by more than about 20 arcsec. Check ``--ra`` and ``--dec`` (degrees, not
hours). Compare the position angle with the header.

Legacy Surveys answers 429
==========================

Too many requests. The command waits and retries. If it still fails, try later, or download the image yourself and pass
``--image``.

LaTeX errors in figures
=======================

The figures use LaTeX text. Install a TeX distribution (TeX Live, MacTeX) including ``dvipng`` and ``cm-super``.

Reporting a problem
===================

Open an `issue <https://github.com/gkhullar/pykosmospp/issues>`_ with the full error message, the version
(``pip show pykosmospp``) and the log (``--log-file run.log``).
