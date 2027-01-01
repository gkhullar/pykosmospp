.. _stacking:

===================
Repeated Exposures
===================

.. warning::

   Experimental until version 1.0. On real nights, stacks have shown wrong sky images and tracks that do not follow an object. Use the single
   frames (:ref:`object_sheets`) for science.

A source too faint for one exposure can be found, judged and extracted on the stack of several.

.. code-block:: bash

    kosmos-reduce data/ --output-dir reduced/      # every frame on its own, as always
    kosmos-reduce stack reduced/                   # stacks and their review pages in reduced/stacks/
    kosmos-reduce apply reduced/stacks/ --decisions ~/Downloads

Mark a stack like a frame (:ref:`review`). The products of the single frames are not changed.

Which frames are stacked
========================

Frames belong together if target, set-up and slit angle agree and the telescope moved by at most ``strip_tolerance`` (1") **across** the
slit. A larger step across the slit shows another strip of the sky; those frames form their own stack, and the page says how far away they are.

An ABBA pattern is not needed: any steps along the slit work, in any order. Two or more positions help to tell sources from
detector defects, because only sources move with the telescope.

The shift along the slit comes from the first of these that is available:

1. objects that both frames show clearly;
2. the slit of both frames on the sky image, if both matches are secure;
3. the telescope position in the header.

If it differs from the header by more than ``max_disagreement`` (1"), the page says so. The telescope can drift by several arcsec
between long exposures without a trace in the header.

``stacks/groups.csv`` lists groups and shifts. To change them, edit a copy: another name in ``group`` regroups a frame, an empty one leaves
it out. Then run ``kosmos-reduce stack reduced/ --groups my_groups.csv``.

How frames are combined
=======================

* Sky-subtracted frames are moved by whole columns and averaged.
* Each frame has **one** weight, signal over variance. Its signal is the exposure time, corrected with common objects (clouds, slit
  losses). Weights that follow the noise of single pixels would bias faint light.
* Masked pixels are left out. Pixels more than 6 sigma above the median of three or more frames, or above the fainter of two, count as cosmic rays.
* Variances are propagated. Frames that add less than 10% are named on the page.

The joint search and all warnings then run on the stack (:ref:`review`). Objects extracted from single frames are listed as well.

What the page shows
===================

.. list-table::
   :header-rows: 1
   :widths: 28 36 36

   * - Strip
     - A source is
     - A detector defect is
   * - ``SKY STACK``: all frames, aligned on the sky
     - brightest
     - spread over several places
   * - ``POSITION A``, ``B``, ...: frames of one telescope position
     - in every position
     - often in one only
   * - ``DETECTOR``: all frames, nothing shifted
     - weaker than in the position beside it
     - as strong
   * - ``A MINUS B``: one position minus the other
     - bright, with dark copies at the distance between the positions
     - gone

Blue dots in ``A MINUS B`` mark where dark copies are expected. The card also gives the significance per position, and your marks on the single frames.
With one position only, defects cannot be separated from sources, and the page says so.

From marks to a spectrum
========================

Every object marked real is extracted from **each** frame at its own column, with the wavelengths of that frame, and the spectra are then
averaged with one weight per frame. Where a frame alone shows the object clearly, its own trace is used. Otherwise place, track and width come
from the stack, and the object is kept out of the sky fit of that frame, which would otherwise take part of its light.

``stacks/spectra_1d/`` holds the combined spectra, ``stacks/frames/`` the frames extracted this way. Flux is electrons per spectral pixel in the average
exposure; ``n_frames`` counts the frames behind each value. The header lists frames, shifts and review state (``STACKFR``, ``SHIFTS``, ``REVSTAT``).

How well it works
=================

Artificial sources were added to four real 1800 s frames at two positions (``scripts/stack_recovery.py``).

* **Finding:** 12 of 12 sources with a signal-to-noise ratio of 20 per frame are listed on the stack. The single frames list 42 of 48.
* **Spectra:** the signal-to-noise ratio is at least 90% of the ideal. The *level* of a faint continuum is uncertain by about 5 electrons per row, because the sky has
  structure along the columns: about 15% for these faint sources, 5% for sources three times brighter, 2% for ten times. The errors in the files do not include this.
* **Steps matter:** frames without steps along the slit all have the same column structure, and the search gains little from stacking them. Move the telescope
  by at least 10" along the slit between exposures.

Settings: section ``coadd2d`` in :doc:`../user_guide/configuration`. Nights and set-ups are never mixed.
