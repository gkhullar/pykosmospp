.. _review_tutorial:

===============================
Tutorial: from frames to review
===============================

Four steps take a night to checked spectra: reduce, mark, save, apply. This page does them on a synthetic night, so that you can
compare your marks with the truth. It takes about 10 minutes, most of it computing.

.. code-block:: bash

    python scripts/practice_night.py practice/raw

This writes 15 raw frames (about 500 MB) with the headers of real KOSMOS frames.

1. Reduce
=========

.. code-block:: bash

    kosmos-reduce practice/raw --output-dir practice/reduced

The run ends with what it found and what to do next:

.. code-block:: text

    1 frames reduced, 1 need your review:
      science.0015       3 candidates,   3 undecided,  3 extracted (not reviewed)
    1. Open     .../practice/reduced/review/index.html
    2. Mark every candidate, then press "Save decisions" on each page
    3. Run      kosmos-reduce apply .../practice/reduced --decisions ~/Downloads

2. Mark
=======

Open ``review/index.html`` in a browser. It lists the frames and what is left to decide.

.. image:: /_static/review/index.png
   :alt: List of frames with the number of undecided candidates

Follow the link to the frame. Every candidate has a strip of the sky-subtracted frame that follows its own track, and its mean profile
across the strip. The strongest one, column 900, is obvious. Here are the other two, already marked:

.. image:: /_static/review/page_marked.png
   :alt: Column 1401 marked not real, column 1250 marked real

Both are straight, lie between the dashes and have *z* near 30. The significance does not separate them: the false one has the higher
value. The profile does.

* **Column 1401 is not real.** Its profile is about 3 pixels wide. The image of a point source is as wide as that of the bright source, here
  6 pixels, and nothing in the sky can be narrower. It has no spectral features. These are three hot columns.
* **Column 1250 is real.** Its profile is as wide as that of the bright source, and it has an emission line at row 2130.

On real frames also ask:

* Does the line continue along most of the strip? Light in one short stretch is often a residual of a sky line.
* Is there a white band beside it? A dark and a white band together often come from the sky subtraction.
* Does another exposure show it? A source keeps its place relative to the other objects, a defect keeps its column.
* What do the warnings say? They describe, and remove nothing (:ref:`review`).

*Unsure* is a valid answer: the candidate stays on the list. *Same as* is for a second track on the light of another candidate.

3. Save
=======

Press **Save decisions** at the bottom of the page. The browser puts ``science.0015_decisions.csv`` in your downloads folder. With more
frames, do this on every page.

4. Apply
========

.. code-block:: bash

    kosmos-reduce apply practice/reduced --decisions ~/Downloads

.. code-block:: text

    1 frames reduced, none needs review.
      science.0015       3 candidates,   0 undecided,  2 extracted (reviewed)

The spectrum at column 1401 is gone; ``spectra_1d`` holds columns 900 and 1250. The headers of both say ``REVIEW = 'real'``, and the
decisions are kept in ``review/`` so that a later reduction uses them again.

What was in the frame
=====================

.. list-table::
   :header-rows: 1
   :widths: 18 40 42

   * - Column
     - Put in
     - Measured
   * - 900
     - source, S/N 8 per pixel
     - S/N 7.9, column 900.0
   * - 1250
     - source, S/N 0.5 per pixel, line at 6800 Å
     - S/N 0.46, column 1250.1
   * - 1400--1402
     - 5 electrons per pixel in every row
     - column 1401.0, *z* = 33.8

With an image of the field you can also click your targets on the sky (:ref:`image_sources`).
