.. _cli_reference:

=============
CLI Reference
=============

Reduce science frames
=====================

.. code-block:: bash

    kosmos-reduce INPUT_DIR --output-dir reduced/

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Meaning
   * - ``--output-dir DIR``
     - Where products are written (default ``./reduced``). Existing products are overwritten.
   * - ``--science STEM``
     - Reduce only this frame, e.g. ``science.0001``. Repeatable.
   * - ``--config FILE``
     - Configuration file (default ``config/kosmos_defaults.yaml``). It must be a complete copy of the default file.
   * - ``--max-traces N``
     - Limit the number of detected objects
   * - ``--validate-only``
     - Check that the input is complete, then stop
   * - ``--verbose``, ``--log-file FILE``
     - Logging

``--mode interactive`` and ``--overwrite`` are accepted but have no effect at present.

A frame takes about a minute. Frames are independent, so you can run several at once:

.. code-block:: bash

    kosmos-reduce data/ --output-dir reduced/ --science science.0001 &
    kosmos-reduce data/ --output-dir reduced/ --science science.0002 &
    wait

identify
========

Find the sky object behind each trace. See :ref:`slit_identification`.

.. code-block:: bash

    kosmos-reduce identify reduced/ --frame science.0001 --image-source legacy

Image options, which override the ``identify`` section of the configuration file:

* ``--image-source``: ``none``, ``legacy``, ``file`` or ``directory``
* ``--image PATH``: your own FITS file, or a directory of them
* ``--image-pixscale``: arcsec per pixel, for an image without WCS
* ``--ra``, ``--dec``: field centre in degrees
* ``--layer``: Legacy Surveys layer (default ``ls-dr10``)

``--extra-column COLUMN`` (repeatable) marks one more detector column.

review
======

Decide which candidates are real. See :ref:`review`.

.. code-block:: bash

    kosmos-reduce review reduced/ --frame science.0001 --image tonight/
    kosmos-reduce review reduced/ --frame science.0001 --decisions ~/Downloads/science.0001_decisions.csv
    kosmos-reduce review reduced/ --frame science.0001 --real 734 --not-real 1475

It rewrites the review page and accepts the same image options. ``--blind`` hides significances and warnings.

apply
=====

Reduce again with the decisions and clicks saved on the review pages. Frames without decisions are left alone. Older spectra of the
same frame are replaced.

.. code-block:: bash

    kosmos-reduce apply reduced/ --decisions ~/Downloads

stack
=====

Stack repeated exposures of the same strip of sky, search the stacks, and write their review pages to ``reduced/stacks/``. See :ref:`stacking`.
**Experimental** until version 1.0.

.. code-block:: bash

    kosmos-reduce stack reduced/
    kosmos-reduce stack reduced/ --groups my_groups.csv --only J1234_1
    kosmos-reduce apply reduced/stacks/ --decisions ~/Downloads --processes 3

``--processes`` sets how many frames are reduced at the same time (default 2, about 2 GB of memory each).

sheets
======

Write one PDF per target, with a page per object: spectra of all frames, sky image with the slit, magnitudes, colours, and the DESI spectrum if
there is one. See :ref:`object_sheets`.

.. code-block:: bash

    kosmos-reduce sheets reduced/
    kosmos-reduce sheets reduced/ --target J1234+5678 --no-desi --processes 4

The image options of ``identify`` also work here. By default the settings of the reduction are used.

inventory
=========

List the KOSMOS frames below a folder by night and set-up, and say which set-ups are supported.

.. code-block:: bash

    kosmos-reduce inventory raw/ --table exposures.csv
    kosmos-reduce inventory raw/ --sort sorted/      # links in biases/, flats/, arcs/ and science/, ready to reduce

If a target name such as ``J1234+5678`` does not fit the telescope position, the table shows the target that does; ``OBJNAME`` in the
products follows the position and ``OBJORIG`` keeps the name of the header. A frame labelled flat that lasts more than 10 minutes
without a lamp is taken as science.

calibrate
=========

Write a simple master bias and master flat only. The full reduction does not need this step and does not use its output.

.. code-block:: bash

    kosmos-reduce calibrate data/ --output-dir calibrations/

injection-test
==============

Measure the detection limit with artificial sources.

.. code-block:: bash

    kosmos-reduce injection-test --grid fast --output injection/

Use ``--real-frame``, ``--flat`` and ``--bias-dir`` to inject into your own data. See ``--help`` for all options.

Exit codes
==========

.. list-table::
   :widths: 10 90

   * - 0
     - Success
   * - 1
     - Calibration or science frames missing
   * - 2
     - Invalid input, or an unexpected error
   * - 3
     - Wavelength calibration failed
   * - 4
     - Trace error
   * - 5
     - Cancelled

A frame in which nothing is detected is not an error. The log says so, and the candidate table is still written.
