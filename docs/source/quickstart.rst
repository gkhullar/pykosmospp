.. _quickstart:

Quick Start
===========

1. Install
----------

.. code-block:: bash

    git clone https://github.com/gkhullar/pykosmospp.git
    cd pykosmospp
    pip install -e .

Keep the ``-e``. The figures need LaTeX. See :doc:`installation`.

2. Organise the data
--------------------

.. code-block:: text

    data/
    ├── biases/     at least 3
    ├── flats/      at least 1
    ├── arcs/       at least 1 (Ne + Ar + Kr)
    └── science/    at least 1

Frames are classified by the header keyword ``IMAGETYP``.

3. Reduce
---------

.. code-block:: bash

    kosmos-reduce data/ --output-dir reduced/

This takes about a minute per science frame. There is one 1D spectrum per object in ``reduced/spectra_1d``.

4. Check
--------

Look at the figures in ``reduced/diagnostic_plots``:

* ``_2d.png``: does each trace follow the light?
* ``_arc.png``: are the wavelength residuals small and without a trend?
* ``_spectra.png``: do the spectra look sensible?

5. Find out what you observed
-----------------------------

.. code-block:: bash

    kosmos-reduce identify reduced/ --frame science.0001 --image-source legacy

This finds the object behind each trace on a Legacy Surveys image. Use ``--image`` for your own (:ref:`slit_identification`).

6. Look for faint objects
-------------------------

Every run ends with these steps. Practise them on a synthetic night: :ref:`review_tutorial`.

1. Open ``reduced/review/index.html`` and mark the candidates of each frame.
2. Press *Save decisions* on each page.
3. Run ``kosmos-reduce apply reduced/ --decisions ~/Downloads``.

7. Use the spectrum
-------------------

.. code-block:: python

    from astropy.table import Table
    import matplotlib.pyplot as plt

    t = Table.read("reduced/spectra_1d/science.0001_x0917.fits")
    ok = t["good"]
    plt.plot(t["wavelength"][ok], t["flux"][ok])
    plt.show()

Fluxes are electrons per pixel, not flux-calibrated. Scale them to photometry or a standard star.

Next steps
----------

* :doc:`user_guide/output_products`: every column and keyword
* :doc:`user_guide/configuration`: find fainter objects
* :doc:`algorithms/optimal_extraction`: separate close neighbours and combine exposures
* :doc:`troubleshooting`
