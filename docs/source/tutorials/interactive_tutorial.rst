.. _tutorial_notebook:

=============================
Interactive Tutorial Notebook
=============================

.. note::

   The notebook was written for v0.2 and calls the individual v0.2 functions. Use it as an introduction to the data. For
   science, use the pipeline (:doc:`../quickstart`).

`tutorial.ipynb <https://github.com/gkhullar/pykosmospp/blob/main/examples/tutorial.ipynb>`_ takes 15--20 minutes and covers:

* setup, configuration and the structure of KOSMOS FITS files;
* master bias and flat;
* wavelength calibration: line detection, catalogue matching, polynomial fit;
* trace detection by cross-correlation, and optimal extraction;
* signal-to-noise and quality grades;
* custom parameters and batch processing.

To run it, use your own KOSMOS data or the generated test data:

.. code-block:: bash

   git clone https://github.com/gkhullar/pykosmospp.git
   cd pykosmospp
   pip install -e ".[dev]" jupyter
   jupyter notebook examples/tutorial.ipynb
