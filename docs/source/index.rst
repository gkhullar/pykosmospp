.. pyKOSMOS++ documentation master file

pyKOSMOS++ Documentation
========================

**pyKOSMOS++** reduces longslit spectra from KOSMOS on the APO 3.5 m telescope, from raw frames to
wavelength-calibrated 1D spectra. It is built for faint galaxies, and developed with AI assistance from written
specifications (:doc:`spec_driven_development`).

It extends `pyKOSMOS <https://github.com/jradavenport/pykosmos>`_ by James R. A. Davenport, with Francisca Chabour Barra,
Azalee Bostroem and Erin Howard, and uses its arc line lists, extinction curves and standard-star catalogues.

**Author:** Gourav Khullar

.. image:: https://img.shields.io/badge/Python-3.10+-blue.svg
   :alt: Python Version
   :target: https://www.python.org/downloads/

.. image:: https://img.shields.io/badge/License-MIT-green.svg
   :alt: License
   :target: https://opensource.org/licenses/MIT

.. toctree::
   :maxdepth: 2
   :caption: User Guide
   :hidden:

   installation
   quickstart
   user_guide/cli
   user_guide/python_api
   user_guide/configuration
   user_guide/output_products

.. toctree::
   :maxdepth: 2
   :caption: Tutorials
   :hidden:

   tutorials/review
   tutorials/interactive_tutorial

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   :hidden:

   api/pipeline
   api/calibration
   api/wavelength
   api/extraction
   api/quality
   api/validation
   api/models

.. toctree::
   :maxdepth: 2
   :caption: Algorithms
   :hidden:

   algorithms/calibration
   algorithms/cosmic_ray_detection
   algorithms/trace_detection
   algorithms/optimal_extraction
   algorithms/wavelength_fitting
   algorithms/slit_identification
   algorithms/object_sheets
   algorithms/stacking

.. toctree::
   :maxdepth: 1
   :caption: Additional Resources
   :hidden:

   comparison
   spec_driven_development
   changelog
   troubleshooting
   contributing


Getting started
---------------

.. code-block:: bash

    git clone https://github.com/gkhullar/pykosmospp.git
    cd pykosmospp
    pip install -e .
    kosmos-reduce data/ --output-dir reduced/
    kosmos-reduce identify reduced/ --frame science.0001 --ra 150.0 --dec 2.0

Continue with :doc:`quickstart`. For requirements, see :doc:`installation`; allow 1--10 GB of disk space per night of data.

What it does
------------

1. **Calibrates** the detector: bias, overscan, scattered light, saturated flats, gain (:ref:`algorithm_calibration`)
2. **Masks cosmic rays** (:ref:`algorithm_cosmic_ray_detection`)
3. **Finds faint objects and models the sky** together, tested with artificial sources (:ref:`algorithm_trace_detection`)
4. **Extracts** each object with optimal weights and realistic errors, separates close neighbours and combines exposures
   (:ref:`algorithm_optimal_extraction`)
5. **Calibrates wavelengths** for each trace, corrected with night-sky lines (:ref:`algorithm_wavelength_fitting`)
6. **Identifies** each trace on a Legacy Surveys image (:ref:`slit_identification`)

Version 0.3 is a rebuild. See :doc:`changelog` for what changed and what has not been tested.

Citation
--------

Please cite pyKOSMOS++::

    @software{pykosmospp2025,
      author = {Gourav Khullar},
      title = {pyKOSMOS++: AI-Assisted Spectroscopic Reduction Pipeline for APO-KOSMOS},
      year = {2025},
      publisher = {GitHub},
      url = {https://github.com/gkhullar/pykosmospp}
    }

and the pyKOSMOS it is built on::

    @software{pykosmos2023,
      author = {James R. A. Davenport and Francisca Chabour Barra and
                Azalee Bostroem and Erin Howard},
      title = {pyKOSMOS: An easy to use reduction package for 
               one-dimensional longslit spectroscopy},
      year = {2023},
      publisher = {Zenodo},
      doi = {10.5281/zenodo.10152905},
      url = {https://github.com/jradavenport/pykosmos}
    }

and PyDIS, its predecessor::

    @software{pydis2016,
      author = {James R. A. Davenport},
      title = {PyDIS: Python Longslit Spectroscopy Reduction Suite},
      year = {2016},
      publisher = {Zenodo},
      url = {https://ui.adsabs.harvard.edu/abs/2016zndo.....58753D/abstract}
    }

Methods:

* **Optimal Extraction**: Horne, K. 1986, PASP, 98, 609
* **Cosmic Ray Rejection**: van Dokkum, P. G. 2001, PASP, 113, 1420
* **CCD Reduction Methodology**: Massey, P. & Hanson, M. M. 2010, "A User's Guide to CCD Reductions with IRAF"


Support and licence
-------------------

Ask in `GitHub Issues <https://github.com/gkhullar/pykosmospp/issues>`_ or
`Discussions <https://github.com/gkhullar/pykosmospp/discussions>`_. pyKOSMOS++ has an
`MIT License <https://github.com/gkhullar/pykosmospp/blob/main/LICENSE>`_.


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
