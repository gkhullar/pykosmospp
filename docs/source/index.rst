.. pyKOSMOS++ documentation master file

pyKOSMOS++ Documentation
========================

**pyKOSMOS++** reduces longslit spectra from KOSMOS on the APO 3.5 m telescope, from raw frames to
wavelength-calibrated 1D spectra. It is built for faint galaxies, and developed with AI assistance from written specifications.

**Author:** Gourav Khullar

**Built Upon pyKOSMOS**

This pipeline extends `pyKOSMOS <https://github.com/jradavenport/pykosmos>`_ by James R. A. Davenport (University of Washington), 
with key contributions from Francisca Chabour Barra (University of Washington), Azalee Bostroem, and Erin Howard. 
The pipeline uses reference data (arc lamp linelists, extinction curves, standard star catalogs) from the pyKOSMOS resource directory 
and follows spectroscopic reduction standards established by pyKOSMOS and its predecessor PyDIS.

.. image:: https://img.shields.io/badge/Python-3.10+-blue.svg
   :alt: Python Version
   :target: https://www.python.org/downloads/

.. image:: https://img.shields.io/badge/License-MIT-green.svg
   :alt: License
   :target: https://opensource.org/licenses/MIT

What it does
------------

* Calibrates the detector, including overscan, scattered light and saturated flats
* Finds faint traces and models the sky together, tested with artificial sources
* Extracts each object with optimal weights and realistic errors
* Gives every trace its own wavelength solution, corrected with night-sky lines
* Identifies each trace on a Legacy Surveys image
* Separates close neighbours and combines exposures

Version 0.3 is a rebuild. See :doc:`changelog` for what changed and what has not been tested.

Quick links
-----------

* :doc:`quickstart`
* :doc:`algorithms/slit_identification`
* :doc:`user_guide/output_products`
* :doc:`spec_driven_development`
* `GitHub repository <https://github.com/gkhullar/pykosmospp>`_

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

.. toctree::
   :maxdepth: 1
   :caption: Additional Resources
   :hidden:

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

See :doc:`quickstart`.

Workflow
--------

1. **Calibrate**: bias, overscan, pedestal, flat, gain (:ref:`algorithm_calibration`)
2. **Mask cosmic rays** (:ref:`algorithm_cosmic_ray_detection`)
3. **Find objects and model the sky**, iterating (:ref:`algorithm_trace_detection`)
4. **Extract** each object with optimal weights (:ref:`algorithm_optimal_extraction`)
5. **Calibrate wavelengths** along each trace (:ref:`algorithm_wavelength_fitting`)
6. **Identify** each trace on the sky (:ref:`slit_identification`)

System Requirements
-------------------

* **Python**: ≥ 3.10
* **Memory**: 4 GB minimum (8 GB recommended for large datasets)
* **Storage**: 100 MB installation + observation data (typically 1-10 GB per night)
* **OS**: macOS, Linux, Windows (WSL recommended)


Dependencies
------------

Core scientific libraries:

* **astropy** ≥ 5.3 - FITS I/O, units, coordinates
* **specutils** ≥ 1.10 - Spectrum manipulation
* **scipy** ≥ 1.10 - Signal processing, optimization
* **numpy** ≥ 1.23 - Array operations
* **matplotlib** ≥ 3.6 and **astroML** - Figures
* **astroscrappy** ≥ 1.1 - Cosmic rays
* **pyyaml** ≥ 6.0 - Configuration parsing

See ``pyproject.toml`` for complete dependency list.


Citation
--------

If you use pyKOSMOS++ in your research, please cite::

    @software{pykosmospp2025,
      author = {Gourav Khullar},
      title = {pyKOSMOS++: AI-Assisted Spectroscopic Reduction Pipeline for APO-KOSMOS},
      year = {2025},
      publisher = {GitHub},
      url = {https://github.com/gkhullar/pykosmospp}
    }

**Please also cite the original pyKOSMOS:**::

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

**And PyDIS (predecessor to pyKOSMOS):**::

    @software{pydis2016,
      author = {James R. A. Davenport},
      title = {PyDIS: Python Longslit Spectroscopy Reduction Suite},
      year = {2016},
      publisher = {Zenodo},
      url = {https://ui.adsabs.harvard.edu/abs/2016zndo.....58753D/abstract}
    }

**Key Scientific References:**

* **Optimal Extraction**: Horne, K. 1986, PASP, 98, 609
* **Cosmic Ray Rejection**: van Dokkum, P. G. 2001, PASP, 113, 1420
* **CCD Reduction Methodology**: Massey, P. & Hanson, M. M. 2010, "A User's Guide to CCD Reductions with IRAF"


Support
-------

* **Issues**: `GitHub Issues <https://github.com/gkhullar/pykosmospp/issues>`_
* **Discussions**: `GitHub Discussions <https://github.com/gkhullar/pykosmospp/discussions>`_
* **Author**: Gourav Khullar


License
-------

This project is licensed under the MIT License - see the `LICENSE <https://github.com/gkhullar/pykosmospp/blob/main/LICENSE>`_ file for details.


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
