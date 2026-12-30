Installation
============

You need Python ≥ 3.10, Git, a LaTeX distribution (for the figures), 4 GB of RAM (8 GB recommended) and 100 MB of disk
space. It runs on macOS (Intel and Apple Silicon), Linux (Ubuntu 20.04+, Debian 11+, CentOS 8+) and Windows (WSL2
recommended).

Install
-------

.. code-block:: bash

    conda create -n pykosmospp python=3.10
    conda activate pykosmospp
    git clone https://github.com/gkhullar/pykosmospp.git
    cd pykosmospp
    pip install -e .

Keep the ``-e``: the pipeline reads its configuration and lamp templates from the clone.

Without conda, replace the first two lines with:

.. code-block:: bash

    python3.10 -m venv venv_pykosmospp
    source venv_pykosmospp/bin/activate      # Windows: venv_pykosmospp\Scripts\activate

For tests and documentation, install the extras: ``pip install -e ".[dev,docs]"``.

Check
-----

.. code-block:: bash

    python -c "import pykosmospp; print('Installation successful!')"
    pytest tests/        # needs the dev extra

Some older tests are known to fail; see
`KNOWN_ISSUES.md <https://github.com/gkhullar/pykosmospp/blob/main/KNOWN_ISSUES.md>`_.

Dependencies
------------

Installed automatically:

.. code-block:: text

    astropy >= 5.3      # FITS I/O, units, coordinates
    specutils >= 1.10   # Spectrum manipulation
    scipy >= 1.10       # Signal processing, optimization
    numpy >= 1.23       # Array operations
    matplotlib >= 3.6   # Figures
    pyyaml >= 6.0       # Configuration
    dtw-python >= 1.3   # Arc-line matching (v0.2 functions)
    astroscrappy >= 1.1 # Cosmic rays
    astroML >= 1.0      # Figure style

* ``dev`` adds pytest ≥ 7.0, pytest-astropy ≥ 0.10 and pytest-cov ≥ 4.0.
* ``docs`` adds sphinx ≥ 5.0, sphinx-rtd-theme ≥ 1.2, sphinx-autodoc-typehints ≥ 1.23, nbsphinx ≥ 0.9 and ipykernel ≥ 6.20.

Platform notes
--------------

* **numpy or scipy fails to compile, or Apple Silicon**: use the conda builds,
  ``conda install -c conda-forge astropy scipy numpy matplotlib pyyaml``, before ``pip install -e .``. If a package has no
  ARM build, run ``softwareupdate --install-rosetta``.
* **Ubuntu/Debian**: ``sudo apt-get install python3.10 python3.10-dev python3-pip libfreetype6-dev libpng-dev``
* **CentOS/RHEL**: ``sudo yum install python3.10 python3.10-devel freetype-devel libpng-devel``
* **Windows**: follow the Linux steps in WSL2, or use the Anaconda Prompt of
  `Miniconda <https://docs.conda.io/en/latest/miniconda.html>`_.

Problems
--------

* **No module named 'pykosmospp'**, or a permission error: the environment is not active. Check ``which python`` and
  ``pip list | grep pykosmospp``.
* **Plots fail without a display**: call ``matplotlib.use('Agg')`` before importing ``pyplot``.

Upgrade or remove
-----------------

.. code-block:: bash

    git pull origin main && pip install -e . --upgrade     # upgrade, inside the clone
    pip uninstall pykosmospp                               # remove

For a major version, recreate the environment (``conda env remove -n pykosmospp``, then install again).

Next: :doc:`quickstart`.
