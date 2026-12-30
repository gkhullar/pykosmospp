.. _contributing:

============
Contributing
============

Contributions are welcome. Four rules apply:

1. **Specification first.** New features follow the project
   `constitution <https://github.com/gkhullar/pykosmospp/blob/main/.specify/memory/constitution.md>`_ and start from a
   written specification (:ref:`spec_driven_development`).
2. **AI assistance is welcome**, with the same tests and review as any other code.
3. **Explain algorithmic choices** in docstrings and comments.
4. **Tests come with the code.** Aim for more than 80% coverage of new code. Never skip a test.

Set up
======

Fork the repository on GitHub, then:

.. code-block:: bash

    git clone https://github.com/YOUR_USERNAME/pykosmospp.git
    cd pykosmospp
    git remote add upstream https://github.com/gkhullar/pykosmospp.git

    conda create -n pykosmospp-dev python=3.10
    conda activate pykosmospp-dev
    pip install -e ".[dev,docs]"

Make a change
=============

.. code-block:: bash

    git checkout main && git pull upstream main
    git checkout -b feature/my-new-feature
    # edit, test, then:
    git add src/module.py tests/unit/test_module.py
    git commit -m "feat: Add optimal extraction variance weighting"
    git fetch upstream && git rebase upstream/main
    git push origin feature/my-new-feature

Start commit messages with ``feat:``, ``fix:``, ``docs:``, ``test:``, ``refactor:`` or ``perf:``. Then open a pull request.

Code style
==========

* PEP 8 (check with ``flake8``), lines up to 100 characters
* Type hints on every function
* Imports in three groups: standard library, third party, ``pykosmospp``
* Arrays are ``data[row, column]``: rows are spectral, columns spatial, and wavelength decreases with row
* NumPy-style docstrings on everything public, with units, and a reference where the method comes from a paper:

.. code-block:: python

    def snr_opt(model: np.ndarray, bg_var: np.ndarray) -> float:
        """
        Best possible signal-to-noise of a source in one exposure.

        Parameters
        ----------
        model : np.ndarray
            Source model (e-).
        bg_var : np.ndarray
            Variance of sky and read noise (e-^2).

        Returns
        -------
        float
            sqrt(sum(s^2 / (bg_var + s)))
        """

Tests
=====

.. code-block:: bash

    pytest tests/                                          # everything
    pytest tests/unit/test_findobj_002.py                  # one file
    pytest tests/unit/test_injection.py::test_smile_applied    # one test
    pytest --cov=pykosmospp --cov-report=html tests/       # coverage, in htmlcov/index.html

Unit tests are in ``tests/unit``, end-to-end tests in ``tests/integration``, detection limits in ``tests/injection``, and
shared data in ``tests/fixtures``.

Some older tests fail and are listed in
`KNOWN_ISSUES.md <https://github.com/gkhullar/pykosmospp/blob/main/KNOWN_ISSUES.md>`_. Your change must not add any.

Test the physics, with seeded synthetic data instead of large FITS files:

.. code-block:: python

    from pykosmospp.extraction.findobj_loop import find_objects
    from pykosmospp.validation.injection import FrameSpec, SourceSpec, make_injected_frame

    def test_faint_source_is_found():
        spec = FrameSpec(seed=1, shape=(1024, 700), col_min=50, col_max=649, row_offset=2400)
        frame = make_injected_frame(spec, [SourceSpec("continuum", x0=300, fwhm=5, drift=6, snr_opt=15)])
        result = find_objects(frame.to_findobj_input())
        assert any(abs(c.x_ref - 300) < 2 for c in result.candidates)

Anything that detects or extracts sources needs an injection-recovery test like this one.

Documentation
=============

.. code-block:: bash

    cd docs
    make clean html SPHINXOPTS="-W --keep-going"    # then open build/html/index.html

The ``-W`` option turns warnings into errors, as the automatic check on GitHub does. Add new modules to ``docs/source/api/``:

.. code-block:: rst

    .. automodule:: pykosmospp.wavelength.arc
       :members:
       :show-inheritance:

Pull requests
=============

Before submitting:

* the tests give no new failures;
* new code has tests and docstrings;
* the user guide and ``CHANGELOG.md`` are updated if behaviour changes.

In the description, say what changed, why, how you tested it, and which issue it closes (``Closes #123``). A maintainer
reviews within a week. Address comments with new commits; delete the branch after the merge.

Issues
======

* **Bug**: what you did, what you expected, the full traceback, your operating system, and the Python and pykosmospp
  versions. Add logs, configuration or FITS headers if they help.
* **Feature**: what you need, what problem it solves, and any alternatives you considered.

Repository layout
=================

.. code-block:: text

    src/                      imported as "pykosmospp"
    ├── calibration/          bias, flat, cosmic rays
    ├── extraction/           object finding, sky, extraction, deblending
    ├── wavelength/           arcs, sky lines, tilt
    ├── quality/              figures, slit identification
    ├── validation/           injection and recovery
    ├── flux_calibration/     not used by the pipeline yet
    ├── io/                   FITS and configuration
    ├── conventions.py        detector axes and constants
    ├── models.py             data classes
    ├── pipeline.py           PipelineRunner
    └── cli.py                kosmos-reduce
    tests/  docs/  examples/tutorial.ipynb
    config/kosmos_defaults.yaml          default settings
    resources/pykosmos_reference/        line lists, lamp templates, extinction
    specs/  .specify/                    specifications and constitution

Conduct, licence and contact
============================

We follow the `Astropy Code of Conduct <https://www.astropy.org/code_of_conduct.html>`_. Contributions are licensed under
the MIT License. Ask questions in `GitHub Discussions <https://github.com/gkhullar/pykosmospp/discussions>`_ or by email to
gkhullar@uw.edu.
