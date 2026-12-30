.. _python_api:

==========
Python API
==========

Run the pipeline
================

.. code-block:: python

    from pykosmospp.pipeline import PipelineRunner

    runner = PipelineRunner("data", "reduced", science=["science.0001"])
    for frame in runner.run():
        print(frame.path.name, frame.status)
        for obj in frame.spectra:
            print(obj.meta["TRCX"], obj.meta["MEDSNR"])
            wave, flux, error = (obj.table[k] for k in ("wavelength", "flux", "error"))

``run()`` returns one :class:`~pykosmospp.pipeline.FrameResult` per science frame. ``science`` is optional; without it all
frames are reduced. Missing calibrations raise :class:`~pykosmospp.pipeline.CriticalPipelineError`.

Change settings
===============

.. code-block:: python

    from pykosmospp.io.config import load_config

    config = load_config("config/kosmos_defaults.yaml")
    config["extraction"]["min_z"] = 8.0
    runner = PipelineRunner("data", "reduced", config=config)

Other tasks
===========

* Identify traces on the sky: :ref:`slit_identification`
* Separate close neighbours and combine exposures: :ref:`faint_neighbours`
* All functions: :doc:`../api/calibration`, :doc:`../api/extraction`, :doc:`../api/wavelength`, :doc:`../api/quality`
