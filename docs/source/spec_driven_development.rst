.. _spec_driven_development:

====================================
A Primer on Spec-Driven Development
====================================

In spec-driven development, you write down what the software must do, and how you will know that it does, before any code
exists. An AI assistant then plans, codes and tests against that document. If the code and the specification disagree, one
of them is corrected explicitly.

This page explains the method through pyKOSMOS++, including where it failed. It is for astronomers who know some Python and
basic CCD noise statistics. The pipeline was built with Claude Sonnet (versions 0.1 and 0.2) and Claude Opus (version 0.3).

Why a reduction pipeline needs it
=================================

A specification does for code what an observing proposal does for a night: it fixes the goal, the required signal-to-noise
and the strategy in advance. With an AI assistant this matters more:

* **Wrong reductions look right.** A wrong gain crashes nothing. It gives a normal-looking spectrum with wrong errors.
* **Assistants fill gaps silently.** If you do not say which detector axis is spectral, the assistant picks one.
* **Assistants forget.** The conversation ends; files in the repository remain.

The documents
=============

The templates come from `GitHub Spec Kit <https://github.com/github/spec-kit>`_. You read and correct the file from each step
before the next one starts.

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Step
     - File
     - Question it answers
   * - ``constitution``
     - ``constitution.md``
     - Which rules apply to every feature?
   * - ``specify``
     - ``spec.md``
     - What must this feature do, for whom, and how is success measured?
   * - ``clarify``
     - ``spec.md``
     - What is still ambiguous? Your answers are recorded with their date.
   * - ``plan``
     - ``plan.md``, ``research.md``, ``data-model.md``, ``contracts/``
     - Which algorithms, data structures and interfaces, and why not the alternatives?
   * - ``tasks``
     - ``tasks.md``
     - In what order is it built, and which test comes before which code?
   * - ``analyze``
     - (a report)
     - Do the specification, plan and tasks agree with each other?
   * - ``implement``
     - code and tests
     - Does it work?

The steps are commands to the assistant, such as ``/speckit.specify``, but you can also write the files by hand.
``contracts/`` fixes function signatures, configuration keys, units and defaults before the code exists, so modules written
in different sessions fit together and a changed default shows up as a changed file.

You decide the science: targets, thresholds, acceptable errors, and what is out of scope. The assistant drafts, implements
and measures.

One requirement, start to finish
================================

The example is faint-object finding (`feature 002
<https://github.com/gkhullar/pykosmospp/tree/main/specs/002-faint-trace-detection>`_).

**1. The request.** Find a faint continuum galaxy, and an emission-line source with little or no continuum. Test it by
injection and recovery.

**2. A measurable criterion.** "Works on faint galaxies" cannot be tested. This can:

   **SC-001**: Continuum, compact (FWHM 3–8 px), single frame: completeness ≥ 90% at S/N\ :sub:`opt` = 8 and ≥ 50% at
   S/N\ :sub:`opt` = 6.

S/N\ :sub:`opt` is defined once, in the constitution, for a source with expected signal :math:`s_i` (e⁻) in pixels of
total variance :math:`V_i` (sky, source and read noise):

.. math::

   \mathrm{S/N_{opt}} = \sqrt{\sum_i \frac{s_i^2}{V_i}}

This is the signal-to-noise of a perfect matched filter, the best any detector can do on average. Without a definition,
"S/N = 8" could mean per pixel, per resolution element or per spectrum.

**3. A recorded decision.** ``research.md`` compares a PypeIt-style detector with a bank of matched filters. For a source
of spatial profile :math:`P_\sigma` at column :math:`x`, the bank computes

.. math::

   z(x, \sigma, d) = \frac{\sum_b (P_\sigma \star N_b)(x_b)}{\sqrt{\sum_b (P_\sigma^2 \star W_b)(x_b)}}

where :math:`N_b` and :math:`W_b` are the sums of residual/variance and 1/variance over the rows of spectral block
:math:`b`, and :math:`x_b` follows a trace that drifts by :math:`d` pixels. One block, one width and no drift is
essentially the PypeIt approach, so both are settings of one module. The document names the benchmark that will choose the
default.

**4. Tasks, with the test first.** Task T022 is the detection tests; T023 is the detector that must pass them. The tests
check physics, not only that the code runs. This one (shortened) requires *z* to match the injected signal-to-noise:

.. code-block:: python

    def test_bank_z_tracks_snr_opt_and_drift():
        zs = []
        for seed in range(4):
            frame = make_injected_frame(
                FrameSpec(seed=200 + seed, **CROP),
                [SourceSpec("continuum", x0=300, fwhm=5, drift=8, snr_opt=10)])
            ...                                  # subtract sky, detect, match
            zs.append(match.z)
        assert 7.5 <= np.mean(zs) <= 11.0

A second test requires unit variance on pure noise. Together they show that *z* is neither inflated nor losing much signal.
Fixed seeds make failures reproducible.

**5. A measurement.** The fast test in the test suite recovered all 6 continuum sources injected at S/N\ :sub:`opt` = 8
into synthetic single frames. Six out of six is not 100%: the 68% Wilson interval is 86–100%, which does not yet establish
the required 90%. That needs the full grid, about 50 sources per setting, which has not been run.

**6. Feedback.** On real frames the widest filter, 20 pixels, merged two sources 26 pixels apart. This was recorded as
finding F19, and the default widths became 3, 5, 8 and 12 pixels.

Step 6 matters most. A specification is a hypothesis that real data may change. Because the reason is written down, nobody
will restore the 20-pixel filter by accident.

What went wrong, and what changed
=================================

Version 0.2 also had a constitution, a specification and a long task list, yet it could not reduce real data from start to
finish. Most of the current rules answer a specific failure.

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - What happened
     - What changed
   * - The spectral and spatial axes were swapped throughout the code.
     - Axis order and wavelength direction were measured from arcs and sky lines and put in the constitution.
   * - 58 "skipped" tests hid that trace detection could not run at all.
     - A hook in ``tests/conftest.py`` turns any skipped test into a failure. Failures are counted in
       ``KNOWN_ISSUES.md``.
   * - "Detects faint traces" had no agreed test.
     - Features that find or extract sources must be tested by injection and recovery.
   * - Gain, read noise and spatial scale were configured without being measured. All three were wrong.
     - They were measured from flats, biases and survey images (:ref:`algorithm_calibration`).
   * - Single-frame tests only injected sources that drift along the slit. Straight ones vanished without a message.
     - Straight sources are now injected too, and the pipeline reports them (:ref:`straight_traces`).
   * - Tests on synthetic frames passed, but the real single-frame limit was several times worse.
     - The gap is documented (:ref:`algorithm_trace_detection`), and tests on real frames are part of the method.

The gain is the clearest warning. The first specification gave 1.4 e⁻/ADU and cited the instrument manual. Photon transfer
on two flats gave 0.6. For sky-limited data of :math:`C` counts (ADU), the noise in ADU is :math:`\sqrt{C/g}`, so every
error was too small, and every signal-to-noise too high, by

.. math::

   \sqrt{1.4 / 0.6} \approx 1.5

Synthetic tests could not reveal this: the simulated frames used the same gain as the reduction, so the error cancelled.
Only real frames could, from the variance of the difference of two flats against their mean.

**A specification makes code consistent with what you wrote, not with the telescope.**

Where this project still falls short
====================================

* Part of the older test suite still fails, which blocks a release under the constitution.
* The full injection grid has not been run. Completeness is known only from small samples, and the default detector is
  provisional.
* The injection code still uses the old gain and read noise. Synthetic results are self-consistent, but signal-to-noise
  values for sources injected into real frames are not yet correct.
* Nobody has yet marked the true sources on a real frame by hand, so detections there have no independent reference.
  The :ref:`review page <review>` now makes this easy.
* Trace matching (:ref:`slit_identification`) was developed in conversation, with tests but no specification. Only its image
  sources have one, in `feature 003
  <https://github.com/gkhullar/pykosmospp/tree/main/specs/003-joint-detection-review>`_.
* The joint search (:ref:`joint_search`) was prototyped on real frames before its specification was written, and its
  tests were written after its code. Its thresholds were chosen on the frames used to test it.

Starting your own
=================

1. **Write one page of rules**: detector axes, units, reference pipelines, and what counts as a passing test.
2. **Measure the instrument constants.** Two flats and two biases give the gain and read noise. Record how and when, and
   mark values that are only copied.
3. **Specify one small feature**, with a number that decides success and a list of what is out of scope.
4. **Ask the assistant what is ambiguous** before it plans, and keep your answers in the specification.
5. **Require the test before the code**, and check that it fails first.
6. **Run real data early**, before the synthetic tests are perfect.
7. **Look at the output yourself**: the 2D frame, the sky residuals and a known line. Passing tests do not replace this.
8. **Write surprises back into the specification.**

A useful criterion has a quantity, a condition and a threshold. These are examples of phrasing, not this pipeline's
performance:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Too vague
     - Testable
   * - Wavelengths are accurate.
     - Night-sky lines left out of the fit are recovered to within 0.5 Å.
   * - Errors are realistic.
     - On blank sky, residual divided by error has a scatter of 1.0 ± 0.1.
   * - Close sources are separated.
     - Two equal sources 30 pixels apart are both found at S/N\ :sub:`opt` = 10.

Use the method where you would not notice an error by eye: calibration, noise, detection, extraction. For a one-off plot,
simply ask.

Read the real documents
=======================

* `Constitution <https://github.com/gkhullar/pykosmospp/blob/main/.specify/memory/constitution.md>`_
* `Feature 001: the pipeline <https://github.com/gkhullar/pykosmospp/tree/main/specs/001-galaxy-spec-pipeline>`_
* `Feature 002: faint-object finding <https://github.com/gkhullar/pykosmospp/tree/main/specs/002-faint-trace-detection>`_.
  Start with ``spec.md``, then section 11 of ``research.md`` for what the data changed.
* `Known issues <https://github.com/gkhullar/pykosmospp/blob/main/KNOWN_ISSUES.md>`_
* :ref:`contributing`

References
==========

**Used to build this project, December 2025**

The project started from the unmodified Spec Kit templates on 22 December 2025, with Claude Sonnet 4.5. The
project files cite no other source on the method.

* Delimarsky, D. & Lam, J. (maintainers), *Spec Kit*, `version 0.0.90
  <https://github.com/github/spec-kit/tree/v0.0.90>`_, GitHub, 2025. MIT License.

The science came from:

* Massey, P. et al., `A User's Guide to CCD Reductions with IRAF
  <https://ned.ipac.caltech.edu/level5/Sept19/Massey/paper.pdf>`_: the order of the reduction steps.
* `pyKOSMOS <https://github.com/jradavenport/pykosmos>`_ and its `notebooks
  <https://github.com/jradavenport/pykosmos-notebooks>`_: KOSMOS conventions, line lists and extinction curves.
* `PypeIt <https://pypeit.readthedocs.io/en/stable/>`_: pipeline structure and vocabulary.

**Background reading on the method**

Added later; not cited in the 2025 project files.

* `Specification-Driven Development <https://github.com/github/spec-kit/blob/v0.0.90/spec-driven.md>`_, the essay
  included with Spec Kit 0.0.90.
* Delimarsky, D., `Spec-driven development with AI: Get started with a new open source toolkit
  <https://github.blog/ai-and-ml/generative-ai/spec-driven-development-with-ai-get-started-with-a-new-open-source-toolkit/>`_,
  The GitHub Blog, 2 September 2025.
