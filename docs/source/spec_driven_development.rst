.. _spec_driven_development:

====================================
A Primer on Spec-Driven Development
====================================

In spec-driven development, you write down what the software must do, and how you will know that it does it, before
any code is written. An AI assistant then plans, codes and tests against that document. When the code and the
specification disagree, one of them has to be corrected explicitly.

This page explains the method using pyKOSMOS++ itself, including where it failed. It is written for astronomers who are
considering an AI assistant for their own pipeline. It assumes some Python and basic CCD noise statistics, but no
software-engineering background.

The pipeline was built with Claude Sonnet (versions 0.1 and 0.2) and Claude Opus (version 0.3).

Why a reduction pipeline needs it
=================================

An observing proposal states the goal, the required signal-to-noise and the strategy before any photons are collected.
A specification does the same for code.

This matters more with an AI assistant, for three reasons:

* **Wrong reductions look right.** A wrong gain does not crash anything. It produces a normal-looking spectrum with
  the wrong error bars.
* **Assistants fill gaps silently.** If you do not say which detector axis is spectral, the assistant will pick one.
* **Assistants forget.** A conversation ends, but files in the repository remain. The next session, or the next person,
  starts from the same written decisions.

The documents
=============

This project uses the templates of `GitHub Spec Kit <https://github.com/github/spec-kit>`_. Each step produces a file
that you read and correct before the next step starts.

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

The steps are commands given to the assistant, for example ``/speckit.specify``. The commands only provide structure;
the same files can be written by hand.

``contracts/`` is the least familiar of these. It fixes the function signatures, configuration keys, units and defaults
before the code exists. Modules written in different sessions then fit together, and a changed default is visible as a
change to a file.

You decide the science: the targets, the thresholds, the acceptable error, and what is out of scope. The assistant drafts,
implements and measures.

One requirement, start to finish
================================

Faint-object finding (`feature 002
<https://github.com/gkhullar/pykosmospp/tree/main/specs/002-faint-trace-detection>`_) shows the whole chain.

**1. The request**, in the astronomer's words: find a faint continuum galaxy, and an emission-line source with little or
no continuum. Make injection-recovery a critical part of the test.

**2. A measurable criterion.** "Works on faint galaxies" cannot be tested. The specification says instead:

   **SC-001**: Continuum, compact (FWHM 3–8 px), single frame: completeness ≥ 90% at S/N\ :sub:`opt` = 8 and ≥ 50% at
   S/N\ :sub:`opt` = 6.

S/N\ :sub:`opt` is defined once, in the constitution, for a source with expected signal :math:`s_i` (e⁻) in pixels of
total variance :math:`V_i` (sky, source and read noise):

.. math::

   \mathrm{S/N_{opt}} = \sqrt{\sum_i \frac{s_i^2}{V_i}}

This is the signal-to-noise of a perfect matched filter, so no detector can do better on average. "S/N = 8" could
otherwise mean per pixel, per resolution element or per spectrum, and these differ by large factors.

**3. A recorded decision.** ``research.md`` compares a PypeIt-style detector with a bank of matched filters. For a source
of spatial profile :math:`P_\sigma` at column :math:`x`, the bank computes

.. math::

   z(x, \sigma, d) = \frac{\sum_b (P_\sigma \star N_b)(x_b)}{\sqrt{\sum_b (P_\sigma^2 \star W_b)(x_b)}}

where :math:`N_b` and :math:`W_b` are the sums of residual/variance and 1/variance over the rows of spectral block
:math:`b`, and :math:`x_b` follows a trace that drifts by :math:`d` pixels. A single block, a single width and no drift
is essentially the PypeIt approach. Both are therefore settings of one module, and the document states which benchmark
will choose the default.

**4. Tasks, with the test first.** Task T022 is the detection tests, and T023 is the detector that has to pass them.
The tests check physics, not only that the code runs. This one, slightly shortened, requires *z* to agree with the
injected signal-to-noise:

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

A companion test runs the detector on pure noise, where *z* must have unit variance. Together they show that
*z* is neither inflated by the method nor losing much signal. The seeds are fixed, so a failure can be reproduced.

**5. A measurement.** Artificial sources are injected and recovered. In the fast test, which is part of the test suite, all 6
continuum sources at S/N\ :sub:`opt` = 8 were found on synthetic single frames. Six out of six is not 100%: the 68%
Wilson interval is 86–100%, which does not yet establish the required 90%. That is the job of the full grid, with about
50 sources per setting, which has not been run.

**6. Feedback.** Real frames then showed that the widest filter, 20 pixels, merged two sources 26 pixels apart. This was
recorded as finding F19, and the default widths became 3, 5, 8 and 12 pixels.

Step 6 is the important one. A specification is a hypothesis, and real data are allowed to change it. The change is
written down, so nobody later restores the 20-pixel filter without knowing why it was removed.

What went wrong, and what changed
=================================

Version 0.2 also had a constitution, a specification and a long task list. It still could not reduce real data from
start to finish. Most of the current rules exist because of a specific failure.

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - What happened
     - What changed
   * - The spectral and spatial axes were swapped throughout the code.
     - The axis order and wavelength direction were measured from arcs and sky lines, and written into the constitution.
   * - 58 tests were reported as "skipped". They hid the fact that trace detection could not run at all.
     - Skipping is forbidden. A hook in ``tests/conftest.py`` turns any skipped test into a failure. Failures are counted
       in ``KNOWN_ISSUES.md``.
   * - "Detects faint traces" had no agreed test.
     - Any feature that finds or extracts sources must be tested by injection and recovery.
   * - The gain, read noise and spatial scale were written into the configuration without being measured. All three were
       wrong.
     - They were measured from flats, biases and survey images (:ref:`algorithm_calibration`).
   * - Tests on synthetic frames passed, but the real single-frame limit was several times worse.
     - The gap is documented (:ref:`algorithm_trace_detection`), and tests on real frames are part of the method.

The gain is the clearest warning. The first specification gave 1.4 e⁻/ADU and cited the instrument manual. Photon transfer
on two flats gave 0.6. For sky-limited data of :math:`C` counts (ADU), the noise in ADU is :math:`\sqrt{C/g}`, so every
error was too small, and every signal-to-noise too high, by

.. math::

   \sqrt{1.4 / 0.6} \approx 1.5

No synthetic test could reveal this. The simulated frames used the same gain as the reduction, so the error cancelled.
Only a measurement on real frames could: the variance of the difference of two flats, plotted against their mean.

**A specification makes code consistent with what you wrote, not with the telescope.**

Where this project still falls short
====================================

* Part of the older test suite still fails. The constitution does not allow a release until it passes.
* The full injection grid has not been run. Completeness is known only from small samples, and the default detector is
  provisional.
* The injection code still simulates frames with the old gain and read noise. Synthetic results are self-consistent, but
  signal-to-noise values for sources injected into real frames are not yet correct.
* No one has yet marked the true sources on a real frame by hand, so detections there have no independent reference.
* Trace identification (:ref:`slit_identification`) was developed directly in conversation, with tests but without its own
  specification. That was quick for exploring an idea, but its requirements are recorded only in the code and these pages.

Starting your own
=================

1. **Write one page of rules.** Include the detector axes, the units, the reference pipelines, and what counts as a
   passing test.
2. **Measure the instrument constants.** Two flats and two biases give the gain and read noise. Record how and when each
   was measured, and mark any that are only copied.
3. **Specify one small feature**, with a number that decides success and a list of what is out of scope.
4. **Ask the assistant what is ambiguous** before it plans, and keep your answers in the specification.
5. **Require the test before the code**, and check that it fails first.
6. **Run real data early.** Do not wait until the synthetic tests are perfect.
7. **Look at the output yourself.** Check the 2D frame, the sky residuals and a known line. A passing test suite does not
   replace this.
8. **Write surprises back into the specification.**

A useful criterion has a quantity, a condition and a threshold:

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

These are examples of how to phrase a criterion, not a statement of this pipeline's performance.

When is it worth the effort? For anything whose errors you would not notice by eye, such as calibration, noise, detection
and extraction. For a one-off plot or a quick look, simply ask.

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

The method came from one source, GitHub Spec Kit. The project started from its unmodified templates on 22 December 2025,
with Claude Sonnet 4.5 as the assistant.

* Delimarsky, D. & Lam, J. (maintainers), *Spec Kit*, `version 0.0.90
  <https://github.com/github/spec-kit/tree/v0.0.90>`_, GitHub, 2025. MIT License.

The specification took its science from these:

* Massey, P. et al., `A User's Guide to CCD Reductions with IRAF
  <https://ned.ipac.caltech.edu/level5/Sept19/Massey/paper.pdf>`_: the order of the reduction steps.
* `pyKOSMOS <https://github.com/jradavenport/pykosmos>`_ and its `notebooks
  <https://github.com/jradavenport/pykosmos-notebooks>`_: KOSMOS conventions, line lists and extinction curves.
* `PypeIt <https://pypeit.readthedocs.io/en/stable/>`_: pipeline structure and vocabulary.

**Background reading on the method**

These explain the ideas behind Spec Kit. They were added to this page later, and are not cited in the 2025 project files.

* `Specification-Driven Development <https://github.com/github/spec-kit/blob/v0.0.90/spec-driven.md>`_, the essay
  included with Spec Kit 0.0.90.
* Delimarsky, D., `Spec-driven development with AI: Get started with a new open source toolkit
  <https://github.blog/ai-and-ml/generative-ai/spec-driven-development-with-ai-get-started-with-a-new-open-source-toolkit/>`_,
  The GitHub Blog, 2 September 2025.
