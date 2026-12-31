.. _algorithm_trace_detection:

==================================
Object Finding and Sky Subtraction
==================================

Finding faint traces and subtracting the sky depend on each other, so they are done together
(:func:`pykosmospp.extraction.findobj_loop.find_objects_single`). The order follows PypeIt:

1. fit a preliminary sky model;
2. detect objects in the residual;
3. mask them and refit the sky;
4. detect again, and repeat until the list is stable (at most ``findobj.max_find_iter`` passes);
5. confirm candidates and fit their traces.

Geometry
========

Rows are the spectral axis and columns the spatial axis. **Wavelength decreases with increasing row.** A trace is a
column position as a function of row.

Sky model
=========

Sky lines are tilted and curved across the slit. The tilt is measured from the sky lines of the science frame itself;
the arc is the fallback. The sky is then one b-spline in tilt-corrected row, using every column that is not masked, plus
a per-column illumination term (single frames only). This samples the sky-line profile much more finely than single rows do.

.. _straight_traces:

Straight traces
===============

The illumination term is needed because KOSMOS has fixed structure along detector columns; without it, the significance of
real sources falls by about a factor of four. It also absorbs a source that stays in its columns. Sources are
told apart from column structure by their drift, 8--21 pixels from end to end for the objects measured so far.

In single frames, a source drifting less than about 3 pixels can be absorbed completely, and a faint one
(S/N\ :sub:`opt` = 8) partly up to about 6. The pipeline therefore searches again with the term put back. Anything found only
there is logged as a *possible straight trace* and listed in the metadata of the candidate table
(``straight_candidates``). It is not extracted, because one frame cannot show whether it is real: check it in another exposure
or an image. To extract it, set ``skysub.illum_columns: false`` and add its position to ``findobj.manual``.

PypeIt and pyKOSMOS have no such term. PypeIt uses a low-order polynomial across the slit and takes illumination
from flats; pyKOSMOS takes the sky from windows beside the trace. A twilight or sky flat would make the term unnecessary here too.

Detection
=========

The residual is collapsed along the spectral axis in blocks and filtered with Gaussian kernels of several widths
(``findobj.find_fwhm``: 3, 5, 8 and 12 pixels). Trial slopes allow the trace to drift by up to ``findobj.max_drift``
pixels. The statistic *z* is the matched-filter signal-to-noise, rescaled by the measured off-source scatter.

Do not add much wider kernels without testing: a 20-pixel kernel merged two sources 26 pixels apart.

A second channel searches for isolated emission-line blobs without continuum. On single frames most of its
detections are sky residuals; they are listed in the candidate table but not extracted.

.. _joint_search:

Joint search for faint sources
==============================

The illumination term also weakens faint sources that do drift. On single frames a second search therefore keeps the column
structure in the data and treats it as noise (:func:`pykosmospp.extraction.joint_search.joint_search`):

1. The frame is sky-subtracted without the illumination term. Rows are averaged into 64 channels: 32 blocks, each split into
   bright-sky and dark-sky rows.
2. The covariance between channels is diagonalised, and the noise power of each eigenmode is measured along the slit.
   Structure that repeats along a column therefore counts as noise with the strength it has in this frame.
3. A matched filter looks for sources on :math:`x(y) = x_0 + a\,C(y) + b\,u^2`, where *C* is the curve of the brightest trace
   and *u* runs from −1 to 1 along the detector. Several widths and spectral slopes are tried.
4. What is found is masked, the noise is measured again, and the search is repeated.

Traces of the main search above ``joint.mask_z`` are masked and not searched.

The same filter also finds *negative* peaks. They cannot be sources, so their number shows how many positive ones to
distrust. The two test frames have 11 and 7 above 5σ; some lie at defective columns.

A joint-search candidate is never extracted automatically.

.. _review:

Which candidates are real?
==========================

The list is meant to be **complete, not pure**: a false candidate costs a look, a missed source is lost. You decide.

1. Reduce, and open ``review/index.html``. Each candidate of a frame has a strip of the 2D frame that follows
   its own track, both significances, and warnings: *defective column*, *shares light*, *bright star*, *beside a negative peak*, *beside the amplifier joint*. If you chose an image
   (:ref:`image_sources`), the page also shows the sky at that position. A real source is a horizontal line along most of the
   strip.
2. Mark candidates *real*, *not real*, *unsure*, or *same as* another one, and press **Save decisions** on each page.
   With an image, you can also **click your targets** on the sky. The page gives position and detector column, and marks the candidate
   there. A place without a candidate is extracted as a new object; a place off the slit is refused. A click 6 to 12 columns from a
   candidate counts as that candidate until you press *No, a separate object*. Label each click *primary* or *secondary*.
3. Run ``kosmos-reduce apply reduced/ --decisions ~/Downloads``. *Real* candidates are extracted, *not real* and *same* ones are
   dropped, and the decision is written to the products.

Warnings describe; they never remove a candidate, because real sources also fall on defective columns. If a target was observed at two
positions along the slit, ``scripts/dither_check.py`` compares them: a source moves with the telescope, a defect does not.

The page is one file without network access, so it can be sent to a collaborator. The decisions file has the columns
``column``, ``decision``, ``same_as``, ``note`` and ``date_obs``; a decision applies to the candidate within 6 pixels of that column.

.. _image_candidates:

**Objects from the image.** A faint object beside a brighter one has no peak of its own, so no search finds it. If the slit is placed on
an image, every object the image shows on the slit is listed too, with its measured *z*, even if that is low. Close neighbours are
then fitted together, so that neither spectrum contains the other's light. Pairs that are one blob in the image are not split:
click the second object. In tests on a real frame, faint companions came out 4--11% too faint at a signal-to-noise of 60 over the
whole frame, and mostly 15--30% at 10--20.

Without decisions, positive continuum traces of the main search with *z* of at least ``extraction.min_z`` (15) are extracted,
plus any in ``findobj.manual``. In one frame, a faint source and a residual can have the same *z*: compare exposures too
(:ref:`faint_neighbours`).

Dithered pairs
==============

:func:`pykosmospp.extraction.findobj_loop.find_objects_ab` works on A−B differences and requires the
negative counterpart. The dither offset must be supplied; it is never guessed from the data. The command-line pipeline
reduces single frames only.

How it is tested
================

``kosmos-reduce injection-test`` adds artificial sources to synthetic or real frames and reports completeness, false
positives and position errors. The single-frame limit on real data is several times worse than on synthetic
frames, because additive column structure in the detector looks like faint continuum. :ref:`comparison` gives the detection
rates on real frames.
