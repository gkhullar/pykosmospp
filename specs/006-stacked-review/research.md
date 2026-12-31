# Research: 006 Stack First, Then Search and Review

## §0 Upstream check (constitution II), read 2026-12-31, before the plan

| Topic | PypeIt 3.0.1 | pyKOSMOS |
|---|---|---|
| 2D stack | `pypeit_coadd_2dspec`, a separate step after the reduction; objects are found and extracted **on** the stack | none |
| Offsets | `offsets`: `auto` (brightest object, or `user_obj_ids`), `header`, `maskdef_offsets`, or a list | none |
| Weights | `weights`: `auto` (S/N of the reference object), `uniform`, or a list | none |
| Exposure times | scaled to the median exposure time | — |
| 1D stack | `pypeit_coadd_1dspec`; `weight_method = auto`: **constant** weights if the rms S/N is below 3, else wavelength dependent; rejection at 3 sigma (`lower`, `upper`), at most 5 rounds; errors capped at S/N 30 (`sn_clip`) while rejecting | none |

Sources: PypeIt [2D](https://pypeit.readthedocs.io/en/stable/coadd2d.html), [1D](https://pypeit.readthedocs.io/en/stable/coadd1d.html) and
[parameters](https://pypeit.readthedocs.io/en/stable/pypeit_par.html).

**Taken from upstream**: stacking as a separate step; names `offsets` and `weights` and their values `auto`, `header`, `uniform`; offsets
from the brightest common object first; constant weights for faint objects. **Different**: (1) the spectrum is extracted from each frame and
combined in 1D, because the trace shape and the wavelengths change with the column, so a 2D stack shifted by a constant blurs both;
(2) a second stack without shift is kept to show detector defects; (3) frames that were offset across the slit are kept apart.

## §1 Reference material (constitution VI)

- Horne (1986), Massey (`massey_astrospectra.pdf`): weights from the noise model, not from the noisy pixels. FR-003 follows this.
- `apo05workflow.ipynb` stacks nothing.
- 002 research: A−B differencing removes the column pattern and costs a factor √2 of photon noise per pair.

## §2 Decisions

| # | Decision | Reason | Rejected |
|---|---|---|---|
| D1 | Shifts are whole columns | keeps the noise uncorrelated; the error of at most half a column is small against a FWHM of 5–10 | interpolation |
| D2 | Weight of a frame: exposure × throughput / median sky variance, one number | FR-003; optimal for faint sources | weights per pixel |
| D3 | Order of sources for the shift: common bright trace, slit placements on the image, header | spec US1.3 | — |
| D4 | The stack is written in the layout of a reduced frame, into `REDUCED/stacks/` | the review page, marks and `apply` work unchanged | a second kind of page |
| D5 | Bright objects found in single frames are listed on the stack as well | the joint search masks them | joint search alone |
| D6 | `apply` on a stack reduces its frames into `stacks/frames/` with the marked columns given | FR-001: products of single frames do not change | editing the single reductions |
| D7 | Combined spectrum: constant weight per exposure, rejection against the median with three or more | upstream, faint objects | inverse variance per pixel |
