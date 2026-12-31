# Plan: 007 Candidates From the Image

**Spec**: spec.md, requested by the observer 2026-12-31 · **Target**: v0.4 · Written after the code (research.md, first paragraph).

## Constitution Check (v1.2.1)

| Gate | Status |
|---|---|
| I. Approved packages only | numpy, scipy, astropy, matplotlib. No new dependency |
| II. Upstream check | research.md §0, 2026-12-31. **Late**: after the code |
| II. Parameter names | no PypeIt section fits a long slit with an image; `image_candidates` is listed as an extension |
| III. Provenance | settings in the provenance file; slit placement, `z_image` and `target` in the candidate table; `JOINTFIT`, `TARGET`, `SLITPA` in headers |
| IV. Detector conventions | rows spectral, columns spatial; columns increase towards position angle `OBJANGLE` + 90° |
| IV. Modules | new `extraction/image_candidates.py`; changes in `quality/slit_identify.py`, `quality/review_page.py`, `extraction/review.py`, `pipeline.py` |
| V. Injection-recovery | synthetic pairs in `tests/unit/test_image_candidates.py`; pairs in a real frame, S/N_opt, `scripts/pair_recovery.py` → report.md |
| V. Human-marked truth | the pair in four exposures was marked by the observer, but on pages that already listed it: not blind |
| VI. References consulted | research.md §1 |
| Web frameworks forbidden | the click panel is plain JavaScript in the static page |
| VII. No skipped tests | none |

**Deviations**: (1) order of work, see above; (2) single frames only, no A/B, as in 003 and 004; (3) the injected pairs are added
after sky subtraction and with a simulated image, so losses in the sky fit and errors of real images are not in the numbers.

## Data flow

    searches (002, 003) -> candidates -> place the slit -> image objects -> shift onto candidates -> matched: flag in_image
                                                                                                 -> unmatched: new candidate, z_image
    review page: marks, clicks -> decisions file -> apply -> joint fit of close neighbours -> spectra
