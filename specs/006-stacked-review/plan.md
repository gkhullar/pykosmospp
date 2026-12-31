# Plan: 006 Stack First, Then Search and Review

**Spec**: spec.md, approved 2026-12-31 · **Research**: research.md, written first · **Target**: v0.6

## Constitution Check (v1.2.1)

| Gate | Status |
|---|---|
| I. Approved packages only | numpy, scipy, astropy, matplotlib. No new dependency |
| II. Upstream check | research.md §0, 2026-12-31, before this plan |
| II. Parameter names | section `coadd2d` with `offsets` and `weights` as in PypeIt; KOSMOS extensions `strip_tolerance`, `max_disagreement` |
| III. Provenance | frames, shifts, weights, source of the shifts in the headers and in `groups.csv` |
| IV. Detector conventions | columns increase towards `OBJANGLE` + 90° |
| IV. Modules | new `extraction/stack.py`; command `kosmos-reduce stack`; changes in `quality/review_page.py`, `pipeline.py`, `cli.py`, `extraction/deblend.py` |
| V. Injection-recovery | synthetic groups in `tests/unit/test_stack.py`; sources added to raw frames of a real group, S/N_opt per frame → report.md |
| V. Human-marked truth | the marks of the single frames are carried to the stack page; none exists for a stack yet |
| VI. References consulted | research.md §1 |
| VII. No skipped tests; tests first | `tests/unit/test_stack.py` before `stack.py` |

## Data flow

    reduced frames -> groups (target, set-up, slit angle, strip across the slit) -> shifts along the slit -> weights
      -> sky stack (search, flags) + detector stack + one stack per position + A-B  -> stacks/review/NAME_review.html
    marks -> apply -> each frame reduced again into stacks/frames/, object at its own column -> combined spectrum
