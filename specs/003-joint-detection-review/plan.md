# Plan: 003 Joint Search and Review

## Constitution Check (v1.2.1)

| Gate | Status |
|---|---|
| I. Approved packages only | numpy, scipy, astropy, matplotlib. No new dependency |
| II. Upstream check | research.md §0, 2026-12-30 |
| II. Parameter names | `snr_thresh` as PypeIt; the rest are KOSMOS extensions, listed in contracts/config.yaml |
| III. Provenance | decision, method and both significances in product headers and review table |
| IV. Detector conventions | rows spectral, columns spatial, wavelength decreases with row; slit measured from the flat |
| IV. Modules | `extraction/joint_search.py`, `extraction/review.py`, `quality/field_image.py`, `quality/review_page.py` |
| V. Injection-recovery | US1: fast tier in pytest (synthetic); real frames with `scripts/compare_pykosmos.py`, report.md committed |
| V. Human-marked truth | **Open.** The decisions file (US2) is the tool for making it; 002/T012 still needs the user |
| VI. Web frameworks forbidden | static HTML file, no server |
| VII. No skipped tests | none added |

## Data flow

    calibrate -> find_objects_single (002) -> joint_search -> review table (union)
              -> review/<frame>_decisions.csv applied -> extract -> [slit match] -> review page

## Complexity Tracking

| Choice | Why needed | Simpler option rejected |
|---|---|---|
| Channel covariance and power spectrum along the slit | the pattern changes with wavelength | one factor per column (002/F12) absorbs or hides faint sources |
| Separate list, not a replacement | user priority: lose nothing | replacing 002 would lose 10 of 160 injected curved sources that it lists |
