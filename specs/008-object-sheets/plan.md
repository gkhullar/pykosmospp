# Plan: 008 One Sheet per Object

**Spec**: spec.md · **Target**: v0.6

## Constitution Check (v1.2.1)

| Gate | Status |
|---|---|
| I. Approved packages only | numpy, scipy, astropy, matplotlib, standard library. No new dependency |
| II. Upstream check | research.md §0 |
| III. Provenance | settings in `sheets`; release, TARGETID and file of each DESI spectrum in its cached copy and on the page |
| IV. Detector conventions | unchanged |
| IV. Modules | new `quality/survey_data.py`, `quality/synthetic_colors.py`, `quality/object_sheets.py`; change in `quality/slit_identify.py` |
| V. Tests first | placement and light check on synthetic fields; colours on black bodies; byte-range reader on a local file |
| VI. References | research.md §0, §1 |
| VII. No skipped tests | none; network calls are replaced in tests |

## Data flow

    spectra_1d + reduced_2d -> place the slit (wider search) -> light check -> sky position per trace
      -> Tractor source (magnitudes) -> DESI source within 1 arcsec -> coadd row by byte range
      -> objects of all frames joined within 1.5 arcsec -> page -> sheets/<target>.pdf, sheets/objects.ecsv
