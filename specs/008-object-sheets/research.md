# Research: 008 One Sheet per Object

## §0 Upstream check (constitution II), 2026-12-31

| Package or service | What it offers | Use |
|---|---|---|
| PypeIt 3.0.x | `pypeit_show_1dspec`, QA PNG per frame; slit-mask objects get RA and Dec. No image cutouts, no survey spectra | nothing to copy |
| pyKOSMOS 0.3.8.1, specreduce | no object pages | - |
| DESI [data access](https://data.desi.lbl.gov/doc/access/) | public: EDR and DR1. Files by healpix over HTTPS, mirror on AWS, database copies, SPARCL | files, by byte range |
| [`desi_get_dr_subset`](https://github.com/desihub/desida/blob/main/bin/desi_get_dr_subset) | downloads whole healpix (40 GB with its defaults) after reading the full redshift catalogue | directory layout only |
| Legacy viewer, `desi-spec-dr1/1/cat.json` | positions, TARGETID, redshift, survey, program, healpix in a box; 0.2 s | matching |
| SPARCL, Data Lab TAP | single spectra, catalogues | rejected: no answer or HTTP 404 on the day of the test |

DESI data are public under CC BY 4.0; the sheets name the release, the documentation links the acknowledgment.

## §1 Measured before the plan (real frames, 35 exposures)

- **Zero points.** Image magnitude minus instrumental magnitude at the trace: red grism 18.0-19.1 (*r*), blue 16.0-19.3 (*g*, clouds at
  the low end). Wrong placement: 22.8. Bumps at the amplifier joint: 20.3-25.6.
- **Range along the slit.** With 300 instead of 80 columns, 17 of 21 placements from the header do not move. Of the 4 that move, one
  becomes secure (0.72 to 0.85, zero point 22.8 to 17.0); the other three stay uncertain.
- **Coverage.** Red low slit: *r*, *i* full, *z* 42%, *g* 42%. Red centre slit: *z* 78%. Blue: *g* 94%, *r* 92%.
- **One DESI spectrum** from a coadd of 870 MB: 19 requests, 2 s.

## §2 Decisions

| # | Decision | Reason | Rejected |
|---|---|---|---|
| D1 | One constant per set-up and colour | no flux calibration; the constant hides the response of the instrument | response from a DESI galaxy: rests on one object and its slit losses |
| D2 | Filter curves of DECam in the code (50 A steps) | no new dependency | `speclite`, `sedpy` |
| D3 | The catalogue source is the one that sends most light through the slit at the trace | the slit can lie 2 arcsec beside the centre of a bright galaxy | nearest source |
| D4 | Several frames of an object on one page, one panel each | a feature in every frame is real, one in a single frame is not | co-added spectrum: v1.0 |
| D5 | Uncertain placement: picture with a warning, no magnitudes or DESI if the light check fails | a wrong identity is worse than none | always show |
