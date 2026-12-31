# Contract: Review Files and Header Keywords

## Decisions file, `review/<frame>_decisions.csv`

The page saves it as `<frame>_<YYYYMMDDThhmmss>_decisions.csv`, with the time from `DATE-OBS`.

| Column | Required | Content |
|---|---|---|
| `column` | yes | detector column at mid-frame |
| `decision` | yes | `real`, `not_real`, `same`, `unsure` |
| `same_as` | with `same` | column of the other object |
| `note` | no | free text |
| `date_obs` | no | `DATE-OBS` of the frame; if present, it must match |

Files made with v0.3 (`column,decision,note`) stay valid. In a folder, a file without `date_obs` is not picked up automatically,
because the same frame number can occur on several nights. It must be named explicitly.

`apply` stops before anything is changed if a file has an unknown decision, `same` without `same_as`, a wrong `date_obs`, or a
`same_as` that matches no candidate, the candidate itself, or one marked `not_real` or `same`.

## Command

    kosmos-reduce apply OUT [--decisions FILE_OR_FOLDER ...]

Without `--decisions` it applies the files already in `OUT/review/`. `kosmos-reduce review` keeps working as in v0.3.

## Header keywords

| Keyword | Where | Values |
|---|---|---|
| `REVSTAT` | every product of the frame | `none`, `partial`, `complete` |
| `REVIEW` | spectra | the decision for this object, empty if none (as in v0.3) |

## Candidate table, new columns

`same_as`, `defect_col`, `defect_depth`, `overlap_with`, `overlap_share`, `star_dist`, `star_npix` and `not_checked`. The last lists the
checks that were not possible (`defect`, `star`), so that a missing flag is never mistaken for "nothing there".
