# Human-marked truth (constitution V; 003/T017)

- `<frame>_decisions.csv`: the observer's marks for every candidate on the review pages of 2026-12-30, unedited.
- `resolved.csv`: later rulings by the observer. A row here replaces the mark at the same frame and column.
  `same_as` names the object whose light the candidate follows.

Columns are detector columns at mid-frame. With the rulings applied: 10 real (5 objects in both frames), 22 not real,
1 same light as another object, 2 unsure.

## Held-out nights (`held_out/`, 004/T025)

- `2025-03-03.csv` (143 marks) and `2025-02-08.csv` (21): first marks, with significances and warnings hidden on the page. `extracted`, z and
  flags are those of the reduction that was marked.
- `changes_after_marking.csv`: marks the observer changed later, on pages with a corrected slit angle. Not blind; do not use to score.
- Notes and target names are left out. They stay with the observer.

## Limits

- The marks cover only what the code listed. A source that the code missed is not recorded here, so this set cannot measure
  completeness. Injections do that.
- The page showed significances and flags, so the marks are not fully blind.
- Both frames have the same pointing and night, and both were used to develop the joint search.
- `unsure` and `same` rows must not be counted as real or as not real.
