# Report: 008 One Sheet per Object

Measured 2026-12-31 on all reduced frames (7 folders, 13 targets with spectra, 2 set-ups).
Target names, positions and redshifts stay out of this file.

## What was wrong

- **Slit placement.** The search along the slit covered ±80 columns (21 arcsec) around the header position. One pointing
  was about 14 arcsec outside that range, so its brightest spectrum was put on a faint smudge (zero point 22.8 instead of
  17.7). This affected the single frames as well as the stacks made from them.
- **Nothing checked the light.** A placement was judged by the pattern along the slit only.
- **Survey image.** One field has a strip without z data. Galaxies there looked green. Values are also wrong for about 12
  pixels beside the strip, so the whole band is now taken from the previous data release.
- **Joint of the two amplifiers.** Weak "objects" within 12 columns of it repeat in unrelated fields. They are kept, with a note.

## Success criteria

| ID | Result | |
|----|--------|---|
| SC-001 | 17 of 21 header placements do not move. The known wrong one passes the light check (correlation 0.72 → 0.85), and its star matches a DESI spectrum. Three others moved and are marked uncertain | **met, with 3 open** |
| SC-002 | Leave one out, S/N ≥ 5: g−r at most 0.09 (6 objects); r−i 0.11, 0.13, **0.17** (3); r−z at most 0.28 (4) | **r−i missed by 0.02** |
| SC-003 | Both objects with an earlier redshift of ours agree with DESI within 0.002 | **met** |
| SC-004 | Tests use local files only | **met** |

Printed colour errors are those of SC-002 combined with photon noise, and the noise is tripled below S/N 5.

## Limits

- The constants of the centre slit rest on two objects that differ by 0.20 mag.
- Colours below S/N 3 are often wrong by 1 mag or more. They do not identify an object.
- Four fields had placements marked uncertain by the image match or the light check. The sheet says so in red.
- DESI covers only some of the fields.
- "Extra light" on many S/N < 1 entries means noise, sky residuals or a neighbour's wings.

## Stacks

The observer did not accept the stacks (006/T013). The command stays, labelled experimental; the work is planned for 1.0 (006/T016).

## Tests

Full suite: 382 passed, 0 failed, 0 skipped. Documentation builds with `-W`.
