# Feature Specification: Blue Grism, Centre Slit and 2×2 Binning

**Feature**: `005-more-setups` · **Created**: 2026-12-31 · **Status**: Approved by the observer 2026-12-31; plan not written yet · **Target**: v0.5 ·
**Constitution**: v1.2.1 · **Builds on**: 002, 003, 004
**Input (user)**: "yes please set these up -- what do you need from me relative to the red grism in terms of info, to extract these?"

## What this adds

| Set-up | Guide coverage | Measured on our arcs | Frames waiting |
|---|---|---|---|
| red, 2.10″ centre, 1×1 | 5600–9400 Å | 5501–9618 Å, 1.01 Å/px | 3 |
| blue, 2.05″ high, 1×1 | 4150–7050 Å | 4135–7042 Å, 0.71 Å/px | 9 |
| blue, 2.05″ high, 2×2 | 4150–7050 Å | 4135–7039 Å, 1.42 Å/px | 8 |

Guide: [KOSMOS user guide](https://www.apo.nmsu.edu/mainpage/kosmos/kosmosguide/), read 2026-12-31. Today `check_setup` stops with
"not supported yet" for all three.

## What was measured before this spec

Scratch scripts on real arcs at the slit centre. 005 must turn them into commands (FR-010).

**The pyKOSMOS templates fit, although their slits are narrower.** The slit position sets the wavelength range, not the width.

| Set-up | Template | Shift | Correlation | Next best |
|---|---|---|---|---|
| red centre | `1.18-ctr` | −5 px | 0.88–0.94 | 0.13–0.16 |
| blue high 1×1 | `0.86-high` | +5 to +6 px | 0.91 | 0.30 |
| blue high 2×2 | `0.86-high`, averaged by 2 | +2 px | 0.86 | 0.31 |

**Line fits** (Chebyshev order 4; each line is left out once to measure the error):

| Set-up | Lines used | Scatter | Left-out error | Widest gap without a line |
|---|---|---|---|---|
| red centre | 72 of 73 | 0.09 Å | 0.10 Å | 220 Å |
| blue high 1×1, three arc sets of one night | 46–48 of 47–49 | 0.08–0.09 Å | 0.09–0.11 Å | 335–460 Å (4702–5162 Å) |
| blue high 2×2, internal lamps | 49 of 50–51 | 0.12 Å | 0.14 Å | 335 Å |
| blue high 2×2, truss lamps with He | 42 of 42 | 0.12 Å | 0.15 Å | 364 Å (5047–5400 Å) |

- Internal and truss lamps agree within 0.2 Å over the whole blue range.
- Flexure between the first and last arc set of 2026-01-18: up to 0.26 Å.

## Differences from the red low set-up

| Topic | Red low, today | New |
|---|---|---|
| Arc frames | one frame with Ne+Ar+Kr | blue: one frame per lamp, 1–3 minutes apart, to be combined |
| Lamp lines | 5330–8928 Å | blue needs lines from 4158 Å; red centre up to 9425 Å |
| Sky lines for the shift between arc and sky | 15–17 lines | blue has few: Hg 4358 and 5461, [O I] 5577, 6300 and 6364, Na 5890 |
| Frame size | 4096 × 2148 | 2×2: 2048 × 1124; every length in pixels halves |
| Lamp names | internal only | the headers of 2026 also name the truss lamps (`HE-TR`, `NE-TR`, `AR-TR`, `BQTZ-TR`) |
| Slit names | `2.0-low` | `2.05-high` = `2.0-high`; `2.10-ctr` = `2.1-ctr` (one 2″ slit per position in the guide) |

## User Stories

### US1 — Blue spectra with wavelengths (P1)
As the observer I want the blue nights reduced and reviewed like the red ones.

**Independent Test**: sources of known S/N added to a real blue frame of each binning, reduced with the printed commands only.

1. **Given** separate Kr, Ne and Ar frames, **When** a night is sorted, **Then** each set taken together is used as one arc.
2. **Given** a set with a missing lamp, **Then** the nearest complete set is used and the page and header say so.
3. **Given** a blue frame, **Then** its wavelengths are checked on its own sky lines, and the number of lines used is in the header.

### US2 — 2×2 binning (P1)
**Independent Test**: a real 1×1 frame with added sources, binned 2×2 by software, gives the same candidates as unbinned.

1. **Given** a binned frame, **Then** limits given in arcsec or unbinned pixels are converted once, in one place.
2. **Given** a decision or offset, **Then** columns are those of the file, and the page says "2×2".

### US3 — Red centre slit (P2)
**Independent Test**: as US1, on the red centre frames.

1. **Given** the headers report no order-blocking filter, **Then** the spectrum carries a warning that light bluer than half the
   wavelength may be mixed in. The atmosphere stops most light below about 3700 Å, so this can matter beyond about 7400 Å.

### US4 — Labels follow the position (P1)
**Independent Test**: headers with a wrong name, position and lamp state.

1. **Given** a name that does not fit the position, **Then** the target is taken from the position, and the original name is kept in
   the table (observer, 2026-12-31).
2. **Given** a frame labelled flat without a lamp, **Then** it is a flat if it lasts 10 minutes or less and other evidence supports it,
   otherwise science (observer, 2026-12-31).

## Requirements

- **FR-001** The three set-ups MUST be accepted; all others MUST still stop with a clear message.
- **FR-002** Results of red low frames MUST NOT change.
- **FR-003** The template MUST be chosen by grism and slit position. A match below 0.4, or not clearly above the next best, MUST stop.
- **FR-004** Added lamp lines MUST come from NIST, with their source listed, and each MUST be seen in our arcs.
- **FR-005** Lamps MUST be fitted so that a line of one lamp cannot be taken for a line of another.
- **FR-006** With too few sky lines the correction MUST be a constant, and without any it MUST be marked "arc only".
- **FR-007** Gain, read noise and saturation MUST be measured for 2×2 by photon transfer before they are used.
- **FR-008** Tilt, sky model, searches, flags, slit match and page MUST work in both binnings.
- **FR-009** The dither and star checks MUST use arcsec per binned pixel.
- **FR-010** Every number in this spec MUST be reproducible by a command in the repository.

## Success Criteria

- **SC-001** Arc error on left-out lines ≤ 0.2 Å (1×1) and ≤ 0.3 Å (2×2), at 5 places along the slit.
- **SC-002** Sky lines after correction: scatter ≤ 0.5 Å (1×1) and ≤ 0.8 Å (2×2).
- **SC-003** Added sources of S/N_opt ≥ 30: at least 90% listed in each set-up. Lower levels reported, no pass level.
- **SC-004** All 20 waiting frames reduced or stopped with a reason.
- **SC-005** Red low frames: same candidate lists and spectra as before.
- **SC-006** Held-out: one night per grism is named before any limit is tuned, and is searched once.

## Answered by the observer or the data

- Name against position → position (2026-12-31).
- Dispersion, lamps, coverage → arcs and the guide; nothing needed from the observer.
- Order-blocking filters → not used (observer, 2026-12-31; both filter wheels say `empty` in every frame of all nights). The guide pairs blue high
  with GG-395, red low with GG-455 and red centre with OG-530. US3 scenario 1 therefore applies to **every** red frame, red low included. Size
  of the effect not measured.
- Blue nights → two on sky, 2026-01-18 (1×1) and 2026-01-20 (2×2). The arcs fit only the blue high template (correlation 0.84 and 0.83, next
  best 0.15 and 0.16), and the 5577 Å sky line and object traces are where they should be. So one night can be held out and one used
  for tuning.

## Open questions for the observer

1. Is one of the blue nights 2026-01-18 or 2026-01-20 to be held out? Proposed: 2026-01-18, the 1×1 night.

## Gates before the plan (constitution)

- [x] Observer approves this spec (2026-12-31)
- [ ] Upstream check: PypeIt and pyKOSMOS on blue KOSMOS data and binning
- [ ] Reference notebooks and `resources/` consulted
- [ ] A failing test for each Success Criterion before the code

## Out of scope

Flux calibration and correction of second-order light; other slits; stacking (006).
