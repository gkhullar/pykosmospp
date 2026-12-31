# Report: 005 Blue Grism, Centre Slit and 2×2 Binning

Run on 2026-12-31. `SORTED` is the folder written by `kosmos-reduce inventory RAW --sort SORTED`.

## 1. Success criteria

| Criterion | Result | Command |
|---|---|---|
| SC-001 left-out arc error ≤ 0.2 Å (1×1), ≤ 0.3 Å (2×2), 5 places | **met**: red centre ≤ 0.08 Å (1 set), blue 1×1 ≤ 0.06 Å (3 sets), blue 2×2 ≤ 0.15 Å (5 sets) | `scripts/arc_check.py SORTED/NIGHT` |
| SC-002 sky-line scatter ≤ 0.5 / 0.8 Å | **met**: see §3 | keyword `SKYRMS` of every spectrum |
| SC-003 ≥ 90% of S/N_opt ≥ 30 listed | **met**: 39 of 39, §2 | `scripts/source_recovery.py` |
| SC-004 all 20 frames reduced or stopped with a reason | **met**: 20 reduced, 0 stopped. Four short or shallow frames show no object above the extraction limit | — |
| SC-005 red low unchanged | **met**: 20 products of two frames, every value identical to v0.4 | `scripts/compare_products.py OLD NEW` |
| SC-006 held-out night searched once | **met**: 2026-01-18, after commit `93bb5e1` froze the limits | §2 |

## 2. Added sources

Sources of FWHM 1.8″ and constant light per row, added to the **raw** frame, at least 12 detector pixels from listed candidates (40 from very
bright ones). Entries: listed of added, within 6 detector pixels.

| Set-up | Frames | S/N_opt 15 | 30 | 60 |
|---|---|---|---|---|
| red centre | 1, seeds 5–7 | 2/3 | 6/6 | 3/3 |
| blue 2×2 (tuning night) | 2, seeds 1–4 | 3/4 | 8/8 | 4/4 |
| blue 1×1 (**held out**) | 5, seeds 11–16 | 6/6 | 12/12 | 6/6 |

Lists hold about 20 candidates per frame, so an empty place is matched by chance in roughly 20% of cases. This matters for S/N 15, where a
source is often found by the joint search only (z 5–9).

## 3. Wavelengths

| Set-up | Template correlation (next best) | Arc scatter | Sky lines used | Sky scatter |
|---|---|---|---|---|
| red centre | 0.81–0.90 (≤ 0.14) | 0.04–0.07 Å | 14 | 0.14–0.18 Å |
| blue 1×1 | 0.88–0.92 (≤ 0.27) | 0.03–0.05 Å | 5–7 | 0.04–0.30 Å |
| blue 2×2 | 0.77–0.86 (≤ 0.27) | 0.05–0.12 Å | 6–7 | 0.06–0.30 Å |

- The numbers of spec.md came from a scratch script with order 4 and per-lamp line lists of its own; those here are from the pipeline and
  replace them. No line is used between 4702 and 5038 Å (2×2) or 5117–5188 Å (1×1).
- Independent check: Mg b (5175 Å) and Na D (5890 Å) of foreground stars in two blue frames lie at their rest wavelengths.
- Flexure between the first and the last arc set of a night: 0.24 Å (2026-01-18), 1.24 Å (2026-01-20). The nearest set is used,
  and the remaining shift is taken out with the sky lines.
- With so few blue sky lines the scatter does not test the solution below 5461 Å. The Balmer lines of three stars do: measured minus rest is
  +0.7 to +1.5 Å at Hγ (4340 Å), −0.2 to +0.3 Å at Hβ and −0.7 to −0.1 Å at Hα (scratch measurement, stellar velocities unknown). The
  difference between Hγ and Hα, 1.2–2.1 Å, does not depend on velocity much and shows a stretch that a constant shift cannot remove.

## 4. Detector at 2×2 (FR-007)

`scripts/photon_transfer.py BIAS_DIR FLAT...`, four flats and eight biases of each night.

| | 1×1 (2026-01-18) | 2×2 (2026-01-20) |
|---|---|---|
| Gain at 10–20 kADU, amplifiers 1 / 2 | 0.56 / 0.58 e⁻/ADU | 0.54 / 0.55 e⁻/ADU |
| Read noise | 10.4–10.5 ADU | 10.1–10.3 ADU |
| Variance stops growing (saturation) | above 243 kADU | above 244 kADU |

Used for 2×2: gain 0.55, read noise 5.6 e⁻. Check on blank sky of a science frame: scatter over predicted noise is 1.02–1.05. The 1×1 value
of 0.6 in the configuration is 3–6% higher than measured here; it was left alone (FR-002).

## 5. Found on the way

- A 60 s flat saturates 71% of the slit and spoiled the 20 s flats of the same night. Such flats are now left out.
- Sky-spline knots are a length in rows and had to be converted for 2×2: residuals at 6300 Å fell from 1.75 to about 1.4 times the noise.
- Cloud storage had duplicated links in the input folder; a file linked twice is now used once.
- Two frames carried the name of the previous target. Their products now carry the target at the telescope position.

## 6. Limits

- Red centre has one night on sky, so no held-out test. No blue frame has been marked by a person yet.
- Second-order light is announced (`ORDER2`), not measured.
- Helium and the truss lamps are not used. Their agreement with the internal lamps (spec.md) was measured with a scratch script only,
  so FR-010 is not met for that one number.
- Residuals of the brightest sky lines are 1.3–1.4 times the noise at 2×2.
