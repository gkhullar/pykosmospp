# Nights Used to Tune and to Test (004/T005)

Fixed 2026-12-31 from headers and observing logs only. No pixel of a new night had been read, and no limit changed since the plan.
Dates are UT. Exposures are spectra of the sky longer than 100 s.

| Night | Set-up | Exposures | Pointings | Use |
|---|---|---|---|---|
| 2025-02-01 | red, 2.0-low, 1×1 | 6 | 2 | **tuning** (two of the exposures are the frames used for 002 and 003) |
| 2025-08-19 | red, 2.0-low, 1×1 | 4 | 1 | **tuning** |
| 2025-02-08 | red, 2.0-low, 1×1 | 1 | 1 | **held out** |
| 2025-03-03 | red, 2.0-low, 1×1 | 7 | 2 | **held out** |
| 2025-02-08 | red, 2.10-ctr, 1×1 | 3 | 1 | set-up not supported yet (005) |
| 2026-01-18 | blue, 2.05-high, 1×1 | 9 | 4 | set-up not supported yet (005) |
| 2026-01-20 | blue, 2.05-high, 2×2 | 8 | 4 | set-up not supported yet (005) |
| 2025-06-24, 2025-07-23, 2026-02-17, 2026-05-15 | various | 0 | 0 | calibrations only; not on sky |

**Rules**

1. Limits may be changed on the tuning nights only, and are frozen in one commit before a held-out night is searched.
2. Held-out nights are searched once with the frozen limits. The observer marks some of their frames with flags and z hidden.
3. If a limit is changed after that, these nights no longer count as held out.
