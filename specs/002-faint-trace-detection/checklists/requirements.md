# Specification Quality Checklist — 002 Faint Trace Detection

**Validated**: 2026-12-29 against constitution v1.2.0

## Content
- [x] Both user test cases covered (faint continuum → US2; line blob with N–S trace and undetected continuum → US3)
- [x] Order of operations explicit and matched to PypeIt 3.0 (FR-001, research §2)
- [x] Single-frame and A/B modes specified in every detection story
- [x] Source extent assumption (≤ 30% of slit) stated and used (sky model, flags)
- [x] KOSMOS Detector Conventions stated (constitution IV, plan.md) and measured, not assumed

## Testability (constitution V)
- [x] Every detection story has an injection-recovery Independent Test
- [x] S/N_opt defined once and used in all SCs
- [x] Matching rule for "recovered" defined
- [x] Fast tier (pytest) and full tier (CLI) defined; no conditional skipping
- [ ] Human-marked real-data truth available (T012, user action)

## Consistency
- [x] PypeIt 3.0 names used; extensions listed (contracts/findobj-config.yaml)
- [x] A vs B handled as one statistic with a config switch; benchmark task decides default (D4, T040)
- [x] Proposal C items adopted/deferred with reasons (research §10)
- [x] 001 items superseded are listed in plan.md Supersession Map and marked in 001 docs
- [x] Every FR and SC maps to tasks (tasks.md Requirement Coverage)

## Open
- [ ] Q-OPEN-1..5 in plan.md (defaults in use)
