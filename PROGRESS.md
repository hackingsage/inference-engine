# PROGRESS

Update at the end of every session. Paste it to your mentor (Claude) at the start of the next one.

## Status
- **Current milestone:** M0: Orientation (see docs/JOURNEY.md)
- **Started:** 2026-12-12
- **Pace:** ~5 h/week

## Done
- [x] Reference stack built and verified (Rust engine, Go gateway, Python agent): 2026-12-12

## Measurements (always before → after)
| Date | Change | Model | Threads | Decode tok/s | Prefill ms/token | Notes |
|---|---|---|---|---|---|---|
| 2026-12-12 | reference baseline | SmolLM2-360M Q8_0 | 22 | 16.4 | ~65 | compute-bound (scales with threads) |

## Open questions
- Why is 6 threads slower than 4? (M0/M4)

## Weak spots to revisit
- (fill in after quizzes)

## Journal (5 lines per milestone: what surprised me, what I'd do differently)
