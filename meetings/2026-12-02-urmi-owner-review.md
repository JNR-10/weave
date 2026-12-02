# Urmi owner review — candidate generator (`weave.scheduler.candidates`)

- **Date:** 2026-12-02
- **Author:** Urmi Manishkumar Shah
- **Checkout reviewed:** `main` at `6a32e56`
- **Scope:** Long-term owner review required by guide §3 / interface freeze §10, where Urmi (placement
  policies) is the long-term owner of `weave.scheduler.candidates` (Phase 1 author: Jainil). Read
  together with `weave.estimator.memory`, which it calls, and its tests. Not a new measured
  experiment.

## Phase 1 checks

| Check | Result |
| --- | --- |
| Input read once into typed records; every error names its field | Pass — `_parse_state`, shared readers in `weave.contracts.reading` |
| Phase 1 limits kept apart from reading and planning | Pass — `_check_phase1_limits` is the one place Phase 2 changes |
| Half-open ranges, logical stage 0 = first layers, MLX rank 0 = last layers | Pass — `assignments`, also the one mapping `weave.runtime.launch` uses |
| Single Mac is one stage at rank 0 | Pass — `mode: single_device` |
| Every layer exactly once, every split, both device orders, every single Mac | Pass — 56 candidates for 28 layers on 2 Macs; tested for 1, 2, 3 and 28 layers |
| "Do not split" is always a candidate (RQ2) | Pass — single-Mac plans come first |
| Never selects, runs or verifies | Pass — `simulation: true`, `selected: false`, `executable: false`, `runtime_verified: false`, `selected_plan_id: null` |
| Plan ID from snapshot, profile, order and counts only | Pass — tested to ignore budgets and model revision, as the guide defines |
| Replicated weights charged to every stage | Pass — confirmed for Qwen3.5 too: mlx-lm keeps every non-layer tensor on every stage (`docs/research/2026-11-30-mlx-lm-qwen3.5-pipeline.md`) |
| Budget boundary | Pass — equal fits; one byte over is rejected with an excess of 1 |
| Command never overwrites its output | Pass — exclusive create, tested |
| Output feeds the placement policies B0–B2 unchanged | Pass — `weave.scheduler.policies` reads `generate`'s result once |

No blocking findings for Phase 1.
