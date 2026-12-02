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

## What Phase 2 must change (not Phase 1 bugs)

1. **Layer types.** The model profile has no layer types, so the estimate charges KV cache to every
   layer. Qwen3.5 keeps KV in only 1 layer in 4 and a small fixed state in the other 3. The profile
   needs a per-layer type list from the locked `config.json`, passed to the estimator (Mohit,
   P2-E). Until then the estimate has the wrong shape for Qwen3.5: too high at long contexts, and
   missing the linear-attention state. B3 already refuses layer types the estimator does not model
   (spec 0004).
2. **Concurrency.** Phase 1 accepts one request only. The demo runs and spec 0003 use 1, 2 and 4,
   and E1 showed that 4 users with long questions is exactly where the 9B stops fitting. The
   estimate already multiplies KV by concurrency, so lifting this is a change to the limit check,
   plus tests at 2 and 4.
3. **Measured input.** Every candidate is written with `simulation: true` whatever the input. When
   the limit check accepts measured input, the candidate must carry the input's `source` and
   `simulation` instead, in the same change, or measured candidates would be labelled simulated.
4. **Snapshot IDs.** Plan IDs ignore budgets and the model revision by design, so a changed
   measurement must always come with a new `snapshot_id`. The Phase 2 profiler must never reuse
   one.

## Size with three Macs

Enumeration stays complete, which is what makes B0–B3 comparable, but it grows quickly:

| Model | Layers | 2 Macs | 3 Macs |
| --- | --- | --- | --- |
| Qwen2.5-7B (Phase 1) | 28 | 56 | — |
| Qwen3.5-9B | 32 | 64 | 2,979 |
| Qwen3.5-35B-A3B | 40 | 80 | 4,683 |
| Qwen3.5-27B | 64 | 128 | 12,099 |

Twelve thousand candidates is still quick to evaluate, but the output file grows to every
candidate with its per-stage memory terms. Worth checking its size on the first three-Mac run
before deciding whether the file needs a summary mode. No change now.

## Nits (no change needed for Phase 1)

- The KV bound uses `prompt + max_new_tokens` tokens. The last generated token never needs its own
  KV entry, so this is one token conservative. Fine as a bound.
- `weave.estimator.memory` has its own copy of the positive-integer check that
  `weave.contracts.reading.positive_int` already provides. It can use the shared one when the
  estimator changes for layer types.
- The command reads the state file without naming an encoding. JSON is UTF-8, so this only matters
  on a machine with another default; `read_text(encoding="utf-8")` would make it explicit.

## Decision

**Urmi: approve** `weave.scheduler.candidates` for Phase 1 as its long-term owner. No code change
is needed now. The four Phase 2 changes above are mine to plan with Mohit (estimator) and Jainil
(runtime), when the new model lock lands.

## Out of scope for this note

- Re-running the Phase 1 acceptance numbers (unchanged).
- Changing the committed schemas, the simulated fixture or the golden file.
- The estimator's own review (Mohit, `meetings/2026-11-08-mohit-owner-review.md`).
