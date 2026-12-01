# Spec 0004: Frozen profiled static placement (baseline B3)

- **Status:** accepted as the B3 design (pull request #6, reviewed by Mohit and Jainil). Spec only:
  no code until Mohit's T16 measurement format exists, and the stage-profile fields are confirmed
  then
- **Owner:** Urmi (placement policies; schedule task T18, spec half). The stage profile is a
  proposal for Mohit (T16, gate P2-E)
- **Branch:** `docs/urmi-b3-spec`
- **Governs:** README milestone M3 ("measured-performance splits") and the frozen profiled static
  baseline of guide v2 section 14, under interface 2.0.0
- **Related:** spec 0002 (B0–B2), spec 0003 (B3 is the reference arm)

## Problem Statement

RQ1 is judged against B3. If Weave only beats the equal split (B1) or the memory-proportional split
(B2), that shows speed information helps, which published systems already use. It does not show
that **live** information helps. B3 must therefore be the strongest static choice we can make:
chosen from real measurements, once, and then kept.

Two facts make a naive B3 wrong:

- **Layers are not identical in current models.** Qwen3.5 repeats three linear-attention (Gated
  DeltaNet) layers and one full-attention layer; Gemma 4 mixes sliding-window and full-attention
  layers; MoE models have very large but sparsely used layers. One time per layer, or one memory
  cost per layer, misplaces load.
- **Cost depends on the workload.** Prefill time grows with prompt length, full-attention cost grows
  with context, and linear-attention cost does not. A profile taken at one length does not predict
  another.

## Prior art and how B3 relates to it

| System | How it splits | B3's relation |
| --- | --- | --- |
| exo | Layers in proportion to device memory | That is our B2 |
| prima.cpp (Halda) | Models compute, communication, disk and memory together; picks devices and layers | Closest to B3; B3 is the contiguous-pipeline, measured version |
| dnet | Solver over compute, memory and disk | Same family as B3 |
| PipeLive, DynaPipe | Re-split at runtime on GPUs | That is what Weave adds over B3 |

## Solution

B3 reads the candidate set (spec 0001) and one measured **stage profile**, predicts the latency of
every memory-feasible candidate from the profile, and chooses the fastest. It is **frozen**: chosen
once from that profile and candidate set, under baseline conditions, and kept for every scenario of
the evaluation, however the workload or the Macs change. That is exactly the difference Weave's
live signals have to justify.

Like B0–B2, B3 chooses a candidate by plan ID and never builds its own layout or re-estimates
memory. It writes a decision record with policy name `profiled_static`.

## Implementation Decisions

### Stage profile (proposal for Mohit, T16 / P2-E)

One JSON file per profiling session, measured on the real Macs with the locked model:

- **Identity:** `schema_version`, `source`, `simulation`, `profile_id` (prefixed `SIMULATED-`
  exactly when simulated), `model_id`, `model_revision`, quantization, KV-cache precision,
  `git_commit`, and the run IDs it was computed from.
- **Conditions:** the cluster (chips, RAM, GPU wired limit), backend and link, macOS and library
  versions, power state, thermal state at start and end, and swap at start and end. A profile taken
  under induced load, on battery, or with swap in use is refused.
- **Per device and per layer type.** A layer's type has two parts:
  - its attention kind: `full_attention`, `linear_attention` or `sliding_attention`;
  - its feed-forward kind: `dense` or `moe`.

  For example, every layer of Qwen3.5-35B-A3B is MoE, and 30 of its 40 layers use linear
  attention, so it has two types: `linear_attention`+`moe` and `full_attention`+`moe`. Times are
  attributed to logical stages (device and layer range) and then rolled up by type. Each type
  records:
  - `prefill_ms_per_layer` at **at least two prompt lengths** (for example 1024 and 4096 tokens), so
    the reader can fit time as a function of length instead of assuming one length fits all;
  - `decode_ms_per_layer` at **at least two context lengths**, because full-attention decode slows
    as the context grows and linear attention does not. They must span every context the workload
    reaches, from the prompt length to prompt plus output: for 4096-token prompts and 128 output
    tokens, at least 4096 and 4223. Otherwise the last decode steps fall outside the measured range
    and are refused;
  - each value as a median with its sample count and its p95, so the spread is visible.
- **Per connected device pair** (ordered, with backend): the time for one boundary hand-off of the
  hidden state at prefill size (prompt tokens × hidden size × bytes per value) and at decode size
  (one token), each as median, p95 and sample count, with the payload in bytes, so no reader has
  to guess the data type.
- **Per device group:** any collective the model's forward pass ends with (for example an
  all-gather of the hidden state), at prefill and decode size, **measured, not assumed**. The Qwen2
  behaviour seen on the M4 is checked again for each new model. For Qwen3.5 in the locked mlx-lm
  0.32.2, reading the code shows the same all-gather
  (`docs/research/2026-11-30-mlx-lm-qwen3.5-pipeline.md`).
- **Per device, the work outside the layers:** the embedding lookup, the final norm and the output
  head, at prefill and decode size. After the all-gather, **every** Mac runs the final norm and the
  output head on the full hidden state. This is not small: Qwen3.5's head has a 248,320-token
  vocabulary, about one tenth of the 9B model's weights.
- **Layer-type map:** the per-layer type list read from the locked `config.json`, checked against
  how the installed mlx-lm actually builds the model. For Qwen3.5, mlx-lm 0.32.2 ignores
  `layer_types` and uses `full_attention_interval` instead (same note). A disagreement is refused.
- The stage profile is a new measurement file. It is not the Phase 1 parameter profile
  (`weave.profiler.model_profile`, weights only), and it does not reuse that profile's IDs.

### Prediction at concurrency 1

For a candidate with stages `s` on devices `d(s)`, layers `l` in each stage, and boundaries `b`:

```
prefill(P)  = Σ_s Σ_{l in s} prefill_ms[d(s), type(l), P]  + Σ_b prefill_transfer_ms[b, P] + prefill_collective_ms + prefill_outside_ms[P]
decode(C)   = Σ_s Σ_{l in s} decode_ms[d(s), type(l), C]   + Σ_b decode_transfer_ms[b]    + decode_collective_ms + decode_outside_ms
end_to_end  = prefill(P) + Σ_{t=1}^{G−1} decode(P + t)
```

- `*_outside_ms` is the work outside the layers. The embedding lookup runs once, on the Mac with
  the first layers. The final norm and the output head run on every Mac at the same time, so they
  count once, at the time measured on the Mac with the first layers: that Mac needs the new token
  before it can start the next step. A single-device candidate has the same term, measured on that
  device.

- `P` is the prompt length and `G` the number of generated tokens of the profile's declared
  workload. Values between measured lengths are interpolated linearly, and values outside them are
  refused, never extrapolated.
- Stage times are **summed**, not maximized: one autoregressive request does not overlap the
  stages.
- A single-device candidate has no transfer and no collective term. Single-Mac plans compete on the
  same measured footing, so "do not distribute" can win (RQ2).
- **Throughput objective (defined, not used in v1):** with several requests in flight and an
  actually overlapped pipeline, the slowest stage including its outgoing transfer is the
  bottleneck. B3 v1 uses latency only, because our runtime serves one request at a time and P2-E
  has not shown overlap; switching objective needs its own review.
- `mlx_lm.server`, which spec 0006 uses for baselines, does batch requests that arrive together. So
  B3 is chosen at concurrency 1, but measured at 1, 2 and 4 like every arm (spec 0003). If B3's
  choice is worse at higher concurrency, the report says so; it is not re-chosen.

### Memory

- B3 trusts the candidate's `memory_feasible` verdict and never re-estimates memory.
- The estimator (Mohit) must:
  - count KV cache only for full-attention layers;
  - cap sliding-window KV at the window;
  - add the fixed state of linear-attention layers;
  - charge the embedding table and the output head to **every** stage, because each pipeline stage
    keeps both (about 1.07 GiB per stage for Qwen3.5-9B; sizes in the research note above);
  - count **all** experts of an MoE layer in memory. Only a few experts run per token, which saves
    time, not memory: every expert's weights stay loaded.

  Until it does, B3 refuses a model whose layer types the estimator does not model, instead of
  silently trusting a wrong estimate.

### Choice and ties

The eligible candidate with the lowest predicted end-to-end latency, compared after rounding to
whole microseconds. Ties go to fewer stages (distributing costs communication), then the larger
smallest headroom, then the earlier candidate in the candidate file.

### Frozen

- B3 is chosen once per (candidate set, profile) pair, at the profile's baseline workload, and the
  evaluation runs that one plan in every scenario.
- A plan that later fails or runs out of memory is counted, not replaced.

### Prediction check

Before B3 is used as the reference, its predictions are compared with measured runs of at least two
splits (the equal split, for example `[16, 16]` for the 32-layer Qwen3.5-9B, and an unequal
split). The prediction error is reported (this is
Mohit's research question). If the error is larger than the gap between the best and second-best
candidate, the report says that B3's choice is within prediction error.

### Decision record and schema

- The record follows spec 0002 with `policy: "profiled_static"`, the chosen plan ID, the outcome,
  and a reason that states the predicted end-to-end time and its two runners-up. It also names the
  profile by ID and SHA-256.
- Team decisions on pull request #4:
  1. The decision schema in `experiments/policies/schemas/v2/` is never edited in place, so B3's
     fields go in a **new schema folder**.
  2. A B3 choice rests on measured inputs while the record format fixes `simulation: true`, so the
     new schema adds an explicit **`inputs_measured`** field.

### Refusals (`ValueError` naming the field)

No profile; `source`, `simulation` and ID prefix that disagree; a simulated profile with a measured
candidate set or the other way round; a model, revision, quantization or KV precision different
from the candidates'; a layer-type map that differs from the model's config; a device or a needed
link missing from the profile (never guessed from another); a workload length outside the measured
range; a profile taken under induced load, on battery or with swap; a zero, negative or non-numeric
timing.

## Testing Decisions

- When code follows (spring, T20), tests drive the public policy function and the command with a
  simulated candidate set and a `SIMULATED-` stage profile, and assert the chosen plan ID, the
  outcome, the reason and the written record.
- Worked examples by hand:
  - a single Mac wins because the link is slow;
  - a split wins because one Mac is much faster per layer;
  - a hybrid model where counting layers equally picks a different split than counting by layer
    type;
  - a long prompt that changes the choice relative to a short one, through interpolation;
  - a tie broken by stage count;
  - summed and maximum stage time giving different choices.
- One invalid-input table for the profile, one case per refusal, asserting the field.
- Prior art: `tests/test_policy_memory_proportional.py` and `tests/test_policy_input.py`.

## Out of Scope

- Measuring anything: the profile is T16 / P2-E (Mohit, two Macs).
- The profile reader and the policy code: they wait for T16's actual format, so this semester has
  the spec only.
- The adaptive policy and any re-evaluation (gates P3–P4).
- Tensor parallelism, and device orders beyond those the generator already lists.

## Plan

1. **Spec:** this document.
2. **Profile format:** Mohit confirms or changes the stage-profile fields when T16's measurement
   format is fixed; this spec is updated to match.
3. **Estimator support:** per-layer-type memory in the estimator (Mohit), before B3 runs on a
   hybrid model.
4. **Reader and policy (spring, T20):** test-first, under Urmi's account.
5. **Prediction check and choice on real data (spring, T20):** compare predictions with two measured
   splits, then record B3's decision.
