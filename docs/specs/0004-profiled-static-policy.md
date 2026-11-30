# Spec 0004: Frozen profiled static placement (baseline B3)

- **Status:** draft for review. Spec only: no code until Mohit's T16 measurement format exists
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

