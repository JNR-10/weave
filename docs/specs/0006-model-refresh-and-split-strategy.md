# Spec 0006: Current models, how we split, and baselines for the demo

- **Status:** accepted (Qwen3.5 set) on pull request #7, Nov 30. Docs only: no code, lock or schema
  changes
- **Owner:** Urmi (placement policies, how-many-Macs decision). The model lock and the estimator
  changes are Mohit's area; the loader is Jainil's
- **Branch:** `docs/urmi-advisor-model-split`
- **Source:** advisor feedback from Prof. Kaikai Liu

## In short

- The Friday demo (Dec 4) needs three things: **real baseline numbers**, a **clear answer to "how
  do we split a model?"**, and **current models** instead of Qwen2.5.
- There is no second Mac this week, so **every demo run uses Mohit's M4 Air**.
- In the demo, **Mohit** shows the baseline results, **Jainil** explains how we split, and **Urmi**
  explains how we know it works and how it follows industry practice.

## What the advisor asked for

| # | Ask | Where we are today |
| --- | --- | --- |
| 1 | The demo must show **baseline experiments**, measured on real hardware | Our only measured run is 3 requests of Qwen2.5-7B on one Mac. That is a check, not a baseline table |
| 2 | Keep the direction, but give a **clear technical answer to "how do we split?"** | Our split logic assumes every layer costs the same. That is not true for current models |
| 3 | Follow **current practice**: Qwen2.5 is outdated | Qwen2.5-7B (2024) needs about 4.1 GiB and fits on any of our Macs, so nothing forces a split |
| 4 | Measure with **his evaluator** (`src/evaluator_main.py` in `lkk688/mlx-lab`) | We use our own runner and format, so he cannot compare our numbers with his |

## What we propose

### 1. Models

| Role | Model (4-bit) | Size on disk | Why |
| --- | --- | --- | --- |
| Fits one Mac | Qwen3.5-9B | 5.54 GiB | One Mac should win; tests "don't split" (RQ2) |
| Fits the bigger Mac only | Qwen3.5-27B | 14.95 GiB | Too big for the 16 GB Air's GPU limit |
| Needs two Macs | Qwen3.5-35B-A3B (MoE) | 18.99 GiB | Too big for a 32 GB Mac alone; fits across two |
| Optional, later | Gemma 4 (31B or 26B-A4B) | ~15–20 GB | Adds sliding-window attention, but mlx-lm 0.32.2 cannot pipeline-split it, so it needs a patched mlx-lm first |

- Qwen3.5 sizes are the MLX 4-bit checkpoints on disk, from
  `docs/research/2026-11-30-mlx-lm-qwen3.5-pipeline.md`. They include a vision part that is dropped
  at load, so the loaded weights are a little smaller. Gemma 4 sizes are still estimates.
- macOS lets the GPU use about two thirds of RAM by default; read the real limit with
  `sysctl iogpu.wired_limit_mb` on each Mac and write it down.
- Qwen4 has no downloadable weights yet (only the hosted Qwen4-Max), so it cannot run on a Mac.
- Qwen2.5-7B stays only as the Phase 1 reference. Phase 1 evidence does not change.
- Each new model needs its own model lock and both requirement locks regenerated, one on the M4
  (AGENTS.md "Ask first"). That is a separate pull request, after the demo.

### 2. How we split: pipeline parallelism

- **The idea:** each Mac runs one block of consecutive layers. When it finishes its block, it sends
  one small result (the activation) to the next Mac. One Mac, two or three: "do not split" is
  always an option (RQ2).
- **Why not tensor parallelism:** tensor parallelism cuts *every* layer across Macs, so the Macs
  must talk inside every layer for every token. Pipeline parallelism talks once per Mac boundary
  per token. Our Macs connect over Thunderbolt 4 (MLX's RING backend over TCP), where each message
  is slow to start, so fewer messages wins.
- **One more exchange per pass:** at the end of every forward pass, stock mlx-lm shares the last
  stage's hidden state with every Mac (an `all_gather`), so each Mac picks the same next token.
  For a 4,096-token prompt on the 9B that is about 32 MiB per Mac in prefill, and 8 KiB per token
  in decode. B3 (spec 0004) measures this cost instead of assuming it.
- Tensor parallelism is MLX's default and is fast over Thunderbolt 5 (JACCL). We have no
  Thunderbolt 5 Macs, so it is out of scope, and the report says so.
- **When the split changes:** only between requests, and only when the predicted gain is bigger
  than the measured cost of switching (RQ1, RQ3).

### 3. Split by what each layer really costs

Current models mix different kinds of layers:

| Layer type | Memory that grows with the conversation | Seen in |
| --- | --- | --- |
| Full attention | KV cache, grows with every token and every request | All models |
| Linear attention | Small fixed state, does not grow | Qwen3.5 |
| Sliding-window attention | KV cache, capped at the window size | Gemma 4 |
| Mixture of experts (MoE) | Large weights, but only a few experts run per token | Qwen3.5-35B-A3B, Gemma 4 26B-A4B |

So splitting by layer count, or by memory alone, can overload one Mac. Weave estimates each Mac's
share as:

```
memory(stage) = layer weights
              + per-layer state (by layer type, context length, number of requests)
              + shared weights + working space + safety margin

time(stage)   = measured time per layer type on that Mac, added up
```

- Candidates are still blocks of consecutive layers; only the cost per layer changes.
- The memory estimator (Mohit) counts KV only for full-attention layers, caps sliding-window KV,
  and adds the fixed state of linear-attention layers. The layer types come from the model's
  `config.json`.
- The B3 profile (spec 0004) times each layer **type** on each Mac.

**Checked in the mlx-lm source (Jainil, pull request #8,
`docs/research/2026-11-30-mlx-lm-qwen3.5-pipeline.md`):**

- mlx-lm 0.32.2, the version we already lock, splits Qwen3.5 unequally with `pipeline()`, using
  the same rank mapping as Qwen2. Gemma 4 cannot be split.
- The Qwen3.5 forward pass ends with the same `all_gather` as Qwen2, so spec 0005's
  token-agreement check still applies.
- Qwen3.5 repeats 3 linear-attention layers, then 1 full-attention layer, so only 1 layer in 4
  holds KV cache. Gemma 4 repeats 5 sliding-window layers, then 1 full-attention layer.

### 4. How we measure baselines (the advisor's way)

- Serve the model with `mlx_lm.server`, which speaks the OpenAI API. Later Weave serves the same
  API, so the same evaluator measures Weave and every baseline.
- Run `evaluator_main.py --action speed` with his defaults: batch sizes 1, 2 and 4; prompts of
  1024 and 4096 tokens; 128 output tokens; at least 3 repeats per setting.
- Report TTFT, TPOT, prefill and decode tokens per second, and peak memory.
- Write down: the Mac (chip, RAM, GPU limit), macOS, mlx and mlx-lm versions, model revision,
  power and thermal state, and anything else running.
- The M4 Air has no fan and slows down when hot. Keep it plugged in, close other apps, and let it
  cool between settings.
- Use a separate virtual environment for the evaluator and newer mlx-lm, so the project's locked
  `.venv` does not change.
- Raw output goes to the team Drive, not the repository. These runs are exploratory and outside
  the Phase 1 evidence contract.
- **Plain-language guide, exact commands and known pitfalls:** `docs/advisor-evaluator.md`.

### 5. Experiments

| ID | When | What | What we expect |
| --- | --- | --- | --- |
| E1 | Done, Dec 1 | Qwen3.5-9B on Mohit's M4 Air (B0, single Mac) | The single-Mac reference numbers. **Result:** 3 runs; 11 of 12 settings ran every time. 4 users with different ~4K-token questions failed in all 3 runs, with MLX peak memory about 12.05 GiB (issue #11) |
| E2 | Done, Dec 1 | Qwen3.5-27B on Mohit's M4 Air | Does not fit, or swaps heavily: this is why splitting exists. **Result:** does not fit. It loaded at 14.09 GiB, then ran out of GPU memory on the warm-up question, before any setting; swap grew from 3.45 to 6.36 GiB (issue #12) |
| E3 | After the demo, once a second Mac is available | Qwen3.5-27B split equally across two Macs (stock mlx-lm) | First real two-Mac baseline (B1) |
| E4 | After the demo, optional | The same model under exo | Outside reference point |

A failed or out-of-memory run is a result. We report it, not hide it.

**What E1 and E2 show:** a model's size alone does not decide whether one Mac is enough. The 9B
loads in about 5.5 GiB, yet fails once 4 users send long questions, because memory grows with
the number of users and the length of their questions (peak about 12 GiB). The 27B does not fit at all. This is why Weave estimates memory from the
workload, and why splitting across Macs is needed.

## Who does what until Friday (Dec 4)

### Mohit: baseline runs

| By | Task |
| --- | --- |
| Done, Dec 1 | Set up a separate environment with the advisor's evaluator and an mlx-lm that loads Qwen3.5. Check that Qwen3.5-9B and 27B (4-bit) download and load. If not, tell the team the same day |
| Done, Dec 1 | Run E1: all 6 settings (batch 1/2/4 × prompt 1024/4096), 3 repeats each |
| Done, Dec 1 | Run E2 with a time limit per setting (for example 10 minutes). Write down exactly how it fails: load error, out of memory, or heavy swap |
| Thu Dec 3 | Raw output to Drive. One results table for the demo, with the Mac details |
| Before Fri | Review PRs #5 and #6 |

### Jainil: how we split

| By | Task |
| --- | --- |
| Done, Nov 30 | Finish the timeout-race fix on PR #4 so it can merge |
| Done, Nov 30 | Check the three mlx-lm points in section 3 (reading code; no second Mac needed): PR #8 |
| Done, Nov 30 | Not planned: the runner for the advisor's evaluator (spec 0007, PR #9), which Mohit used for E1 and E2 |
| Thu Dec 3 | Demo slides: pipeline vs tensor parallelism, why pipeline over Thunderbolt 4, blocks of consecutive layers, cost by layer type |
| Before Fri | Review PRs #5 and #6 |

### Urmi: how we know it works, and industry practice

| By | Task |
| --- | --- |
| Done, Mon Nov 30 | PR #5: evaluation plan (spec 0003) and its statistics code: p95 latency, SLO goodput, two-level bootstrap and the better / worse / no-finding decision rule. Its closed-loop load at 1, 2 and 4 concurrent requests matches the advisor's evaluator (ask 4) |
| Done, Mon Nov 30 | PR #6: profiled static baseline B3 (spec 0004), the strongest fixed split, timed per layer type so it fits current models (asks 2 and 3) |
| Done, Mon Nov 30 | This spec: current models, how we split, the baseline protocol and the demo plan (asks 1 to 4) |
| Done, Nov 30 | Collect the team's answers to the open questions below |
| Done, Nov 30 | Answer review comments on PRs #5 and #6 (both merged) |
| Done, Nov 30 | Check how the advisor's evaluator defines TPOT, and note any difference from ours (spec 0003): see the decision below |
| Done, Dec 2 | Sign the Phase 1 interface freeze, closing gate G0 (PR #15) |
| Thu Dec 3 | Demo slides: what we measure, what makes a comparison fair, how we decide a result, and how this matches industry practice |

### Everyone

- **Thu Dec 3, evening:** full timed practice run of the demo.
- All slides in one shared deck on Drive.

## Demo plan (Friday Dec 4)

| Order | Who | Topic | Brief |
| --- | --- | --- | --- |
| 1 | Mohit | Baseline results | E1 numbers on one Mac; E2 shows a 27B model does not fit, so we need to split |
| 2 | Jainil | How we split | Pipeline parallelism by cost per layer type, and why not tensor parallelism |
| 3 | Urmi | How we know it works | Metrics, fair comparison and decision rule (PRs #5 and #6), how it matches industry practice, next steps |

Slide details are worked out while building the deck.

## If something goes wrong

Not needed for the demo: Qwen3.5 loaded, the evaluator ran, and the runner recorded how E2
failed. Kept for the runs after the demo.

- **Qwen3.5 does not load in mlx-lm:** run E1 with Qwen2.5-7B (already locked and measured), say so
  on the slide, and name Qwen3.5 as next.
- **E2 freezes the Mac:** stop at the time limit and report "did not finish in N minutes". That is
  still a result.
- **The evaluator does not run:** tell the team by Tuesday so there is time to fix it.

## Out of Scope

- Changing the model lock, the requirement locks or any committed schema: each is its own reviewed
  change.
- Code changes to the estimator, the loader or the policies.
- Tensor parallelism and prefill/decode disaggregation, unless Thunderbolt 5 hardware is available.
- Qwen4, until open weights exist.

## Open Questions for the Team

1. Do we adopt the Qwen3.5 set (9B, 27B, 35B-A3B), with Gemma 4 optional?
2. Do we use the advisor's evaluator for all speed baselines from now on?
3. Mohit runs E1 and E2 on his M4 Air before the demo: does that work for him?
4. Do we hold the model-specific parts of Phase 2 (loader assumptions, evaluation plan model ID,
   B3 per-layer timing) until the model is chosen?

**Answers (Jainil, Nov 30, on pull request #7):**

1. **Yes,** the Qwen3.5 set. Gemma 4 stays optional and comes later: the locked mlx-lm 0.32.2
   cannot pipeline-split it (`docs/research/2026-11-30-mlx-lm-qwen3.5-pipeline.md`).
2. **Yes,** for every speed table. Research claims ("Weave beats B3") still use spec 0003's method.
3. **Yes.** Mohit ran E1 and E2 on his M4 Air on Dec 1 (issues #11 and #12).
4. **Yes, hold until after the demo.** Then, in order: a new model lock (Mohit, on the M4), the
   per-layer-type memory estimator (Mohit), and updates to B3 (spec 0004) and the evaluation plan's
   model list (Urmi). The loader needs no code change, only the new lock.

**Demo run settings (same answers):**

- Thinking **off** for the demo, set on the server. Thinking on is explored later as its own,
  labelled arm.
- The Mac's default GPU memory limit is kept and recorded.
- The `different` rows are the main numbers. The `same` rows are labelled "repeated question".
- `mlx_lm.server` runs with its default options for the demo, all recorded. Tuning comes after.
- **TPOT on the slides (Urmi, Dec 2):** the evaluator's definition, writing time ÷ answer tokens,
  labelled "TPOT (evaluator)", because every demo number comes from the evaluator. Spec 0003's
  definition, ÷ (answer tokens − 1), is kept for research claims. The two differ by about 1% at
  128 tokens and are never mixed in one table.

## After Friday

1. **E3** once a second Mac is available.
2. **New model lock** for the chosen models (Mohit, on the M4), in its own pull request.
3. **Estimator and profile updates** for cost by layer type (Mohit), then the B3 spec and the
   evaluation plan updated to match (Urmi).

The team decisions on the open questions were made on pull request #7 (see the answers above).
