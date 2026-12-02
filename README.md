# Weave

**Runtime-Adaptive Distributed LLM Inference Across Heterogeneous Apple Silicon Macs**

CMPE 295A/B Master's Project — San José State University, Fall 2026 / Spring 2027

---

## Overview

Large language models increasingly run on machines their users own, and memory is the binding
constraint. Apple Silicon Macs suit this shift because the GPU addresses unified memory directly,
and Apple's MLX can run one model across several Macs. Systems such as exo, dnet and prima.cpp
already split one model across consumer devices.

Splitting a model, however, does not by itself produce a good configuration. Existing systems
choose a split from largely static information (total memory, benchmarked compute, link
bandwidth), while the best split changes *within* a session:

- the KV cache grows with context length and with every concurrent request;
- background load and thermal throttling make a nominally fast Mac slow;
- current hybrid models (Qwen3.5) mix linear- and full-attention layers whose memory grows at
  different rates, so counting layers misplaces load;
- over Thunderbolt 4, pipeline parallelism adds capacity rather than speed, so sometimes the right
  answer is not to distribute at all.

**Weave is a runtime-adaptive placement scheduler built on top of MLX Distributed rather than
replacing it.** It profiles the cluster, predicts each request's memory per layer type, observes
real pipeline-stage timings, and decides *how many* Macs serve a workload and *how many contiguous
layers* each executes. It changes the plan only at request boundaries, and only when the
predicted gain beats the measured cost of switching.

## Research questions

| | Question |
|---|---|
| **RQ1** | Does live workload information improve model placement over equal and static hardware-based splitting? *(primary)* |
| **RQ2** | When is distributed inference actually useful — when should a workload use one, two, or three Macs? |
| **RQ3** | Can the scheduler detect changing conditions and pick a better configuration without restarting the cluster? |

## Status (December 1, 2026)

Phase 1, the single-Mac bring-up, is done. Phase 2 needs a second Apple Silicon Mac, which has not
been chosen yet (M5 Pro or M6). All two-Mac code is written and tested on Intel with fakes, and is
marked **unverified** until it runs on real hardware.

| Area | State | Evidence |
|---|---|---|
| Measured single-Mac baseline (B0) | Done | Qwen2.5-7B 4-bit on Mohit's M4 MacBook Air (16 GB), run `20261025T224855Z-m4air-b0-qwen7b-v2`: median TTFT 360.4 ms, TPOT 42.0 ms, end to end 1,511.7 ms, request peak 4.14 GiB; validator PASS; full token tracing costs −0.05% |
| Demo baseline E1: Qwen3.5-9B on one Mac | Measured | Advisor's evaluator, 3 runs on the M4 (16 GB): 11 of 12 settings ran every time; 4 users × ~4K tokens with different questions failed in all 3 (`server_unhealthy`, MLX peak ~12.05 GiB); issue #11 |
| Demo baseline E2: Qwen3.5-27B on one Mac | Does not fit | Loaded at 14.09 GiB, then a Metal out-of-memory error on the warm-up question, before any setting; swap 3.45 → 6.36 GiB; issue #12 |
| Planner and memory estimate | Done | 56 candidates, 15 memory-feasible on the simulated fixture (golden file); spec 0001 |
| Static placement policies B0–B2 | Done | Schema-checked decision records; equal split `[14, 14]` is 838,336,512 B over budget, memory-proportional `[1, 27]` fits (simulated); spec 0002 |
| Evaluation statistics | Done | Nearest-rank quantiles, SLO goodput, two-level bootstrap, BETTER / WORSE / NO_FINDING rule; spec 0003 |
| Profiled static baseline B3 | Specified | Per-layer-type stage profile and latency model; spec 0004 |
| Two-Mac runtime | Built, unverified | Launch view, split-aware loader, bring-up scripts; spec 0005 and `experiments/phase2/README.md` |
| Current models and split strategy | Agreed | Qwen3.5 9B, 27B, 35B-A3B; unequal `pipeline()` works for Qwen3.5 in mlx-lm 0.32.2; spec 0006 and `docs/research/2026-11-30-mlx-lm-qwen3.5-pipeline.md` |
| Runner for the advisor's evaluator | Used on the M4 | `scripts/phase2/run_evaluator.py` ran E1 and E2 and recorded their failures as spec 0007 defines; `docs/advisor-evaluator.md` |
| Interface freeze 2.0.0 (gate G0) | Signed by all three, 2026-12-02 | `meetings/phase1-interface-freeze.md` |
| Adaptive policy, reconfiguration manager | Designed | Spring 2027, gates P3–P4 |

`make check` on Intel: 566 passed, 1 skipped (the M4-only test).

**Next:** the December 4 demo, with the E1 table and the E2 outcome on the results slide (#13);
then the second Mac and gates P2-A to P2-E.

## Components

| Component | Where | Responsibility |
|---|---|---|
| Contracts | `src/weave/contracts`, `experiments/*/schemas/v2` | Interface 2.0.0: versioned JSON Schemas and shared readers |
| Profiler | `src/weave/profiler` | Measured parameter bytes per layer; live memory, stage and link profiling in Phase 2 |
| Estimator | `src/weave/estimator` | Per-stage memory: layer weights, replicated tensors, KV cache, workspace, safety margin |
| Scheduler | `src/weave/scheduler` | Candidate plans (`candidates`), static policies B0–B2 (`policies`), Phase 1 checkpoint |
| Runtime | `src/weave/runtime` | Launch view, split-aware MLX loader, lock-step generation, run outcomes |
| Telemetry | `src/weave/telemetry` | Measured single-device runner and the evidence validator |
| Evaluation | `src/weave/evaluation` | Request metrics, quantiles, SLO goodput, bootstrap intervals, decision rule |
| Scripts | `scripts/phase1`, `scripts/phase2` | Model lock and MLX probe; two-Mac bring-up; evaluator runner and memory-marking server |

## Evaluation

Weave is compared against progressively stronger placement baselines, so that a win shows the
*live* signals carry value:

```
B0 best single Mac → B1 equal split → B2 memory-proportional → B3 frozen profiled static → Weave
```

B3, chosen once from measured per-layer-type stage times, is the reference arm for RQ1.
Single-node `mlx_lm.server`, stock `mlx.launch --pipeline` and exo are external reference points
when they can run the same model and workload.

- **Research decisions** (spec 0003): a predeclared plan, interleaved repeats on fresh servers,
  nearest-rank p50–p99 with every failed or out-of-memory request counted as infinitely slow, SLO
  goodput, and a two-level bootstrap. An arm is BETTER than B3 only if its p95 ratio interval lies
  wholly below `1 − margin` (at least 5%) and it fails no more often.
- **Speed tables** (spec 0007): the advisor's evaluator (`lkk688/mlx-lab`, pinned by SHA-256) over
  batch sizes 1, 2 and 4 and prompts of 1,024 and 4,096 tokens, so our numbers compare with his.

A negative result is still a result: if adaptation pays off only within certain workload ranges,
identifying those ranges and the overhead threshold is itself a contribution.

## Tech stack

- **Hardware:** Apple Silicon Macs only. Today one M4 MacBook Air (16 GB, Thunderbolt 4); the
  second Mac is not yet chosen.
- **Inference:** MLX 0.32.4 and MLX-LM 0.32.2, locked in `experiments/phase1/requirements-m4-lock.txt`.
- **Communication:** the MLX ring backend over TCP on a Thunderbolt bridge. JACCL (RDMA) needs
  Thunderbolt 5, so it and tensor parallelism are out of scope on our hardware.
- **Parallelism:** pipeline parallelism over contiguous layer blocks; a one-Mac plan is always a
  candidate.
- **Models:** Qwen3.5-9B, -27B and -35B-A3B (4-bit) from Phase 2; Qwen2.5-7B-Instruct-4bit stays the
  locked Phase 1 reference.

## Repository layout

```
src/weave/       contracts, profiler, estimator, scheduler, runtime, telemetry, evaluation
scripts/         phase1 (model lock, MLX probe) and phase2 (bring-up, evaluator runner)
tests/           portable test suite run in CI, plus one M4-only test
benchmarks/      workload definitions
experiments/     model and environment locks, schemas and runbooks (phase1, phase2, policies)
docs/            implementation guide, specs/, research/, demo/, advisor-evaluator.md, proposal
meetings/        team and advisor meeting notes, interface freeze
results/         run output (gitignored; evidence zips go to the team Drive)
```

| Spec | Topic | Status |
|---|---|---|
| [0001](docs/specs/0001-phase1-planner-rebuild.md) | Phase 1 planner rebuild | Implemented |
| [0002](docs/specs/0002-placement-policies.md) | Static placement policies B0–B2 | Implemented |
| [0003](docs/specs/0003-evaluation-plan.md) | Evaluation plan and statistics | Statistics implemented; plan checker and combiner pending |
| [0004](docs/specs/0004-profiled-static-policy.md) | Profiled static baseline B3 | Accepted design; code waits for the stage-profile format |
| [0005](docs/specs/0005-two-mac-bring-up.md) | Two-Mac bring-up tooling | Implemented; unverified on Apple Silicon |
| [0006](docs/specs/0006-model-refresh-and-split-strategy.md) | Current models, split strategy, demo baselines | Accepted (Qwen3.5 set) |
| [0007](docs/specs/0007-evaluator-runner.md) | Runner for the advisor's evaluator | Implemented; ran on the M4 for E1 and E2 |

## Development

```sh
make setup      # portable environment, any Mac, no MLX (make setup-m4 on Apple Silicon)
make check      # lint, format check and tests; CI runs the same on every push
```

Coding agents start from [AGENTS.md](AGENTS.md); measured runs follow
[experiments/phase1/README.md](experiments/phase1/README.md), and two-Mac bring-up follows
[experiments/phase2/README.md](experiments/phase2/README.md).

## Roadmap

| Milestone | Goal | Status |
|---|---|---|
| **M1** | Reproduce the state of the art: MLX distributed, RING/JACCL, exo, one/two/three Macs | Single-Mac baselines done (Qwen2.5-7B; Qwen3.5-9B and -27B); two-Mac runs wait for the second Mac |
| **M2** | Profiling and measurement: free memory, stage time, network, KV estimates | Parameter-byte profile done; stage, link and KV calibration in gate P2-E |
| **M3** | Static placement: equal, memory-proportional and profiled splits under memory limits | B0–B2 done on simulated input; B3 specified |
| **M4** | Runtime/workload-aware scheduler, re-evaluated at safe boundaries | Designed; Spring 2027 (P3–P4) |
| **M5** | Experiments and adaptation: long contexts, concurrency, induced load, network variation | Spring 2027 |
| **M6** | Full evaluation: baselines, ablations, final figures and tables | Spring 2027 (P5) |
| **M7** | Buffer, report and demonstration | 295A demo on December 4, 2026; final report May 2027 |

## Out of scope

NVIDIA GPUs, Jetson boards, Windows/Linux clusters, iOS devices, custom distributed networking,
new quantization algorithms, cryptographic private inference, new model architectures,
distributed training, custom Metal kernels, internet-scale P2P inference, tensor parallelism and
JACCL (they need Thunderbolt 5 hardware), and migrating in-flight KV caches. Fault tolerance and
stall recovery are a stretch goal only.

## Team

Jainil Rana · Mohit Barade · Urmi Shah

Three roles, each owning one layer of the system and one open question that it answers.

| Member | Owns | Answers |
|---|---|---|
| Jainil Rana | MLX Distributed integration, pipeline execution, JACCL/RING backends, partition application and switching, workload generator | What does reconfiguration cost, and does the interconnect change that answer? |
| Mohit Barade | Cluster profiler, runtime telemetry, KV-cache and memory estimator | How accurate is the performance model — do predicted memory and stage times match reality? |
| Urmi Shah | Placement policies (equal, memory-proportional, static profiled, adaptive), how-many-Macs decision, ablation design | Does adaptation beat static placement, and in which workload ranges? |

Shared across the team: reproduction of the current state of the art, integration, the M5–M6
experiment campaign, analysis, and the final report. The failure and stall recovery stretch goal
attaches to Jainil if it is reached.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the working agreement.

**Project Advisor:** Kaikai Liu, Associate Professor, Department of Computer Engineering, SJSU

## Meeting records

Weekly team notes and advisor meeting notes are stored in the [`meetings/`](meetings/) folder.
Each note lists decisions, blockers, action items, owners, and the next checkpoint.

## License

[MIT](LICENSE)
