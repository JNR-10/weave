# Spec 0003: Predeclared evaluation plan, its checker and the result combiner

- **Status:** draft for review
- **Owner:** Urmi (placement policies, how-many-Macs decision, ablation design; schedule task T17)
- **Branch:** `feat/urmi-evaluation-plan`
- **Governs:** guide v2 section 14 gate P5 (predeclared baseline matrix, ablations, repeats, tail
  metrics, failure and OOM accounting) and README milestones M5–M6, under interface 2.0.0
- **Related:** spec 0004 (B3, the reference arm)

## Problem Statement

RQ1 asks whether live workload information beats equal and static hardware-based splitting. That
comparison is only honest if the test is fixed before anyone sees a result: which policies, which
models, which workloads, how load is offered, how many repeats, which number decides, and what
counts as a difference.

Phase 1 cannot answer it. Its workload is three requests at concurrency 1, which checks that
measuring works, not that one policy beats another. The repository also has no code that turns
many runs into the per-policy tables the report needs.

Benchmarks of LLM serving are easy to get wrong in ways that change the conclusion: closed-loop load
hides queueing, fixed prompt lengths hide the prefill/decode balance, prefix caching inflates one arm,
a fanless laptop throttles as the run goes on, and a single run says nothing about spread. This spec
fixes the method so those failure modes are designed out, not discovered after the results are in.

## Solution

Commit one plan file per evaluation, `experiments/plans/evaluation-plan-v1.json`, that declares the
whole comparison. A checker, `python -m weave.evaluation.plan --check`, reads it strictly and lists
the cells it implies. A combiner, `python -m weave.evaluation.combine`, reads one result record per
run, refuses records that do not belong to that exact plan, applies the validity gates, and prints
per-cell summaries and each arm's verdict against the reference arm.

The plan starts as a **draft**. The pilot after gates P2-C to P2-E fixes the induced conditions,
the decision margin and the open-loop rates. Counted runs start only against a **frozen** plan, and
the combiner refuses measured results against a draft.

## Industry practice and caveats, and where each is handled

| Practice or caveat | Source of the practice | Where this spec handles it |
| --- | --- | --- |
| TTFT, TPOT, ITL, end-to-end latency, output and request throughput as the core metrics | vLLM, SGLang, NVIDIA GenAI-Perf, MLPerf | Metrics |
| Prefill and decode reported separately; one tokens/s number hides throttling | Advisor's evaluator; Apple Silicon throttling reports | Metrics |
| Tail percentiles, not means; MLPerf uses p99 | MLPerf Inference | Metrics, Quantiles |
| SLO attainment and goodput (requests that meet both TTFT and TPOT limits) | DistServe, MLPerf | Metrics, SLOs |
| Open-loop (Poisson) load for latency claims; closed-loop concurrency only for capacity | Serving-benchmark literature | Load modes |
| Realistic prompt and output length distributions, not only fixed lengths | ShareGPT-style replay, BurstGPT | Workloads |
| `ignore_eos` only for fixed-length runs, and then verify the token count | SGLang benchmark docs | Workloads, Validity gates |
| Prefix caching can inflate one arm | Serving A/B reports | Validity gates |
| Discard warmup; measure steady state | All benchmark tools | Repeats |
| Report variability and nonparametric confidence intervals; never a single run | Hoefler and Belli, SC15 | Statistics |
| Fanless Macs throttle; prefill suffers more than decode | Apple Silicon benchmark reports | Run order, Validity gates |
| Memory budgets do not guarantee headroom; swap silently slows runs | SiliconBench (2026) | Validity gates, Metrics |
| Record OS, power mode, thermals, engine and model revisions, background load | Apple Silicon benchmark projects | Run record |
| Fidelity: a faster configuration must give the same outputs | SiliconBench; our token-agreement check | Fidelity gate |
| Same client, API and tokenizer for every arm | Cross-engine comparison practice | Fairness |
| Compare against the strongest static baseline, not a weak split | Guide section 14 | Arms, spec 0004 |

## Implementation Decisions

### Models

- The plan lists its models. Each entry has an alias (used in cell IDs), `model_id`,
  `model_revision`, weight quantization (bits, group size) and KV-cache precision. Nothing in the
  code assumes a model; the set is a team decision, recorded when it is made.
- KV-cache precision is declared, never left to a default: the advisor found 4-bit KV caches
  degrade output on some models, so a lower-precision cache is a different arm, not a free speed-up.
- A plan may not mix models that need different model locks inside one cell.

### Cluster

- The plan declares the cluster: each device (`device_id`, chip, RAM in bytes, GPU wired limit in
  bytes as read from `sysctl iogpu.wired_limit_mb`), the link between each connected pair
  (Thunderbolt Bridge, Ethernet or Wi-Fi) and the backend (RING or JACCL).
- A record whose cluster differs from the plan is refused. A number without its cluster is not
  interpretable (CONTRIBUTING.md).

### Arms

- **Decision arms**, in declared order: `best_single_device` (B0), `equal_split` (B1),
  `memory_proportional` (B2), `profiled_static` (B3, spec 0004), `weave_adaptive`. Each has an
  `available` flag so the matrix is complete before B3 and Weave exist.
- **Ablations:** one per live signal of the adaptive policy (`live_memory_headroom`,
  `context_length`, `concurrency`, `observed_stage_timings`), each turning off exactly one signal.
  An ablation is run only in scenarios where its signal varies (for example, not the concurrency
  ablation at concurrency 1); the checker refuses an ablation cell whose signal is constant in that
  scenario, so no run is spent on a duplicate.
- **External references,** reported but never decision arms: `mlx_lm.server` on one Mac, stock MLX
  distributed pipeline (`mlx.launch --pipeline`, equal split) and exo. Each is marked conditional:
  it runs only if it can serve the exact model and workload.

### Workloads

- **Fixed-length:** prompt tokens and output tokens fixed, matching the advisor's evaluator
  (prompts of 1024 and 4096 tokens, 128 output tokens). Output length is forced (`ignore_eos`) and
  the record must show exactly the requested number of output tokens.
- **Realistic:** a frozen sample of real conversations (for example from a ShareGPT-style dataset),
  committed as a prompt file with its SHA-256, with natural output lengths (`ignore_eos` off).
- Every prompt in a repeat is unique, so the server's prompt cache cannot reuse earlier prompts.

### Load modes

- **Closed loop:** a fixed number of requests in flight (concurrency 1, 2 and 4, as in the advisor's
  evaluator). Used for capacity and for comparison with the advisor's numbers.
- **Open loop:** requests arrive on a Poisson process at a declared rate with a fixed seed, so every
  arm sees the same arrival times. Rates are declared as fractions of B0's measured capacity (for
  example 25%, 50% and 75%), set by the pilot. Used for the latency and SLO claims, because closed
  loop slows its own arrivals when the server is slow and so hides queueing.

### Scenarios

- Each scenario fixes the model, workload, load mode and conditions: memory pressure, compute
  contention and link condition (each `none`/`induced`, or `baseline`/`degraded` for the link).
- **Time-varying scenarios** test RQ1 as worded ("when conditions change"): a condition starts at a
  declared request index (for example, background compute starts at request 40 of 100). They need
  the adaptive runtime (gate P4), so they are declared now with `available: false`.
- The way each condition is induced (which tool, how much memory, which process) is written in the
  plan before it is frozen, so it is the same for every arm.

### Repeats and run order

- Each repeat starts a new server process and loads the model, so no state carries between repeats.
- Each repeat has at least 1 warmup request, excluded from every metric, and at least 20 measured
  requests. With the nearest-rank method, the p95 of fewer than 20 values is simply the slowest
  request, so the checker refuses fewer.
- At least 5 repeats per cell. The pilot measures the reference arm's run-to-run spread, and the
  frozen plan raises the repeat count if that spread is too wide for the declared margin.
- **Interleaved order:** within a scenario, repeats of all arms run in a seeded random order (for
  example B3, B1, Weave, B0, …), never all repeats of one arm in a row. Thermal drift or background
  activity then spreads across arms instead of falling on whichever ran last. The order is recorded.
- **Cooldown:** a repeat starts only when the Mac reports a nominal thermal state, after a declared
  minimum gap.

### Metrics

Per request: TTFT (including queueing), end-to-end latency, output tokens, TPOT as
`(end_to_end − TTFT) / (output_tokens − 1)`, and inter-token latencies. Token counts come from the
tokenizer or the server's own count, never from the number of streamed chunks, and follow Phase 1's
`generation_tokens` definition, which may include a final end-of-sequence token. A success with one
output token has no TPOT, so it is left out of the TPOT column, not counted as zero.

A request's **ITL** is the p95 of its own gaps between tokens, so every request gives one value,
however many tokens it wrote. A failed or out-of-memory request's ITL is infinite, and a one-token
success has none. Pooling every gap instead would let a long success outvote many failures: 20
failures in 100 requests add 20 infinite values to about 10,000 finite ones, and the p95 stays
finite.

Per cell:

- **Primary:** p95 end-to-end latency, pooled over all measured requests.
- **Latency, reported:** p50, p90, p95 and p99 of TTFT and end-to-end latency; p50 and p95 TPOT;
  p95 over requests of each request's ITL. p99 is reported only when a cell has at least 100 measured requests, and
  is labelled as resting on few samples.
- **Throughput, reported:** prefill tokens/s and decode tokens/s (the advisor's format), output
  tokens/s, requests/s.
- **SLOs and goodput:** the share of requests that meet both the TTFT and the TPOT limit, with the
  limits declared per model in the plan (MLPerf's server limits, TTFT ≤ 2 s and TPOT ≤ 100 ms for
  an 8B-class model, are the starting point). A one-token success has no TPOT, so it is judged on
  the TTFT limit alone.
- **Health:** failed requests, out-of-memory requests, peak memory per Mac, swap used during the
  run, thermal state at start and end, and for the adaptive arm the number of switches and the time
  each took.

### Quantiles

Nearest rank, `sorted(values)[ceil(q·n) − 1]`: it always returns an observed value and needs no
interpolation choice. A failed or out-of-memory request counts as infinitely slow in every latency
quantile and in its own column, so a policy cannot look fast by failing.

### Statistics and the decision rule

Following Hoefler and Belli (SC15): report spread, use nonparametric methods, and never decide on a
single run.

- **Confidence intervals:** a two-level bootstrap (resample repeats, then requests within each
  repeat; 10,000 resamples with a fixed seed) gives a 95% interval for each arm's p95 and for the
  ratio `p95(candidate) / p95(reference)`. Resampling repeats first respects that requests in one
  repeat share a server start and a thermal state. A resample where both arms' p95 is a failed
  request counts as a tie (ratio 1); the ratio is undefined only when both arms' pooled p95 is.
  The failed and out-of-memory count an arm declares must equal the failed requests in its values.
- **BETTER** in a scenario requires all of:
  1. both cells complete, and both pass the validity and fidelity gates;
  2. the candidate has no more failed and out-of-memory requests than the reference (RQ1 says "lower
     p95 latency without more failed requests");
  3. the whole 95% interval of the p95 ratio lies below `1 − margin`.
- **WORSE** is the same rule with the two arms swapped: both cells pass the gates, the reference has
  no more failed and out-of-memory requests than the candidate, and the whole interval lies above
  `1 / (1 − margin)`, about 1.053 at a 5% margin. That is exactly "the reference's p95 is below
  `1 − margin` of the candidate's", so BETTER and WORSE are equally hard to reach; `1 + margin`
  would make WORSE slightly easier. Anything else is **NO_FINDING**, with the interval
  still reported: a difference smaller than the run-to-run spread is not a result
  (`experiments/README.md`).
- **Margin:** at least 5%, raised to the reference arm's measured run-to-run spread from the pilot,
  then frozen.
- **Reference arm:** `profiled_static` (B3). The main comparison is against the strongest static
  baseline, not a weak split (guide section 14).

### Validity gates (a run that fails one is reported but not counted)

- Clean, committed checkout; the plan hash and the model-lock hash match.
- Mac on mains power, Low Power Mode off, nominal thermal state at start, sleep prevented for the
  run (`caffeinate`).
- No swap in use at start (`sysctl vm.swapusage`). Swap that grows during the run marks it
  `degraded`: reported, not counted.
- These gates read `pmset -g batt`, `pmset -g` (Low Power Mode), `pmset -g therm` and
  `sysctl vm.swapusage`, none of which needs root. The record keeps their raw output at start and
  end next to the parsed values, so a later reader can audit each gate decision. On a two-Mac run
  every Mac records its own, and the combiner checks all of them. A slowdown alone is never read as
  a thermal problem.
- Every prompt unique within the repeat (no prompt-cache reuse).
- For fixed-length workloads, every successful request has exactly the requested number of output
  tokens.
- The cluster, backend and link match the plan.

### Fidelity gate

- Every pipeline arm must give the same greedy tokens as the single-Mac reference on a fixed
  fidelity prompt set, for the same model and quantization. This extends the existing
  `check-run` token comparison. An arm that changes the output is reported as failing fidelity,
  however fast it is.
- An optional quality check (the advisor's passkey test) is reported per model, not decided on.

### Run record (one per repeat)

`schema_version`, `source` and `simulation` (which must agree), `run_id` (prefixed `SIMULATED-`
exactly when simulated), `plan_id`, `plan_sha256`, `model_alias`, `scenario_id`, `arm`, `repeat`,
`run_order_index`, the cluster as observed, macOS, mlx and mlx-lm versions, power and thermal
state at start and end, swap at start and end, `repeat_wall_ms` (measured requests only, warmup
excluded), **the placement used** (plan ID and split; for the adaptive arm, every placement in
order with the request index of each switch and its duration), and the requests. Each request has
`request_id`, `request_kind` (`warmup` or `measured`), `status` (`success`, `failed`, `oom`),
arrival time, and for a success the output tokens, TTFT, end-to-end latency and inter-token
latencies. End-to-end latency is named `end_to_end_ms`, as in interface 2.0.0, so Phase 1 records
and these records use one name for one measure.

The run record has its **own schema folder and version**. Phase 1 evidence stays on interface 2.0.0
unchanged, the same rule as B3's decision schema: committed contracts are never edited in place.

Recording the placement is what lets RQ2 ("did it choose not to split?") and RQ3 ("which signals
caused switches?") be answered from the records.

### Fairness

- Every arm and every external reference is measured by the same load generator, through the same
  OpenAI-compatible streaming API, with the same tokenizer and chat template.
- One cell per model is also measured with the advisor's evaluator, and the two must agree within
  the run-to-run spread, so our numbers are directly comparable with his.

### Combining refuses

A record for another plan or plan hash; an undeclared model, scenario or arm; a repeat out of range;
two records for one cell and repeat; a repeated `run_id`; simulated and measured records together;
measured records against a draft plan; a record whose cluster differs from the plan.

The combiner, not the statistics functions, drops warmup requests (by `request_kind`) and passes
each repeat's `repeat_wall_ms` to goodput and throughput. The statistics functions only see
measured requests and trust the wall time they are given.

### Commands

- `python -m weave.evaluation.plan --check <plan>` prints the plan's hash, status, and its cell,
  run and request counts (`--cells` lists every cell, `--order` prints the seeded run order).
- `python -m weave.evaluation.combine --plan <plan> <record>...` prints a Markdown table and writes
  nothing; `--output <file>` also writes the JSON summary, never over an existing file.

## Testing Decisions

- Tests drive the public functions and commands with realistic input and assert on what a caller
  sees: the parsed plan, the cells, the run order, the summary numbers, the intervals, the verdict,
  the written file and the raised error. No mocks.
- Every record the tests summarize is simulated (`SIMULATED-` run IDs, `simulation: true`) with
  made-up numbers. A record labelled measured appears only to prove it is refused.
- Known-answer tests: nearest rank at n = 20 is the 19th value; one failure per repeat (5 of 100)
  with lower latencies is **not** BETTER when the reference has no failures; a fixed-seed bootstrap
  gives the same interval on every run; the interleaved order is the same for the same seed.
- One parametrized invalid-input table per reader, asserting the field named in the error.
- Prior art: `tests/test_policy_input.py` and `tests/test_policy_compare.py`.

## Out of Scope

- Running anything. The campaign needs gates P2-C to P2-E and, for Weave, P3–P4.
- The load generator and runner that write result records (a separate spec, owned with Mohit, who
  owns telemetry).
- The pilot itself and the exact way each condition is induced (written into the plan by the pilot).
- Tensor parallelism and prefill/decode disaggregation.

## Open Questions for Review

1. Agree the defaults above: at least 5 repeats × 20 measured requests, nearest rank, a two-level
   bootstrap with a margin of at least 5%, B3 as reference.
2. Agree the starting SLO limits per model size.
3. Which realistic prompt set to freeze, and whether its licence allows committing the sample.
4. Mohit: does the run record fit the runner he will build, and can it read thermal state and swap
   on every run?

**Answers on pull request #5 (Nov 30):**

1. **Agreed.** Mohit had no objection to the defaults, and Jainil approved and merged the pull
   request.
2. **Still open:** the SLO limits need a team decision, now for the Qwen3.5 sizes.
3. **Still open:** which prompt set to freeze, and whether its licence allows committing it.
4. **Yes to both (Mohit).** The run record is a superset of what Phase 1 already writes, and the
   placement fields will be added when the runner is built. Thermal state, swap and power are read
   on every run without root, as listed under the validity gates.

## Plan

Each step passes `make check` and is committed on its own.

1. **Spec:** this document.
2. **Plan and checker:** the draft plan file, `weave.evaluation.plan` and its tests.
3. **Statistics (done, pull request #5):** nearest-rank quantiles, the two-level bootstrap and the
   decision rule, with known-answer tests. Before the combiner uses it, the code catches up with
   this spec: per-request ITL, the `end_to_end_ms` name, and the shared "number, infinity allowed"
   checks moved into `weave.contracts.reading`.
4. **Combiner:** `weave.evaluation.combine`, the validity gates and the command, with tests.
5. **Pointers:** one line each in `AGENTS.md` and `README.md`.
6. **Pilot and freeze (after P2-E):** fix the margin, the rates and the induced conditions, mark a
   new plan version `frozen`, and only then start counted runs.
