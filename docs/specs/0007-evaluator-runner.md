# Spec 0007: Runner for the advisor's evaluator

- **Status:** in review. Code written and tested on Intel with a fake server, and run by hand with
  the real pinned evaluator against that fake server. **Unverified on Apple Silicon** until
  Mohit's first E1 run
- **Owner:** Jainil
- **Branch:** `feat/jainilr-phase2-evaluator-runner`
- **Governs:** spec 0006 section 4 (how we measure baselines) and E1/E2, using the evaluator as
  described in `docs/advisor-evaluator.md`

## Problem Statement

Spec 0006 measures every baseline with the advisor's evaluator, unchanged, and asks for three
runs per setting, a fresh server, a warm-up, peak memory, the Mac's state and raw output with
checksums. Done by hand, each of these is easy to forget, and some can't be done by hand at all:

- The evaluator runs each of its 12 settings once. Its `peak_mem` column is always empty: it keeps
  only the token counts from a server's usage report.
- It writes its results only at the very end. A run stopped halfway keeps no numbers at all.
- `mlx_lm.server` starts answering before its model has loaded. A run that starts "when the server
  is up" therefore times part of the load.
- When MLX fails inside `mlx_lm.server`, for example an allocation error, only the server's
  generation thread dies. The process stays up, `/health` turns 503, and every later request
  fails.
- A setting where every request fails leaves no row. A hung request can take about 15 minutes to
  give up: 300 s per read, tried up to three times.
- The M4 Air slows down when hot, and the 27B model (E2) may push it into swap.

## Solution

Two standard-library scripts in `scripts/phase2/`, run with the separate evaluator environment's
Python, never the project's locked `.venv`:

- **`serve_with_memory.py`** starts the stock `mlx_lm.server` **unchanged** and adds memory marks.
  - When the model finishes loading, it records MLX's peak for the load.
  - A control port on 127.0.0.1 (its number in `control.json`) takes `{"seq", "label"}`, records
    the peak since the previous mark under that label, and answers with the mark.
  - Every mark resets the peak. The number is `mx.get_peak_memory`, the same one Phase 1 records.
- **`run_evaluator.py`** runs one session. For each run it:
  1. starts a fresh server and waits for the load mark;
  2. asks one warm-up question, which is not counted;
  3. runs the evaluator, taking a memory mark each time the evaluator prints
     `Running batch_size=…`, and watching the server throughout;
  4. writes a summary and checksums at the end of the session.

## Implementation Decisions

- **The evaluator is pinned.** The runner refuses any file whose SHA-256 is not that of
  `lkk688/mlx-lab` `src/evaluator_main.py` at `77387b793fd2229c23543b3ff8a669c35a5e1e7c`. Moving to
  a newer evaluator is a reviewed code change.
- **The protocol is the advisor's.**
  - The defaults are batch sizes 1, 2 and 4, prefill 1024 and 4096, and at most 128 output tokens,
    all passed explicitly and recorded.
  - The 12 settings inside a run follow each other with no pause, as in the evaluator itself.
    Cooling happens between runs (`--cooldown-s`, default 180 s), with the thermal state recorded
    before and after each run.
  - Thinking is a required choice, `--thinking off|on`. It sets the server's
    `--chat-template-args` and, for on, the evaluator's `--enable-thinking`, so the two can't
    disagree.
- **The runner sets the server's model, host, port and thinking itself.** Extra server options
  follow `--` and are recorded; an option the runner sets, or an abbreviation of one, is refused.
  The evaluator always gets the same model name as the server, because `mlx_lm.server` loads
  whatever model a request names.
- **Refusals before anything starts:**
  - the output folder already exists;
  - battery power or Low Power Mode (`--allow-unfit-power` only for a dry run);
  - uncommitted changes in the weave checkout (AGENTS.md);
  - the port is in use;
  - `mlx_lm` does not import in the Python being used;
  - the evaluator is not the pinned file.
- **Per-setting memory.** A setting's segment starts when the runner reads the evaluator's
  `Running …` line and asks for a mark.
  - A thread waits on the control port, so the mark does not wait for the server's main thread. A
    signal would have to: Python runs signal handlers only on the main thread, which wakes every
    0.5 s.
  - The evaluator builds its prompt before sending, and prefill takes far longer than a mark, so a
    setting's own work falls inside its segment.
  - The lag is recorded per setting (`setting_boundaries`, `mark_lag_ms`). Against the fake server
    it was at most 19 ms; E1 gives the real figure.
  - The peak includes the KV caches `mlx_lm.server` keeps in its prompt cache. That is how the stock
    server behaves, and Weave is measured the same way.
- **When something goes wrong mid-run, the finished settings are kept.**
  - The runner checks the server every 2 s, at every setting boundary and once after the evaluator
    ends: whether the process exited, and whether `/health` is 503.
  - On a server failure or a setting longer than `--setting-timeout-s` (default 600 s, from spec
    0006 E2), it takes that setting's memory mark if the server is still up, stops the server, and
    lets the evaluator finish (`--finish-grace-s`, default 300 s).
  - The evaluator's remaining requests then fail quickly, and it writes its JSON with the rows of
    every setting that finished. With the real evaluator, this took about 55 s after a hang.
  - A setting with no row still reports the memory measured for it.
- **Failures are results.** Every run ends with one outcome:

  | Outcome | Meaning |
  | --- | --- |
  | `ok` | Every setting has a row and every request in it succeeded |
  | `completed_with_failures` | The run finished, but a setting has no row or only partial success (each one is listed) |
  | `load_failed` | The model did not load |
  | `load_timeout` | The model did not finish loading within the time limit |
  | `server_exited` | The server stopped before the model loaded |
  | `warmup_failed` | The warm-up question did not get an answer |
  | `server_died` | The server process stopped during the evaluator run |
  | `server_unhealthy` | `/health` turned 503 during the evaluator run (the generation thread stopped) |
  | `setting_timeout` | One setting ran longer than the limit |
  | `evaluator_failed` | The evaluator exited with an error |

  After a failure that a further run would only repeat, the session stops unless
  `--continue-after-failure` is given. Those failures are the load, server and warm-up ones. A
  hung setting does not stop the session. The exit code is 0 only when every run is `ok`.
- **Everything is recorded, nothing is overwritten.** Each session writes a new folder:
  - `session.json`: `source` and `simulation` (`simulated` whenever the launcher is not
    `serve_with_memory.py`), the configuration, the model's Hugging Face revision, evaluator and
    script checksums, weave commit and uncommitted state, `pip freeze`, and the Mac;
  - per run: `run.json` (commands, outcome, warm-up, memory marks, rows with their MLX peak, Mac
    state and process list before and after), `server.log`, `evaluator.log` (timestamped), the
    evaluator's own JSON, and the launcher's `memory/` files;
  - `summary.json` and `summary.md`: median (lowest–highest) over runs. The `different` rows come
    first as the main numbers, and the `same` rows are labelled as a repeated question;
  - `SHA256SUMS`, in `shasum -a 256 -c` format.

  Files are created with exclusive create. The format is a draft (`weave-evaluator-session`,
  `draft-1`), outside the Phase 1 evidence contract: these runs are exploratory (spec 0006).
- **Mac state** comes from `pmset`, `sysctl`, `vm_stat` and `ps`. The raw text is kept next to the
  parsed values: power, Low Power Mode, swap in bytes, and pageouts and swaps. A command that
  doesn't exist is recorded as `null`, never guessed.
- **Times:** durations use the runner's own monotonic clock. Marks carry wall-clock nanoseconds,
  used only to report the mark lag between two processes on the same Mac. No time is compared
  across Macs.

## Testing Decisions

Seams agreed with Jainil:

- **Mac-state parsing** (`tests/test_evaluator_runner.py`), from known command output.
- **Command line:** each refusal. The commands the runner reads (macOS, `git`, the `mlx_lm` import
  check) are a system boundary, answered by a fake.
- **Memory launcher** (`tests/test_serve_with_memory.py`):
  - uses a fake `mx` that follows MLX's documented counters (`reset_peak_memory` sets the peak to
    zero) and a fake `mlx_lm.server` for `main`;
  - covers the load mark, a failed load, marks over the control port, and a garbled request that
    must not reset the peak.
- **Whole session**, with `tests/evaluator_fakes/`:
  - the fake server uses the real launcher's `MarkBook` and control port, and imitates
    `mlx_lm.server`'s failures (load failure, crash, hang, dead generation thread);
  - the fake evaluator prints the real evaluator's lines, carries on after a failed request, and
    writes its JSON only at the end;
  - the cases are:
    - a clean three-run session with medians and per-setting memory;
    - checksums;
    - a missing row and a partial setting;
    - a hang that keeps the earlier rows and the hung setting's memory;
    - a crash;
    - a dead generation thread;
    - a failed load;
    - `--continue-after-failure`;
    - thinking on and off;
    - the model revision.

Checked by hand, outside the tests: the real pinned evaluator, run through `run_session` against
the fake server in a throwaway environment.

- A clean session: two runs, 12 settings each, no missing marks, all checksums verified.
- A hung request: four earlier rows kept, plus the hung setting's partial row.

The fakes prove control flow and records, not MLX or `mlx_lm.server` behaviour. That needs Mohit's
E1.

## Out of Scope

- Running two Macs (`mlx_lm.server --pipeline`, B1): it needs `mlx.launch` and a second Mac.
- Tuning the server's options: the runner passes and records them, and choosing them is a team
  decision after the demo.
- Spec 0003's statistics (bootstrap, decision rule). The summary is a speed table, not a research
  decision.
