# Spec 0007: Runner for the advisor's evaluator

- **Status:** in review. Code written and tested on Intel with a fake server, and with the real
  pinned evaluator against that fake server. **Unverified on Apple Silicon** until Mohit's first
  E1 run
- **Owner:** Jainil
- **Branch:** `feat/jainilr-phase2-evaluator-runner`
- **Governs:** spec 0006 section 4 (how we measure baselines) and E1/E2, using the evaluator as
  described in `docs/advisor-evaluator.md`

## Problem Statement

Spec 0006 measures every baseline with the advisor's evaluator, unchanged, and asks for three
runs per setting, a fresh server, a warm-up, peak memory, the Mac's state and raw output with
checksums. Done by hand, each of these is easy to forget, and some can't be done by hand at all:

- The evaluator runs each of its 12 settings once and reports no memory with `mlx_lm.server`.
- `mlx_lm.server` starts answering before its model has loaded. A run that starts "when the server
  is up" therefore times part of the load.
- A setting where every request fails leaves no row. A hung setting never ends.
- The M4 Air slows down when hot, and the 27B model (E2) may push it into swap.

## Solution

Two standard-library scripts in `scripts/phase2/`, run with the separate evaluator environment's
Python, never the project's locked `.venv`:

- **`serve_with_memory.py`** starts the stock `mlx_lm.server` **unchanged** and adds memory marks.
  When the model finishes loading, it records MLX's peak for the load. On `SIGUSR1`, it records
  the peak since the previous mark under the label the runner wrote to `request.json`. Every mark
  then resets the peak. The number is `mx.get_peak_memory`, the same one Phase 1 records.
- **`run_evaluator.py`** runs one session: for each run, a fresh server, a wait for the load mark,
  one warm-up question that is not counted, then the evaluator. It takes a memory mark each time
  the evaluator prints `Running batch_size=…`. At the end it writes a summary and checksums.

## Implementation Decisions

- **The evaluator is pinned.** The runner refuses any file whose SHA-256 is not that of
  `lkk688/mlx-lab` `src/evaluator_main.py` at `77387b793fd2229c23543b3ff8a669c35a5e1e7c`. Moving to
  a newer evaluator is a reviewed code change.
- **The protocol is the advisor's.** The defaults are batch sizes 1, 2 and 4, prefill 1024 and
  4096, and 128 output tokens, all passed explicitly and recorded. Thinking is a required choice,
  `--thinking off|on`. It sets the server's `--chat-template-args` and, for on, the evaluator's
  `--enable-thinking`, so the two can't disagree.
- **The runner sets the server's model, host, port and thinking itself.** Extra server options
  follow `--` and are recorded; an option the runner sets, or an abbreviation of one, is refused.
  The evaluator always gets the same model name as the server, because `mlx_lm.server` loads
  whatever model a request names.
- **Refusals before anything starts:** the output folder already exists; battery power or Low
  Power Mode (`--allow-unfit-power` only for a dry run); the port is in use; the evaluator is not
  the pinned file; `mlx_lm` is missing from this Python.
- **Per-setting memory.** A setting's segment starts when the runner reads the evaluator's
  `Running …` line and resets the peak. The evaluator builds its prompt before sending, and
  prefill takes far longer than a mark, so a setting's own work falls inside its segment. The lag
  is recorded per setting (`setting_boundaries`, `mark_lag_ms`); in the dry run it was at most
  6.7 ms. The peak includes the KV caches `mlx_lm.server` keeps in its prompt cache. That is how
  the stock server behaves, and Weave is measured the same way.
- **Failures are results.** Every run ends with one outcome:

  | Outcome | Meaning |
  | --- | --- |
  | `ok` | Every setting has a row and every request in it succeeded |
  | `completed_with_failures` | The run finished, but a setting has no row or only partial success (each one is listed) |
  | `load_failed` | The model did not load |
  | `load_timeout` | The model did not finish loading within the time limit |
  | `server_exited` | The server stopped before the model loaded |
  | `warmup_failed` | The warm-up question did not get an answer |
  | `server_died` | The server stopped during the evaluator run |
  | `setting_timeout` | One setting ran longer than the limit (default 600 s, from spec 0006 E2); the evaluator is stopped |
  | `evaluator_failed` | The evaluator exited with an error |

  After a failure that a further run would only repeat, the session stops unless
  `--continue-after-failure` is given. Those failures are the load, server and warm-up ones. The
  exit code is 0 only when every run is `ok`.
- **Everything is recorded, nothing is overwritten.** Each session writes a new folder:
  - `session.json`: the configuration, evaluator and script checksums, weave commit, `pip freeze`,
    and the Mac;
  - per run: `run.json` (commands, outcome, warm-up, memory marks, rows with their MLX peak, Mac
    state before and after), `server.log`, `evaluator.log` (timestamped), and the evaluator's own
    JSON;
  - `summary.json` and `summary.md`: median (lowest–highest) over runs. The `different` rows come
    first as the main numbers, and the `same` rows are labelled as a repeated question;
  - `SHA256SUMS`, in `shasum -a 256 -c` format.

  Files are created with exclusive create. The format is a draft (`weave-evaluator-session
  draft-1`), outside the Phase 1 evidence contract: these runs are exploratory (spec 0006).
- **Mac state** comes from `pmset`, `sysctl` and `vm_stat`. The raw text is kept next to the parsed
  values: power, Low Power Mode, swap in bytes, and pageouts and swaps. A command that doesn't
  exist is recorded as `null`, never guessed.
- **Times:** durations use the runner's own monotonic clock; marks carry wall-clock nanoseconds,
  used only to report the mark lag. No time is compared across Macs.

## Testing Decisions

Seams agreed with Jainil:

- **Mac-state parsing** (`tests/test_evaluator_runner.py`), from known command output.
- **Command line:** each refusal, with a fake for the macOS commands (a system boundary).
- **Memory launcher** (`tests/test_serve_with_memory.py`), with a fake `mx` that follows MLX's
  documented counters (`reset_peak_memory` sets the peak to zero), and fake `mlx_lm.server` for
  `main`.
- **Whole session**, with `tests/evaluator_fakes/`:
  - the fake server uses the real launcher's `MarkBook`, so mark requests go through the real
    protocol;
  - the fake evaluator prints the real evaluator's lines and writes its JSON shape;
  - the cases are a clean three-run session with medians and per-setting memory, checksums, a
    missing row, a partial setting, a hung setting, a server crash, a failed load,
    `--continue-after-failure`, and thinking on and off.

Not covered by tests, and checked once by hand: the real pinned evaluator, run through
`run_session` against the fake server in a throwaway environment (two runs, 12 settings each, no
missing marks, all checksums verified). The fakes prove control flow and records, not MLX or
`mlx_lm.server` behaviour. That needs Mohit's E1.

## Out of Scope

- Running two Macs (`mlx_lm.server --pipeline`, B1): it needs `mlx.launch` and a second Mac.
- Tuning the server's options: the runner passes and records them, and choosing them is a team
  decision after the demo.
- Spec 0003's statistics (bootstrap, decision rule). The summary is a speed table, not a research
  decision.
