# The advisor's evaluator: what it is and how we use it

A plain-language guide for the team. Read it once before running baselines, and come back to it
when you need the commands or the list of things to watch out for.

- **What it is:** `src/evaluator_main.py` in Prof. Kaikai Liu's `lkk688/mlx-lab` repository.
- **The version we use:** commit `77387b793fd2229c23543b3ff8a669c35a5e1e7c`. The file's SHA-256 is
  `f4edeb7b1ca0ebb77a93febc7cc8264f169dd2453156f907c2d23c69fb41d7c5`.
- **Why it matters:** the advisor asked us to measure with it (spec 0006, ask 4). Then he can put
  our numbers next to his own.
- **Status:** everything below comes from reading the evaluator's code and the mlx-lm 0.32.2 server
  code. **None of it has been run on a Mac yet.** Mohit's first runs (E1) will be the real check.

## The short version

1. The evaluator is a **stopwatch that pretends to be users.** It sends questions to a model
   server and times how fast the answers come back.
2. It does not run the model itself. Something else must serve the model first. For us, that is
   `mlx_lm.server` today, and Weave later.
3. One run tries **12 settings**: 1, 2 or 4 users at once, a short or long question, and
   identical or slightly different questions. Every answer is at most 128 tokens long. 128 is a
   cap, and an answer can stop earlier.
4. For each setting it reports how long until the first word, how fast the words come after that,
   and the total speed.
5. We use it **unchanged** and use the **same settings for every system we test**, so the numbers
   compare fairly. That covers stock mlx-lm, our fixed splits and Weave.

## Words you will see

| Word | What it means |
| --- | --- |
| **Model server** | A program that loads the model and answers questions sent to it over the network, like a small website for the model. |
| **OpenAI API** | A common format for sending questions to a model server. Almost every server speaks it, including `mlx_lm.server`, vLLM and llama.cpp. That's why one evaluator can test all of them. |
| **Token** | A piece of a word. The model reads and writes tokens, not letters. 1,000 tokens is roughly 750 English words. |
| **Prompt / prefill** | The question. "Prefill" is the model reading the whole question before it can start answering. Long questions take longer to prefill. |
| **Decode** | The model writing the answer, one token at a time. |
| **Batch size** | How many users send a question at the same moment. The evaluator tries 1, 2 and 4. |
| **TTFT** (time to first token) | How long a user waits before the first word of the answer appears. Mostly prefill time, plus any time spent waiting in line. |
| **TPOT** (time per output token) | After the first word, how long each further word takes on average. Lower is better. |
| **Thinking mode** | Qwen3.5 can "think out loud" before answering. Those hidden thinking tokens take time, so it matters whether thinking is on or off. |

## What one run does

The evaluator walks through every combination of three choices, one after another:

| Choice | Options |
| --- | --- |
| Users at once (batch size) | 1, 2, 4 |
| Question length (prefill) | about 1,024 tokens, about 4,096 tokens |
| Questions | `same`: every user sends the identical text. `different`: each user's text starts with a small random tag, so no two are identical |

That is 3 × 2 × 2 = **12 settings**. For each one:

- the question is filler text about benchmarking, followed by "summarize this in five bullets";
- the answer is limited to **128 tokens**;
- temperature is **0**, so the model always picks its most likely next word;
- answers are **streamed**, so the evaluator sees each word the moment it arrives;
- each setting runs **exactly once**.

## What it reports

One row per setting, saved as a JSON file:

| Column | Plain meaning |
| --- | --- |
| `success_count` / `total_requests` | How many of the users got an answer, out of how many tried |
| `mean_ttft_ms` | Average wait for the first word, in milliseconds |
| `mean_tpot_ms` | Average time per word after the first, in milliseconds |
| `pp_tps` | Prefill speed: question tokens read per second, for the whole group of users together |
| `tg_tps` | Decode speed: answer tokens written per second, for the whole group together |
| `e2e_latency_sec` | How long the slowest user waited for the complete answer |
| `throughput` | Answer tokens per second over the whole setting, start to finish |
| `peak_mem` | Meant to be the most memory the server used, but **always "N/A"**: the evaluator keeps only the token counts from the server's usage report, so no server can fill it |

For one user, `pp_tps` is the question length divided by the wait for the first word, and
`tg_tps` is answer tokens divided by the time spent writing them. For several users, the
evaluator adds up everyone's tokens and divides by the slowest user's times.

## Why it matters for Weave

Weave asks: *how many Macs should serve this model, and how many layers should each Mac run?* To
show Weave helps, we have to compare it against simpler ways of doing the same job, called
**baselines**:

| Name | What it is |
| --- | --- |
| **B0** | Stock mlx-lm on one Mac, no splitting |
| **B1** | Stock mlx-lm split equally across two Macs |
| **B2, B3** | Fixed splits we choose. B3 is the strongest fixed split, from timing each layer type (spec 0004) |
| **Weave** | Our adaptive system |

The evaluator helps in three ways:

1. **One yardstick for everything.** Each of these systems can be put behind the same OpenAI API.
   The evaluator doesn't care what is behind it, so B0, B1, B3 and Weave all get exactly the same
   test.
2. **Our numbers mean the same as the advisor's.** He runs this file against vLLM and llama.cpp
   on other machines. If we run it the same way, he can compare directly.
3. **It is the advisor's own measure.** A result he can check with his own tool is easier to
   trust.

## How it fits with our own evaluation plan (spec 0003)

The evaluator and spec 0003 do different jobs, and we need both:

| | The evaluator | Spec 0003 (PR #5) |
| --- | --- | --- |
| Job | The **speed table**: how fast is this system? | The **research decision**: is Weave really better than a baseline, or is the difference luck? |
| Repeats | Each setting once | Many requests, repeated runs, with confidence ranges |
| Summary | Averages | Slow-tail latency (p95), the share of requests that meet a time limit, and a better / worse / no-finding rule |
| Failed requests | Left out of the averages (only the count shows) | Counted as failures, so a faster system that fails more is never called better |
| TPOT | Writing time ÷ number of answer tokens | Writing time ÷ (answer tokens − 1) |

The TPOT difference is small: about 1% for 128 tokens. Still, a TPOT from the evaluator and a
TPOT from spec 0003 are **not the same number** and should not be mixed in one table.

**Rule of thumb:** show the evaluator's table to the advisor and in the demo. Make research claims
("Weave beats B3") only with spec 0003's method.

## How we use it for the Friday demo (Dec 4)

There is no second Mac yet, so **every demo run is on Mohit's M4 Air** (spec 0006):

| Run | Model | What we expect | What the slide says |
| --- | --- | --- | --- |
| **E1** | Qwen3.5-9B, 4-bit (`mlx-community/Qwen3.5-9B-MLX-4bit`) | Fits on one Mac | The single-Mac reference numbers (B0): the 12-setting table, 3 runs each |
| **E2** | Qwen3.5-27B, 4-bit (`mlx-community/Qwen3.5-27B-4bit`) | Likely too big for the 16 GB Air: fails to load, runs out of memory, or swaps heavily | "This is why we need to split a model across Macs." A failure here **is** the result |

The demo order: Mohit shows these results, Jainil explains how we split, and Urmi explains how we
know it works.

## How we use it for baseline measurements after the demo

- **E3, once a second Mac arrives:** the 27B model split equally across two Macs with stock mlx-lm
  (B1), measured with the same evaluator and the same settings. The installed `mlx_lm.server` has
  a `--pipeline` option for running one model across several Macs. We haven't tried it yet; it
  needs two Macs.
- **B2, B3 and Weave:** each gets served behind the same OpenAI API, then measured the same way.
  For Weave this means one requirement: **Weave must answer OpenAI API requests**, like
  `mlx_lm.server` does.
- **Every time:** same evaluator commit, same model files, same settings, same run rules (below).

## Getting the strongest honest baseline

The goal is not a high score. It is a baseline that is **as strong as it honestly can be**. Beating
a weak baseline proves nothing, and the advisor will notice.

**Do:**

- Give stock mlx-lm its best fair settings: try the server's legitimate options once, write down
  the best, then **freeze them and use the same ones for Weave**.
- Run everything **three times**, with a fresh server each time, and report all three runs: the
  middle value and the spread.
- Keep conditions the same: plugged in, Low Power Mode off, other apps closed, and the Mac cool
  before each run.

**Never:**

- Keep only the best run.
- Hide failed requests or crashed settings.
- Give Weave and the baseline different thinking modes, models, answer lengths or cool-down times.
- Present a number that benefited from reused (cached) questions as an ordinary number (see
  "`same` rows can look faster than reality" below).

## Things that can trip us up

Each item gives what happens and what we do about it.

1. **The model name must match exactly.** The evaluator sends a model name with every request. If
   it differs from the name the server was started with, the server tries to load that other
   model. **Do:** pass the identical name to both, for example
   `mlx-community/Qwen3.5-9B-MLX-4bit`.
2. **The default address points at the advisor's own machines.** **Do:** always pass
   `--base-url http://127.0.0.1:8080/v1` for a server on the same Mac.
3. **Thinking mode.** Qwen3.5 thinks by default, and thinking would use up most of the 128 answer
   tokens. There is a second problem. When thinking is on, `mlx_lm.server` sends the thinking text
   in a field called `reasoning`, but the evaluator only looks for one called `reasoning_content`.
   So the evaluator would probably count the whole thinking phase as "waiting for the first word"
   and report a far worse TTFT than the truth. **Decided for the demo: thinking off.** We'll look
   at thinking on later, as its own clearly labelled test. **Do:**
   - turn thinking off on the server with `--chat-template-args '{"enable_thinking":false}'`;
   - run the evaluator without `--enable-thinking` (its default also asks for thinking off);
   - use the same setting for every system we compare.
4. **Each setting runs only once.** One slow moment changes the result. **Do:** run the whole
   evaluator three times, with a fresh server each time.
5. **`same` rows can look faster than reality.** The question text for a given length is identical
   in every `same` setting. After the first one, the server can reuse work it already did for that
   text (its "prompt cache"), so later `same` rows can show a much shorter wait than a real new
   user would get. The `different` rows start with a random tag, so they don't get this benefit.
   **Do:** treat the `different` rows as the main numbers, and label `same` rows as "repeated
   question".
6. **Question lengths are approximate.** The evaluator measures length with a different tokenizer
   than Qwen's, so "4,096 tokens" may really be a few hundred more or fewer for our model. The
   output file does not save the exact count. **Do:** report the settings by name ("about 4,096
   tokens"), not as exact counts.
7. **Peak memory shows "N/A".** **Do:** measure it ourselves, as described in "How we measure
   memory" below.
8. **Failures are easy to miss.** Failed requests are left out of the averages; only
   `success_count` shows them. If every request in a setting fails, that setting **has no row at
   all**. **Do:** check that all 12 rows are there, compare `success_count` with
   `total_requests`, and keep the terminal output. Report every failure.
9. **Long waits.** The evaluator's `--timeout-seconds 300` limits each wait for data from the
   server, not the whole request. On top of that, it tries a failed request up to three times. So
   one stuck request can take about 15 minutes before the evaluator gives up. **Do:** use the
   runner, which stops a setting after 10 minutes (`--setting-timeout-s`, as spec 0006 asks for
   E2). It records how the setting failed and keeps the rows of the settings that finished.
10. **The `compare` action does not work on its own.** It needs a `BatchAgent` package that is not
    in this file. **Do:** build the comparison tables ourselves from the JSON files.
11. **It creates folders where you run it** (`agent_workspace/`, plus the output JSON). **Do:** run
    it from a folder outside the weave repository. Raw output goes to the team Drive, never into
    git.
12. **The M4 Air has no fan.** It slows itself down when hot, which makes later settings look
    worse. **Do:** let it cool between runs, and note the thermal state (`pmset -g therm`) before
    and after. The 12 settings inside one run follow each other with no pause, because the
    evaluator runs them back to back. That is part of the advisor's protocol, and the same for
    every system we measure.

## How we measure memory

The evaluator's `peak_mem` column is always empty, so we measure memory ourselves, in the way that
matches the rest of the project:

- **What:** MLX's own count of the memory it holds for the model, its working space and the KV
  cache (`mx.get_peak_memory`). Our Phase 1 runs record the same number, and our memory estimator
  predicts it, so measured and predicted memory can be compared directly.
- **Where:** inside the server. A small launcher starts the stock `mlx_lm.server` unchanged and
  only adds a way to read and reset that count.
- **When:** separately for loading the model, for the warm-up, and for each of the 12 settings. The
  count is read and reset each time the evaluator starts a new setting, so every setting gets its
  own peak. The runner asks for each reading over a small local connection, so it lands within
  milliseconds, however busy the server is (the delay is recorded per setting).
- **Plus the whole Mac:** swap in use before and after each run (`sysctl vm.swapusage`), and the GPU
  memory limit. Swap growing during a run means the Mac ran out of real memory and slowed down,
  which is what E2 is expected to show.

What the number includes, and what it leaves out:

- It **includes** questions the server keeps in its prompt cache (up to 10 by default). Later
  settings can therefore show more memory than earlier ones. That is how the stock server really
  behaves, and Weave will be measured the same way.
- It **leaves out** memory used by macOS, other apps and Python itself, and memory MLX has freed but
  keeps ready for reuse. Phase 1 counts it the same way.

Why not Activity Monitor: it gives one number for the whole process, not one per setting, and it
mixes in freed-but-kept memory. Use it only as a rough fallback, and label it that way.

The runner script below does all of this automatically (spec 0007).

## Step by step (for E1 and E2)

Not yet run on a Mac. If a command fails, tell the team the same day.

**1. Make a separate environment** (outside the weave folder, so the project's locked `.venv`
stays untouched):

```bash
mkdir -p ~/weave-evaluator && cd ~/weave-evaluator
python3 -m venv .venv && source .venv/bin/activate
pip install mlx-lm==0.32.2 openai==3.61.0 httpx==0.29.0 rich==15.0.0 tiktoken==0.14.0
```

mlx-lm 0.32.2 is the version our project already locks, and it already supports Qwen3.5. The
other four are the versions the runner was tested with. This environment is separate from the
project's locks (spec 0006), and the runner records its `pip freeze` with every session.

Download the model once before the first session. Otherwise the first run's load also includes
the download:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('mlx-community/Qwen3.5-9B-MLX-4bit')"
```

**2. Download the evaluator at the pinned commit and check it:**

```bash
curl -fsSL -o evaluator_main.py \
  https://raw.githubusercontent.com/lkk688/mlx-lab/77387b793fd2229c23543b3ff8a669c35a5e1e7c/src/evaluator_main.py
shasum -a 256 evaluator_main.py
# must print f4edeb7b1ca0ebb77a93febc7cc8264f169dd2453156f907c2d23c69fb41d7c5
```

**3. Run a session with the runner.** Use the environment's Python (the project's `.venv` has
no `mlx_lm`), and a `--out` folder that doesn't exist yet:

```bash
source ~/weave-evaluator/.venv/bin/activate
cd ~/weave-evaluator
python /path/to/weave/scripts/phase2/run_evaluator.py \
  --model mlx-community/Qwen3.5-9B-MLX-4bit \
  --thinking off \
  --evaluator ~/weave-evaluator/evaluator_main.py \
  --out ~/weave-evaluator/results/e1-qwen3.5-9b-$(date +%Y%m%d-%H%M)
```

Replace `/path/to/weave` with your weave checkout, on an up-to-date `main`. For each of three
runs, the runner:

1. starts a fresh `mlx_lm.server` with thinking off;
2. waits until the model has really loaded;
3. asks one warm-up question, which is not counted;
4. runs the evaluator;
5. records MLX memory for each setting;
6. stops the server, then cools down for 3 minutes before the next run.

It also checks the server's health throughout. If a setting hangs or the server fails, it records
that setting's memory, stops the server, and lets the evaluator finish (up to 5 minutes,
`--finish-grace-s`). The evaluator only writes its rows at the very end, so this is how the
settings that did finish keep their numbers.

It refuses to start if:
- the Mac is on battery, or Low Power Mode is on;
- your weave checkout has uncommitted changes;
- the port is busy;
- `mlx_lm` doesn't import in this Python;
- the evaluator isn't the pinned file;
- the `--out` folder already exists.

For **E2**, use `--model mlx-community/Qwen3.5-27B-4bit` and an `e2-…` folder name. If the model
fails to load or the server dies, the runner records why and stops, instead of freezing the Mac
three times. A setting still running after 10 minutes is stopped (`--setting-timeout-s`).

What you get in the `--out` folder:

| File | What it is |
| --- | --- |
| `summary.md` | The table for the slide: median (lowest–highest) over the three runs, the main `different` rows first, plus MLX peak memory per setting and every failure |
| `summary.json` | The same, for scripts |
| `session.json` | Everything about the setup: Mac, macOS, packages, evaluator and script checksums, weave commit, server options |
| `run-N/run.json` | One run: outcome, warm-up, memory marks, rows, Mac state before and after |
| `run-N/server.log`, `run-N/evaluator.log` | What the server and the evaluator printed |
| `run-N/evaluator.json` | The evaluator's own output, untouched |
| `SHA256SUMS` | A checksum of every file. `shasum -a 256 -c SHA256SUMS` checks them |

The exit code is 0 only if every run was clean. A failure is still a result: `summary.md` lists it.

**4. Upload** the whole `--out` folder to the team Drive (zip it, plus the zip's SHA-256). Raw
output never goes into git.

### Doing it by hand (only if the runner can't be used)

This gives no per-setting memory. Say so wherever the numbers are shown.

1. **Start a fresh server**, in its own terminal, one per run. Use `mlx_lm.server`, not
   `python -m mlx_lm.server`, which mlx-lm 0.32.2 calls deprecated:

   ```bash
   mlx_lm.server --model mlx-community/Qwen3.5-9B-MLX-4bit --port 8080 \
     --chat-template-args '{"enable_thinking":false}'
   ```

2. **Send one warm-up question.** The server answers before the model has finished loading (it
   loads in the background), so this first question also waits for the load:

   ```bash
   curl -s --max-time 1800 http://127.0.0.1:8080/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{"model":"mlx-community/Qwen3.5-9B-MLX-4bit","messages":[{"role":"user","content":"Say hi."}],"max_tokens":8}'
   ```

3. **Run the evaluator:**

   ```bash
   python evaluator_main.py --action speed --model mlx-community/Qwen3.5-9B-MLX-4bit \
     --base-url http://127.0.0.1:8080/v1 --base-url-name qwen3.5-9b-m4air-b0-run1 \
     --output-json results/e1-run1.json
   ```

4. **Stop the server, let the Mac cool, and repeat** for `run2` and `run3`. Never overwrite a run.
5. **Write down, for every run:**
   - the Mac: chip, RAM, and GPU memory limit (`sysctl iogpu.wired_limit_mb`);
   - the macOS version, Python version and `pip freeze`;
   - the model name and the evaluator commit;
   - the thinking setting and every server option;
   - power and the thermal state (`pmset -g therm`) before and after;
   - anything else running, and anything that went wrong.

   Then upload everything to the Drive, with a SHA-256 of each file.

## Decided so far (Nov 30, pull request #7)

- **Thinking off** for the demo, set on the server. Thinking on is tested later, as its own
  labelled test.
- **Memory** is measured as described in "How we measure memory".
- **GPU memory limit:** keep the Mac's default and write it down.
- **Main numbers:** the `different` rows. The `same` rows are labelled "repeated question".
- **Server options:** defaults for the demo, all written down.
- **TPOT on slides:** Urmi decides which definition to use.

## Still open

- **Tuning the baseline (after the demo):** `mlx_lm.server` has a few options that change speed
  without changing answers. Examples are how many questions it works on at once
  (`--decode-concurrency`, `--prompt-concurrency`) and how big a piece of the question it reads in
  one step (`--prefill-step-size`). We try them once, keep the best for stock mlx-lm, write them
  down, and use the same ones for Weave. KV-cache quantization (`--kv-bits`) is not tuning: it
  changes answers, so it would be a different test (spec 0003).
