"""Run the advisor's evaluator against fresh stock mlx_lm.server runs, the same way every time.

UNVERIFIED on Apple Silicon: tested on Intel with a fake server, and once with the real pinned
evaluator against that fake server. Mohit's first E1 run is the real check.

Spec 0007. Standard library only: run it with the separate evaluator environment's Python
(docs/advisor-evaluator.md), not the project's locked .venv.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import queue
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

MIB = 2**20
HERE = Path(__file__).resolve().parent
DEFAULT_LAUNCHER = HERE / "serve_with_memory.py"

# The advisor's evaluator, lkk688/mlx-lab src/evaluator_main.py, used unchanged (spec 0006).
EVALUATOR_COMMIT = "77387b793fd2229c23543b3ff8a669c35a5e1e7c"
EVALUATOR_SHA256 = "f4edeb7b1ca0ebb77a93febc7cc8264f169dd2453156f907c2d23c69fb41d7c5"

# Server options the runner sets itself, so every run is the same and recorded.
RUNNER_SETS = ("--model", "--host", "--port", "--chat-template-args")
# A real mlx_lm.server option that happens to be a prefix of one the runner sets.
REAL_PREFIX_OPTIONS = ("--chat-template",)
MLX_LM_PROBE = "import mlx_lm; print('ok')"
HEALTH_EVERY_S = 2.0

# A read-only command's output, or None where it does not exist or fails (a system boundary).
Commands = Callable[[list[str]], str | None]


def _load_mark_protocol():
    spec = importlib.util.spec_from_file_location("serve_with_memory", DEFAULT_LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The launcher's side of the memory marks: read_marks, request_mark.
mark_protocol = _load_mark_protocol()


class Refused(Exception):
    """A reason not to start: nothing has run and nothing has been written."""


@dataclass(frozen=True)
class Config:
    model: str
    thinking: str
    evaluator: Path
    out: Path
    runs: int = 3
    port: int = 8080
    batch_sizes: tuple[int, ...] = (1, 2, 4)
    prefill_tokens: tuple[int, ...] = (1024, 4096)
    max_output_tokens: int = 128
    server_args: tuple[str, ...] = ()
    load_timeout_s: float = 1800.0
    setting_timeout_s: float = 600.0
    finish_grace_s: float = 300.0
    cooldown_s: float = 180.0
    allow_unfit_power: bool = False
    continue_after_failure: bool = False
    # Set only by tests, which use a fake evaluator and a fake server; the command line cannot.
    evaluator_sha256: str = EVALUATOR_SHA256
    launcher: Path = field(default=DEFAULT_LAUNCHER)
    python: str = sys.executable


# --- Mac state ----------------------------------------------------------------------------------


def parse_swap_used_bytes(text: str) -> int | None:
    """`sysctl -n vm.swapusage` reports MiB ("used = 1536.25M"); None if unreadable."""
    match = re.search(r"used\s*=\s*([0-9.]+)M", text)
    return None if match is None else round(float(match.group(1)) * MIB)


def parse_on_ac_power(text: str) -> bool | None:
    """From `pmset -g batt`: True on AC, False on battery, None if it says neither."""
    match = re.search(r"Now drawing from '([^']+)'", text)
    return None if match is None else match.group(1) == "AC Power"


def parse_low_power_mode(text: str) -> bool | None:
    """From `pmset -g`: the `lowpowermode` setting, or None where macOS does not list it."""
    match = re.search(r"^\s*lowpowermode\s+(\d+)\s*$", text, re.MULTILINE)
    return None if match is None else match.group(1) != "0"


def parse_vm_stat(text: str) -> dict[str, int]:
    """The `vm_stat` counters that show the Mac running out of memory: pageouts and swaps."""
    counters = {}
    page = re.search(r"page size of (\d+) bytes", text)
    if page:
        counters["page_size_bytes"] = int(page.group(1))
    for name in ("Pageouts", "Swapins", "Swapouts"):
        match = re.search(rf"^{name}:\s+(\d+)\.", text, re.MULTILINE)
        if match:
            counters[name.lower()] = int(match.group(1))
    return counters


MAC_STATE = {
    "power": ["pmset", "-g", "batt"],
    "power_settings": ["pmset", "-g"],
    "thermal": ["pmset", "-g", "therm"],
    "swap": ["sysctl", "-n", "vm.swapusage"],
    "vm_stat": ["vm_stat"],
    "gpu_wired_limit_mb": ["sysctl", "-n", "iogpu.wired_limit_mb"],
    "processes": ["ps", "-Ao", "pid,pcpu,pmem,rss,comm"],
}
MAC_FIXED = {
    "memory_bytes": ["sysctl", "-n", "hw.memsize"],
    "chip": ["sysctl", "-n", "machdep.cpu.brand_string"],
    "macos": ["sw_vers"],
}


def mac_state(commands: Commands) -> dict:
    raw = {name: commands(args) for name, args in MAC_STATE.items()}
    return {
        "raw": raw,
        "on_ac_power": parse_on_ac_power(raw["power"] or ""),
        "low_power_mode": parse_low_power_mode(raw["power_settings"] or ""),
        "swap_used_bytes": parse_swap_used_bytes(raw["swap"] or ""),
        "vm_stat": parse_vm_stat(raw["vm_stat"] or ""),
    }


def run_command(args: list[str], timeout_s: float = 20.0) -> str | None:
    """Output of a read-only command, or None where it does not exist or fails."""
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


# --- Refusals before anything starts --------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def port_in_use(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def git_status(commands: Commands) -> str | None:
    """`git status --porcelain` of the weave checkout; None outside a checkout."""
    return commands(["git", "-C", str(HERE), "status", "--porcelain"])


def refuse_runner_options(server_args: tuple[str, ...]) -> None:
    for token in server_args:
        name = token.split("=", 1)[0]
        if not name.startswith("--") or name in REAL_PREFIX_OPTIONS:
            continue
        # argparse accepts unambiguous abbreviations, so "--por" would set the port too.
        if len(name) > 2 and any(option.startswith(name) for option in RUNNER_SETS):
            raise Refused(
                f"server option {token!r}: the runner sets {', '.join(RUNNER_SETS)} itself"
            )


def preflight(cfg: Config, commands: Commands) -> None:
    """Every reason not to start, checked before anything runs or is written."""
    refuse_runner_options(cfg.server_args)
    if cfg.out.exists():
        raise Refused(f"{cfg.out} already exists; every session writes a new folder")
    if not cfg.allow_unfit_power:
        if parse_on_ac_power(commands(["pmset", "-g", "batt"]) or "") is False:
            raise Refused(
                "the Mac is on battery; plug it in (or --allow-unfit-power for a dry run)"
            )
        if parse_low_power_mode(commands(["pmset", "-g"]) or ""):
            raise Refused("Low Power Mode is on; turn it off (or --allow-unfit-power)")
    if git_status(commands):
        raise Refused(
            "the weave checkout has uncommitted changes; a run starts from a clean commit "
            "(AGENTS.md). Commit or stash them first"
        )
    if port_in_use(cfg.port):
        raise Refused(f"port {cfg.port} is already in use; stop that server first")
    if (commands([cfg.python, "-c", MLX_LM_PROBE]) or "").strip() != "ok":
        raise Refused(
            f"mlx_lm does not import in {cfg.python}; run this with the evaluator environment's "
            "Python (docs/advisor-evaluator.md)"
        )
    if sha256_file(cfg.evaluator) != cfg.evaluator_sha256:
        raise Refused(
            f"{cfg.evaluator} is not the pinned evaluator (lkk688/mlx-lab {EVALUATOR_COMMIT}, "
            f"SHA-256 {cfg.evaluator_sha256}); download it as docs/advisor-evaluator.md says"
        )


# --- Command line -------------------------------------------------------------------------------


def _int_list(text: str) -> tuple[int, ...]:
    values = tuple(int(x) for x in text.split(","))
    if not values or any(v <= 0 for v in values) or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{text!r}: positive whole numbers, no repeats")
    return values


def parse_args(argv: list[str]) -> Config:
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(
        description="Run the advisor's evaluator against fresh stock mlx_lm.server runs "
        "(spec 0007). Extra mlx_lm.server options go after --."
    )
    parser.add_argument("--model", required=True, help="the same name the server loads")
    parser.add_argument("--thinking", required=True, choices=["off", "on"])
    parser.add_argument("--evaluator", required=True, type=Path, help="evaluator_main.py")
    parser.add_argument("--out", required=True, type=Path, help="new folder for this session")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--batch-sizes", type=_int_list, default=(1, 2, 4))
    parser.add_argument("--prefill-tokens", type=_int_list, default=(1024, 4096))
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--load-timeout-s", type=float, default=1800.0)
    parser.add_argument("--setting-timeout-s", type=float, default=600.0)
    parser.add_argument(
        "--finish-grace-s",
        type=float,
        default=300.0,
        help="after a server failure, how long the evaluator gets to finish and write its rows",
    )
    parser.add_argument("--cooldown-s", type=float, default=180.0)
    parser.add_argument("--allow-unfit-power", action="store_true")
    parser.add_argument("--continue-after-failure", action="store_true")
    args = parser.parse_args(argv[:split])
    if args.runs < 1 or args.max_output_tokens < 1:
        parser.error("--runs and --max-output-tokens must be at least 1")
    return Config(
        model=args.model,
        thinking=args.thinking,
        evaluator=args.evaluator.resolve(),
        out=args.out.resolve(),
        runs=args.runs,
        port=args.port,
        batch_sizes=args.batch_sizes,
        prefill_tokens=args.prefill_tokens,
        max_output_tokens=args.max_output_tokens,
        server_args=tuple(argv[split + 1 :]),
        load_timeout_s=args.load_timeout_s,
        setting_timeout_s=args.setting_timeout_s,
        finish_grace_s=args.finish_grace_s,
        cooldown_s=args.cooldown_s,
        allow_unfit_power=args.allow_unfit_power,
        continue_after_failure=args.continue_after_failure,
    )


def main(argv: list[str] | None = None, run_command: Commands = run_command) -> int:
    cfg = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        preflight(cfg, run_command)
    except Refused as reason:
        print(f"refused: {reason}", file=sys.stderr)
        return 2
    return run_session(cfg, run_command)


# --- One session: fresh server, warm-up, evaluator, memory, Mac state, for each run --------------

SETTING_LINE = re.compile(r"Running batch_size=(\d+), prefill=(\d+), prompt=(same|different)\.\.\.")
METRICS = ("mean_ttft_ms", "mean_tpot_ms", "pp_tps", "tg_tps", "e2e_latency_sec", "throughput")
# Outcomes after which the next run would only repeat the same failure (or freeze the Mac again).
STOPPING = {
    "load_failed",
    "load_timeout",
    "server_exited",
    "warmup_failed",
    "server_died",
    "server_unhealthy",
}


def setting_key(batch: int, prefill: int, prompt_type: str) -> str:
    return f"b{batch}-p{prefill}-{prompt_type}"


def expected_settings(cfg: Config) -> list[tuple[int, int, str]]:
    """In the evaluator's own order: batch size, then prefill, then same before different."""
    return [
        (b, p, t)
        for b in cfg.batch_sizes
        for p in cfg.prefill_tokens
        for t in ("same", "different")
    ]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_new(path: Path, data: str | dict) -> None:
    """Write once: a file that already exists is never overwritten."""
    text = data if isinstance(data, str) else json.dumps(data, indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(text)


def say(message: str) -> None:
    print(f"[runner {time.strftime('%H:%M:%S')}] {message}", flush=True)


def model_revision(model: str) -> str | None:
    """The Hugging Face snapshot the server will load; None for a local folder or no cache."""
    if Path(model).expanduser().exists():
        return None
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    ref = cache / ("models--" + model.replace("/", "--")) / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


def session_record(cfg: Config, commands: Commands) -> dict:
    simulated = cfg.launcher != DEFAULT_LAUNCHER
    status = git_status(commands)
    return {
        "record": "weave-evaluator-session",
        "record_version": "draft-1",
        "note": "Exploratory baseline runs (spec 0006), outside the Phase 1 evidence contract.",
        "source": "simulated" if simulated else "measured",
        "simulation": simulated,
        "started_utc": utc_now(),
        "model": cfg.model,
        "model_revision": model_revision(cfg.model),
        "thinking": cfg.thinking,
        "port": cfg.port,
        "runs_planned": cfg.runs,
        "settings": [setting_key(*s) for s in expected_settings(cfg)],
        "max_output_tokens": cfg.max_output_tokens,
        "server_args_added": list(cfg.server_args),
        "timeouts_s": {
            "load": cfg.load_timeout_s,
            "setting": cfg.setting_timeout_s,
            "finish_grace": cfg.finish_grace_s,
            "cooldown": cfg.cooldown_s,
        },
        "allow_unfit_power": cfg.allow_unfit_power,
        "continue_after_failure": cfg.continue_after_failure,
        "evaluator": {
            "path": str(cfg.evaluator),
            "commit": EVALUATOR_COMMIT,
            "sha256": sha256_file(cfg.evaluator),
        },
        "runner_sha256": sha256_file(Path(__file__)),
        "launcher": {"path": str(cfg.launcher), "sha256": sha256_file(cfg.launcher)},
        "weave_commit": (commands(["git", "-C", str(HERE), "rev-parse", "HEAD"]) or "").strip()
        or None,
        "weave_uncommitted_changes": None if status is None else bool(status),
        "python": {"executable": cfg.python, "version": platform.python_version()},
        "packages": (run_command([cfg.python, "-m", "pip", "freeze"], 120.0) or "").splitlines(),
        "mac": {name: commands(args) for name, args in MAC_FIXED.items()},
        "platform": platform.platform(),
    }


def http_status(url: str, timeout_s: float = 2.0) -> int | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code
    except (OSError, ValueError):
        return None


def warm_up(cfg: Config) -> dict:
    """One small question before measuring; its time is recorded and never counted."""
    body = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": "Say hi."}],
        "max_tokens": 8,
        "temperature": 0.0,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{cfg.port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            status, text = response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        status, text = error.code, error.read().decode("utf-8", "replace")
    except OSError as error:
        status, text = None, repr(error)
    return {"status": status, "seconds": round(time.monotonic() - started, 3), "response": text}


def stop(
    process: subprocess.Popen, first: signal.Signals = signal.SIGINT, grace_s: float = 60.0
) -> dict:
    """Stop politely, then firmly. Returns the exit code and which signal ended it."""
    for sig, wait_s in ((first, grace_s), (signal.SIGTERM, 10.0), (signal.SIGKILL, 10.0)):
        if process.poll() is not None:
            break
        try:
            process.send_signal(sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=wait_s)
            return {"exit_code": process.returncode, "stopped_with": sig.name}
        except subprocess.TimeoutExpired:
            continue
    return {"exit_code": process.poll(), "stopped_with": None}


def server_command(cfg: Config, memory_dir: Path) -> list[str]:
    thinking = json.dumps({"enable_thinking": cfg.thinking == "on"})
    return [
        cfg.python, str(cfg.launcher), "--marks-dir", str(memory_dir), "--",
        "--model", cfg.model, "--host", "127.0.0.1", "--port", str(cfg.port),
        "--chat-template-args", thinking, *cfg.server_args,
    ]  # fmt: skip


def evaluator_command(cfg: Config, run_dir: Path, run: int) -> list[str]:
    command = [
        cfg.python, "-u", str(cfg.evaluator), "--action", "speed",
        "--model", cfg.model,
        "--base-url", f"http://127.0.0.1:{cfg.port}/v1",
        "--base-url-name", f"{cfg.out.name}-run{run}",
        "--output-json", str(run_dir / "evaluator.json"),
        "--output-dir", str(run_dir / "evaluator-workspace"),
        "--batch-sizes", ",".join(map(str, cfg.batch_sizes)),
        "--prefill-tokens", ",".join(map(str, cfg.prefill_tokens)),
        "--max-output-tokens", str(cfg.max_output_tokens),
    ]  # fmt: skip
    return command + (["--enable-thinking"] if cfg.thinking == "on" else [])


def wait_until_loaded(cfg: Config, server: subprocess.Popen, memory_dir: Path) -> tuple[str, str]:
    """The model loads in the background after start-up; wait for the launcher's load mark."""
    deadline = time.monotonic() + cfg.load_timeout_s
    loaded = False
    while not loaded and time.monotonic() < deadline:
        for mark in mark_protocol.read_marks(memory_dir):
            if mark["label"] == "load_failed":
                return "load_failed", mark.get("error", "")
            loaded = loaded or mark["label"] == "load"
        if not loaded:
            if server.poll() is not None:
                return "server_exited", f"the server exited with code {server.returncode}"
            time.sleep(0.2)
    if not loaded:
        return "load_timeout", f"no load mark within {cfg.load_timeout_s:g} s"
    health = f"http://127.0.0.1:{cfg.port}/health"
    while time.monotonic() < deadline:
        if http_status(health) == 200:
            return "ok", ""
        if server.poll() is not None:
            return "server_exited", f"the server exited with code {server.returncode}"
        time.sleep(0.2)
    return "load_timeout", f"the server did not answer /health within {cfg.load_timeout_s:g} s"


def server_problem(
    cfg: Config, server: subprocess.Popen, current: str, since: float, check_health: bool
) -> tuple[str, str] | None:
    """Why this run cannot go on with this server, or None if it can."""
    if server.poll() is not None:
        return "server_died", f"the server exited with code {server.returncode} during {current}"
    if check_health and http_status(f"http://127.0.0.1:{cfg.port}/health") == 503:
        return (
            "server_unhealthy",
            f"the server's /health turned 503 during {current} (its generation thread stopped)",
        )
    if time.monotonic() - since > cfg.setting_timeout_s:
        return "setting_timeout", f"{current} did not finish within {cfg.setting_timeout_s:g} s"
    return None


def run_evaluator(
    cfg: Config,
    run_dir: Path,
    run: int,
    server: subprocess.Popen,
    memory_dir: Path,
    next_seq: Callable[[], int],
) -> dict:
    """Run the evaluator, marking memory at each setting boundary and watching the server.

    The evaluator writes its JSON only at the very end. So when a setting hangs or the server
    fails, the runner takes that setting's memory mark, stops the server and lets the evaluator
    run on: its remaining requests fail fast, and the settings that finished keep their rows.
    """
    command = evaluator_command(cfg, run_dir, run)
    # Unbuffered so each "Running ..." line arrives as it is printed; no colour codes or line
    # wrapping from rich, so the line is matched as plain text.
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"}
    started = time.monotonic()
    evaluator = subprocess.Popen(
        command, cwd=run_dir, env=env, text=True, bufsize=1,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip
    lines: queue.Queue = queue.Queue()

    def read() -> None:
        for line in evaluator.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    current, since = "evaluator_start", started
    outcome, detail = "ok", ""
    server_stop = evaluator_stop = finish_by = None
    next_health = started + HEALTH_EVERY_S
    missing_marks, boundaries = [], []

    def mark(label: str) -> dict | None:
        taken = mark_protocol.request_mark(memory_dir, next_seq(), label)
        if taken is None:
            missing_marks.append(label)
        return taken

    with (run_dir / "evaluator.log").open("x", encoding="utf-8") as log:
        while True:
            try:
                line = lines.get(timeout=0.5)
            except queue.Empty:
                line = ""
            if line is None:
                break
            now = time.monotonic()
            if line:
                log.write(f"{now - started:10.3f}  {line}")
                log.flush()
                print(line, end="", flush=True)
                found = SETTING_LINE.search(line)
                if found:
                    if server_stop is None:
                        seen_ns = time.time_ns()
                        taken = mark(current)
                        lag = None if taken is None else (taken["wall_time_ns"] - seen_ns) / 1e6
                        boundaries.append({"before": current, "mark_lag_ms": lag})
                    current, since = setting_key(int(found[1]), int(found[2]), found[3]), now
            if server_stop is None:
                # Every few seconds, and at every setting boundary: a dead generation thread makes
                # every later request fail at once, so the evaluator can finish within seconds.
                check_health = now >= next_health or bool(line and SETTING_LINE.search(line))
                if check_health:
                    next_health = now + HEALTH_EVERY_S
                problem = server_problem(cfg, server, current, since, check_health)
                if problem:
                    outcome, detail = problem
                    if server.poll() is None:
                        mark(current)
                    server_stop = stop(server)
                    finish_by = time.monotonic() + cfg.finish_grace_s
                    say(f"{detail}. Server stopped; the evaluator finishes so its rows are kept")
            elif time.monotonic() > finish_by:
                detail += (
                    f"; the evaluator did not finish within {cfg.finish_grace_s:g} s after "
                    "the server stopped, so it was stopped and wrote no rows"
                )
                evaluator_stop = stop(evaluator, first=signal.SIGTERM, grace_s=10.0)
                break
    exit_code = evaluator.wait()
    if outcome == "ok":
        problem = server_problem(cfg, server, current, time.monotonic(), check_health=True)
        if problem:
            outcome, detail = problem
        if server.poll() is None:
            mark(current)
        if outcome == "ok" and exit_code != 0:
            outcome, detail = "evaluator_failed", f"the evaluator exited with code {exit_code}"
    return {
        "command": command,
        "exit_code": exit_code,
        "evaluator_stop": evaluator_stop,
        "server_stop": server_stop,
        "seconds": round(time.monotonic() - started, 3),
        "outcome": outcome,
        "detail": detail,
        "memory_marks_missing": missing_marks,
        "setting_boundaries": boundaries,
    }


def peak_of(marks: list[dict], label: str) -> int | None:
    return next((m["peak_bytes"] for m in marks if m["label"] == label), None)


def check_rows(cfg: Config, run_dir: Path, marks: list[dict]) -> tuple[list[dict], list[str]]:
    """The evaluator's rows, each with its MLX peak, and every setting that did not fully work."""
    path = run_dir / "evaluator.json"
    records = json.loads(path.read_text(encoding="utf-8"))["records"] if path.exists() else []
    by_key = {
        setting_key(r["batch_size"], r["prefill_target"], r["prompt_type"]): r for r in records
    }
    rows, failures = [], []
    for setting in expected_settings(cfg):
        key = setting_key(*setting)
        row, peak = by_key.get(key), peak_of(marks, key)
        if row is None:
            failure = f"{key}: no row (every request failed, or the run stopped first)"
            failures.append(failure + ("" if peak is None else f"; MLX peak {peak} bytes"))
            continue
        if row["success_count"] != row["total_requests"]:
            failures.append(
                f"{key}: {row['success_count']} of {row['total_requests']} requests succeeded"
            )
        rows.append({"setting": key, **row, "mlx_peak_bytes": peak})
    return rows, failures


def one_run(cfg: Config, run: int, commands: Commands) -> dict:
    run_dir = cfg.out / f"run-{run}"
    memory_dir = run_dir / "memory"
    memory_dir.mkdir(parents=True)
    record = {"run": run, "started_utc": utc_now(), "mac_before": mac_state(commands)}
    seq = iter(range(1, 1_000_000))
    record["server_command"] = server_command(cfg, memory_dir)
    say(f"run {run}/{cfg.runs}: starting a fresh server")
    with (run_dir / "server.log").open("xb") as server_log:
        server = subprocess.Popen(
            record["server_command"],
            stdout=server_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            outcome, detail = wait_until_loaded(cfg, server, memory_dir)
            if outcome == "ok":
                say("model loaded; warm-up question (not counted)")
                record["warmup"] = warm_up(cfg)
                if record["warmup"]["status"] != 200:
                    status = record["warmup"]["status"]
                    outcome, detail = "warmup_failed", f"warm-up answered {status}"
                mark_protocol.request_mark(memory_dir, next(seq), "warmup")
            if outcome == "ok":
                say("running the evaluator")
                record["evaluator"] = run_evaluator(
                    cfg, run_dir, run, server, memory_dir, lambda: next(seq)
                )
                outcome, detail = record["evaluator"]["outcome"], record["evaluator"]["detail"]
        finally:
            already = record.get("evaluator", {}).get("server_stop")
            record["server_stop"] = already or stop(server)
    marks = mark_protocol.read_marks(memory_dir)
    rows, failures = check_rows(cfg, run_dir, marks)
    if outcome == "ok" and failures:
        outcome = "completed_with_failures"
    record.update(
        outcome=outcome,
        detail=detail,
        failures=failures,
        rows=rows,
        memory={
            "load_peak_bytes": peak_of(marks, "load"),
            "warmup_peak_bytes": peak_of(marks, "warmup"),
            "marks": marks,
        },
        finished_utc=utc_now(),
        mac_after=mac_state(commands),
    )
    write_new(run_dir / "run.json", record)
    say(f"run {run}: {outcome}{': ' + detail if detail else ''}")
    return record


def _spread(values: list) -> dict | None:
    """Median, lowest and highest. Integer bytes stay integers (median_low picks a real value)."""
    if not values:
        return None
    if all(isinstance(v, int) for v in values):
        middle = statistics.median_low(values)
    else:
        middle = statistics.median(values)
    return {"median": middle, "min": min(values), "max": max(values)}


def summarise(cfg: Config, records: list[dict]) -> dict:
    settings = {}
    for setting in expected_settings(cfg):
        key = setting_key(*setting)
        rows = [row for r in records for row in r["rows"] if row["setting"] == key]
        entry = {
            "batch_size": setting[0],
            "prefill_target": setting[1],
            "prompt_type": setting[2],
            "runs_with_a_row": len(rows),
            "runs": len(records),
            "requests_succeeded": sum(r["success_count"] for r in rows),
            "requests_sent": sum(r["total_requests"] for r in rows),
        }
        for metric in METRICS:
            entry[metric] = _spread([float(r[metric]) for r in rows])
        entry["mlx_peak_bytes"] = _spread(
            [r["mlx_peak_bytes"] for r in rows if r["mlx_peak_bytes"] is not None]
        )
        settings[key] = entry
    return {
        "model_revision_after": model_revision(cfg.model),
        "outcomes": {f"run-{r['run']}": r["outcome"] for r in records},
        "failures": {
            f"run-{r['run']}": r["failures"] + ([r["detail"]] if r["detail"] else [])
            for r in records
        },
        "load_peak_bytes": _spread(
            [r["memory"]["load_peak_bytes"] for r in records if r["memory"]["load_peak_bytes"]]
        ),
        "settings": settings,
    }


def _cell(spread: dict | None, digits: int, scale: float = 1.0) -> str:
    if spread is None:
        return "–"
    m, lo, hi = (spread[k] / scale for k in ("median", "min", "max"))
    return f"{m:.{digits}f} ({lo:.{digits}f}–{hi:.{digits}f})"


def summary_markdown(cfg: Config, session: dict, summary: dict) -> str:
    chip = (session["mac"]["chip"] or "unknown chip").strip()
    memory = session["mac"]["memory_bytes"]
    mac = f"{chip}, {int(memory) / 2**30:.0f} GiB" if memory else chip
    out = [
        f"# Evaluator session `{cfg.out.name}`",
        "",
        f"- Model: `{cfg.model}` (revision {session['model_revision'] or 'unknown'}), "
        f"thinking {cfg.thinking}, at most {cfg.max_output_tokens} output tokens",
        f"- Evaluator: lkk688/mlx-lab `{EVALUATOR_COMMIT[:7]}`, unchanged",
        f"- Server options added: {' '.join(cfg.server_args) or 'none (mlx_lm.server defaults)'}",
        f"- Mac: {mac}",
        f"- Source: {session['source']}",
        "- Runs: " + ", ".join(f"{k} {v}" for k, v in summary["outcomes"].items()),
        "- Each cell: median (lowest–highest) over the runs that have a row for that setting.",
        "  MLX peak is MLX's own count inside the server (`mx.get_peak_memory`), per setting.",
        "",
    ]
    header = (
        "| Setting | Runs with a row | TTFT ms | TPOT ms | Prefill tok/s | Decode tok/s "
        "| End-to-end s | Throughput tok/s | MLX peak GiB |"
    )
    sections = (
        ("different", "## Main numbers: different questions"),
        ("same", "## Repeated question (same text; can reuse the server's prompt cache)"),
    )
    for prompt_type, title in sections:
        out += [title, "", header, "|" + " --- |" * 9]
        for entry in summary["settings"].values():
            if entry["prompt_type"] != prompt_type:
                continue
            out.append(
                f"| batch {entry['batch_size']}, ~{entry['prefill_target']} tokens "
                f"| {entry['runs_with_a_row']} of {entry['runs']} "
                f"| {_cell(entry['mean_ttft_ms'], 1)} | {_cell(entry['mean_tpot_ms'], 1)} "
                f"| {_cell(entry['pp_tps'], 1)} | {_cell(entry['tg_tps'], 1)} "
                f"| {_cell(entry['e2e_latency_sec'], 3)} | {_cell(entry['throughput'], 1)} "
                f"| {_cell(entry['mlx_peak_bytes'], 2, 2**30)} |"
            )
        out.append("")
    out += ["## Failures", ""]
    problems = [f"- {run}: {item}" for run, items in summary["failures"].items() for item in items]
    out += problems or ["None."]
    out += ["", f"Model load MLX peak (GiB): {_cell(summary['load_peak_bytes'], 2, 2**30)}", ""]
    return "\n".join(out)


def write_checksums(out: Path) -> None:
    lines = [
        f"{sha256_file(path)}  {path.relative_to(out).as_posix()}"
        for path in sorted(out.rglob("*"))
        if path.is_file() and path.name != "SHA256SUMS"
    ]
    write_new(out / "SHA256SUMS", "\n".join(lines) + "\n")


def run_session(cfg: Config, commands: Commands) -> int:
    """Every run gets a fresh server. Returns 0 only if every run finished with every setting."""
    cfg.out.mkdir(parents=True, exist_ok=False)
    session = session_record(cfg, commands)
    write_new(cfg.out / "session.json", session)
    records = []
    for run in range(1, cfg.runs + 1):
        if run > 1 and cfg.cooldown_s > 0:
            say(f"cooling down for {cfg.cooldown_s:g} s")
            time.sleep(cfg.cooldown_s)
        record = one_run(cfg, run, commands)
        records.append(record)
        if record["outcome"] in STOPPING and not cfg.continue_after_failure:
            say("stopping: the next run would repeat this failure (--continue-after-failure)")
            break
    summary = summarise(cfg, records)
    write_new(cfg.out / "summary.json", summary)
    write_new(cfg.out / "summary.md", summary_markdown(cfg, session, summary))
    write_checksums(cfg.out)
    say(f"done: {cfg.out / 'summary.md'}")
    return 0 if all(r["outcome"] == "ok" for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
