"""The advisor-evaluator runner (spec 0007): Mac state, command-line refusals, whole sessions.

Runs on Intel and CI: a fake server and a fake evaluator stand in for mlx_lm.server and the
advisor's evaluator. They prove the runner's control flow and records, not MLX behaviour.
"""

import importlib.util
import json
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "run_evaluator", ROOT / "scripts/phase2/run_evaluator.py"
)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


# --- Mac state, from text samples of macOS commands ---------------------------------------------


def test_swap_used_is_read_in_bytes():
    # sysctl reports MiB: 1536.25 MiB = 1,610,874,880 bytes.
    text = "total = 2048.00M  used = 1536.25M  free = 511.75M  (encrypted)"
    assert runner.parse_swap_used_bytes(text) == 1_610_874_880


def test_no_swap_reads_as_zero():
    assert runner.parse_swap_used_bytes("total = 0.00M  used = 0.00M  free = 0.00M  ") == 0


def test_unreadable_swap_is_none_not_zero():
    assert runner.parse_swap_used_bytes("") is None


def test_power_source_is_read_from_pmset():
    ac = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; present: true\n"
    battery = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t80%; discharging\n"
    assert runner.parse_on_ac_power(ac) is True
    assert runner.parse_on_ac_power(battery) is False
    assert runner.parse_on_ac_power("") is None


def test_low_power_mode_is_read_from_pmset():
    settings = "System-wide power settings:\nCurrently in use:\n standby  1\n lowpowermode  1\n"
    assert runner.parse_low_power_mode(settings) is True
    off = settings.replace("lowpowermode  1", "lowpowermode 0")
    assert runner.parse_low_power_mode(off) is False
    assert runner.parse_low_power_mode(" standby 1\n") is None


def test_vm_stat_counters_are_read():
    text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               12345.\n"
        "Pageouts:                                    10.\n"
        "Swapins:                                      0.\n"
        "Swapouts:                                     7.\n"
    )
    assert runner.parse_vm_stat(text) == {
        "page_size_bytes": 16384,
        "pageouts": 10,
        "swapins": 0,
        "swapouts": 7,
    }


# --- Command line: refusals before anything starts ----------------------------------------------

AC = "Now drawing from 'AC Power'\n"
BATTERY = "Now drawing from 'Battery Power'\n"


def fake_mac(batt=AC, settings=" lowpowermode 0\n", git_status="", mlx_lm="ok\n"):
    """Canned answers for the commands the runner reads (a system boundary)."""
    outputs = {
        ("pmset", "-g", "batt"): batt,
        ("pmset", "-g"): settings,
        ("pmset", "-g", "therm"): "Note: No thermal warning level has been recorded\n",
        ("sysctl", "-n", "vm.swapusage"): "total = 0.00M  used = 0.00M  free = 0.00M",
        ("vm_stat",): "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPageouts: 1.\n",
        ("sysctl", "-n", "iogpu.wired_limit_mb"): "0\n",
        ("sysctl", "-n", "hw.memsize"): "17179869184\n",
        ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M4\n",
        ("sw_vers",): "ProductName: macOS\nProductVersion: 26.1\n",
    }

    def run(args):
        if args[0] == "git" and args[-2:] == ["status", "--porcelain"]:
            return git_status
        if args[-1:] == [runner.MLX_LM_PROBE]:
            return mlx_lm
        return outputs.get(tuple(args))

    return run


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cli(tmp_path, *extra, server_args=()):
    evaluator = tmp_path / "evaluator_main.py"
    if not evaluator.exists():
        evaluator.write_text("print('not the pinned evaluator')\n")
    argv = [
        "--model", "mlx-community/Qwen3.5-9B-MLX-4bit",
        "--thinking", "off",
        "--evaluator", str(evaluator),
        "--out", str(tmp_path / "e1"),
        "--port", str(free_port()),
        *extra,
    ]  # fmt: skip
    return argv + (["--", *server_args] if server_args else [])


@pytest.mark.parametrize("arg", ["--port", "--model", "--host", "--chat-template-args=x"])
def test_server_options_the_runner_controls_are_refused(tmp_path, capsys, arg):
    assert runner.main(cli(tmp_path, server_args=[arg, "1"]), run_command=fake_mac()) == 2
    assert "runner sets" in capsys.readouterr().err


def test_an_existing_output_folder_is_refused(tmp_path, capsys):
    (tmp_path / "e1").mkdir()
    assert runner.main(cli(tmp_path), run_command=fake_mac()) == 2
    assert "already exists" in capsys.readouterr().err


def test_battery_power_is_refused(tmp_path, capsys):
    assert runner.main(cli(tmp_path), run_command=fake_mac(batt=BATTERY)) == 2
    assert "battery" in capsys.readouterr().err


def test_low_power_mode_is_refused(tmp_path, capsys):
    assert runner.main(cli(tmp_path), run_command=fake_mac(settings=" lowpowermode 1\n")) == 2
    assert "Low Power Mode" in capsys.readouterr().err


def test_uncommitted_changes_in_the_weave_checkout_are_refused(tmp_path, capsys):
    assert runner.main(cli(tmp_path), run_command=fake_mac(git_status=" M src/x.py\n")) == 2
    assert "uncommitted changes" in capsys.readouterr().err


def test_a_python_without_mlx_lm_is_refused(tmp_path, capsys):
    assert runner.main(cli(tmp_path), run_command=fake_mac(mlx_lm=None)) == 2
    assert "mlx_lm" in capsys.readouterr().err


def test_a_port_already_in_use_is_refused(tmp_path, capsys):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        argv = cli(tmp_path)
        argv[argv.index("--port") + 1] = str(busy.getsockname()[1])
        assert runner.main(argv, run_command=fake_mac()) == 2
    assert "already in use" in capsys.readouterr().err


def test_an_evaluator_that_is_not_the_pinned_file_is_refused(tmp_path, capsys):
    assert runner.main(cli(tmp_path), run_command=fake_mac()) == 2
    err = capsys.readouterr().err
    assert "77387b793fd2229c23543b3ff8a669c35a5e1e7c" in err
    assert not (tmp_path / "e1").exists()


# --- Whole sessions, against the fake server and the fake evaluator -----------------------------

FAKES = ROOT / "tests/evaluator_fakes"
MODEL = "mlx-community/Qwen3.5-9B-MLX-4bit"


def session(tmp_path, monkeypatch, server_mode="ok", eval_mode="ok", **overrides):
    monkeypatch.setenv("FAKE_SERVER_MODE", server_mode)
    monkeypatch.setenv("FAKE_EVAL_MODE", eval_mode)
    evaluator = FAKES / "fake_evaluator.py"
    cfg = runner.Config(
        model=MODEL,
        thinking=overrides.pop("thinking", "off"),
        evaluator=evaluator,
        out=tmp_path / "e1",
        runs=overrides.pop("runs", 3),
        port=free_port(),
        cooldown_s=0,
        load_timeout_s=20,
        setting_timeout_s=overrides.pop("setting_timeout_s", 20),
        evaluator_sha256=runner.sha256_file(evaluator),
        launcher=FAKES / "fake_server.py",
        **overrides,
    )
    code = runner.run_session(cfg, fake_mac())
    return code, cfg.out


def read_json(path):
    return json.loads(Path(path).read_text())


def test_a_clean_session_runs_three_times_and_summarises_across_runs(tmp_path, monkeypatch):
    code, out = session(tmp_path, monkeypatch)
    assert code == 0
    runs = [read_json(out / f"run-{i}" / "run.json") for i in (1, 2, 3)]
    assert [r["outcome"] for r in runs] == ["ok", "ok", "ok"]
    assert all(r["warmup"]["status"] == 200 for r in runs)
    # The load mark comes from the fake server's load: 4,000,000 bytes.
    assert runs[0]["memory"]["load_peak_bytes"] == 4_000_000
    summary = read_json(out / "summary.json")
    row = summary["settings"]["b2-p4096-different"]
    assert row["runs_with_a_row"] == 3
    # mean_ttft_ms is 100 * run + batch over runs 1..3: 102, 202, 302.
    assert row["mean_ttft_ms"] == {"median": 202.0, "min": 102.0, "max": 302.0}
    # The fake server's peak for batch 2, prefill 4096 is 2 * 4096 * 1000 bytes.
    assert row["mlx_peak_bytes"] == {"median": 8_192_000, "min": 8_192_000, "max": 8_192_000}
    assert read_json(out / "session.json")["source"] == "simulated"  # the fake launcher
    table = (out / "summary.md").read_text()
    assert "| batch 2, ~4096 tokens | 3 of 3 | 202.0 (102.0–302.0) |" in table
    assert table.index("Main numbers") < table.index("Repeated question")


def test_every_file_of_a_session_is_listed_with_its_checksum(tmp_path, monkeypatch):
    _, out = session(tmp_path, monkeypatch, runs=1)
    listed = {}
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    on_disk = {
        str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
    }
    assert set(listed) == on_disk
    assert "run-1/evaluator.json" in listed and "session.json" in listed
    assert listed["run-1/evaluator.json"] == runner.sha256_file(out / "run-1/evaluator.json")


def test_a_setting_with_no_row_is_reported_not_hidden(tmp_path, monkeypatch):
    code, out = session(tmp_path, monkeypatch, eval_mode="drop_row", runs=1)
    assert code == 1
    run = read_json(out / "run-1/run.json")
    assert run["outcome"] == "completed_with_failures"
    # The setting's memory is still reported: 4 * 4096 * 1000 bytes in the fake server.
    assert run["failures"] == [
        "b4-p4096-different: no row (every request failed, or the run stopped first); "
        "MLX peak 16384000 bytes"
    ]
    assert "| batch 4, ~4096 tokens | 0 of 1 | – |" in (out / "summary.md").read_text()


def test_a_partly_failed_setting_is_reported(tmp_path, monkeypatch):
    code, out = session(tmp_path, monkeypatch, eval_mode="partial", runs=1)
    assert code == 1
    assert read_json(out / "run-1/run.json")["failures"] == [
        "b2-p1024-same: 1 of 2 requests succeeded"
    ]
    assert "run-1: b2-p1024-same: 1 of 2 requests succeeded" in (out / "summary.md").read_text()


def test_a_hung_setting_keeps_the_settings_before_it_and_its_own_memory(tmp_path, monkeypatch):
    code, out = session(tmp_path, monkeypatch, server_mode="hang", runs=2, setting_timeout_s=2)
    assert code == 1
    run = read_json(out / "run-1/run.json")
    assert run["outcome"] == "setting_timeout"
    assert run["detail"] == "b2-p1024-same did not finish within 2 s"
    # The server was stopped and the evaluator allowed to finish, so it wrote its JSON: the four
    # batch-1 settings that ran before the hang keep their rows.
    assert [row["setting"] for row in run["rows"]] == [
        "b1-p1024-same", "b1-p1024-different", "b1-p4096-same", "b1-p4096-different",
    ]  # fmt: skip
    # The hung setting's own memory was taken before the server stopped: 2 * 1024 * 1000.
    assert (
        "b2-p1024-same: no row (every request failed, or the run stopped first); "
        "MLX peak 2048000 bytes" in run["failures"]
    )
    assert not runner.port_in_use(read_json(out / "session.json")["port"])
    assert (out / "run-2").exists()  # a hung setting is not a reason to stop the session


def test_a_server_whose_generation_thread_died_is_caught(tmp_path, monkeypatch):
    code, out = session(tmp_path, monkeypatch, server_mode="unhealthy_on_eval", runs=2)
    assert code == 1
    run = read_json(out / "run-1/run.json")
    assert run["outcome"] == "server_unhealthy"
    assert run["evaluator"]["exit_code"] == 0
    assert not (out / "run-2").exists()


def test_a_server_that_dies_mid_run_ends_the_run_and_the_session(tmp_path, monkeypatch):
    code, out = session(tmp_path, monkeypatch, server_mode="die_on_eval", runs=2)
    assert code == 1
    run = read_json(out / "run-1/run.json")
    assert run["outcome"] == "server_died"
    assert "code 9" in run["detail"]
    assert run["evaluator"]["exit_code"] == 0  # let finish, so its own JSON was written
    assert (out / "run-1/evaluator.json").exists()
    assert not (out / "run-2").exists()


def test_a_model_that_fails_to_load_is_a_recorded_result(tmp_path, monkeypatch):
    code, out = session(tmp_path, monkeypatch, server_mode="load_fails", runs=3)
    assert code == 1
    run = read_json(out / "run-1/run.json")
    assert run["outcome"] == "load_failed"
    assert "metal::malloc" in run["detail"]
    assert not (out / "run-2").exists()
    assert "run-1 load_failed" in (out / "summary.md").read_text()


def test_continue_after_failure_runs_every_planned_run(tmp_path, monkeypatch):
    code, out = session(
        tmp_path, monkeypatch, server_mode="load_fails", runs=2, continue_after_failure=True
    )
    assert code == 1
    assert read_json(out / "run-2/run.json")["outcome"] == "load_failed"


def test_thinking_on_reaches_both_the_server_and_the_evaluator(tmp_path, monkeypatch):
    _, out = session(tmp_path, monkeypatch, thinking="on", runs=1)
    run = read_json(out / "run-1/run.json")
    server = run["server_command"]
    assert server[server.index("--chat-template-args") + 1] == '{"enable_thinking": true}'
    assert server[server.index("--model") + 1] == MODEL
    evaluator = run["evaluator"]["command"]
    assert "--enable-thinking" in evaluator
    assert evaluator[evaluator.index("--model") + 1] == MODEL


def test_thinking_off_is_set_on_the_server_and_not_asked_of_the_evaluator(tmp_path, monkeypatch):
    _, out = session(tmp_path, monkeypatch, runs=1)
    run = read_json(out / "run-1/run.json")
    server = run["server_command"]
    assert server[server.index("--chat-template-args") + 1] == '{"enable_thinking": false}'
    assert "--enable-thinking" not in run["evaluator"]["command"]


def test_the_model_revision_is_read_from_the_hugging_face_cache(tmp_path, monkeypatch):
    refs = tmp_path / "hub/models--mlx-community--Qwen3.5-9B-MLX-4bit/refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("938d8919941c6e7efd3c7150eff7fe9d12afa631")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    _, out = session(tmp_path, monkeypatch, runs=1)
    revision = read_json(out / "session.json")["model_revision"]
    assert revision == "938d8919941c6e7efd3c7150eff7fe9d12afa631"
