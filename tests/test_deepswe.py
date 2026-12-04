"""DeepSWE subset file (BAR-6) and runner checks."""
import json
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUBSET = json.loads((ROOT / "benchmarks" / "deepswe_subset.json").read_text())
CHECKOUT = Path.home() / ".model_chat_bench" / "deepswe"


BAR6 = ["awilix-async-container-initialization", "tomlkit-toml-table-converters",
        "kcp-go-multiplexed-kcp-streams", "vulture-persistent-analysis-cache",
        "termenv-preserve-ansi-resets", "obsidian-linter-auto-table-of-contents"]


def test_subset_shape():
    tasks = SUBSET["tasks"]
    assert [t["id"] for t in tasks] == BAR6  # FROZEN: never swap tasks
    assert SUBSET["name"] == "DeepSWE-BAR-6" and SUBSET["key"] == "deepswe_bar6"
    assert len({t["repository"] for t in tasks}) == len(tasks)  # one task per project
    assert [t["role"] for t in tasks].count("hard") == 2
    assert all(0 <= t["top5_model_avg"] <= 1 for t in tasks)
    assert len(SUBSET["deepswe_commit"]) == 40
    ref = SUBSET["reference"]["models"]
    assert ref and all(0 <= m["subset_pct"] <= 100 and 0 <= m["full_pct"] <= 100 for m in ref)


def test_old_deepswe10_subset_kept():
    old = json.loads((ROOT / "benchmarks" / "deepswe10_subset.json").read_text())
    assert old["name"] == "DeepSWE-10" and len(old["tasks"]) == 10


@pytest.mark.skipif(not (CHECKOUT / "tasks").exists(), reason="DeepSWE checkout not present")
def test_subset_matches_checkout():
    for t in SUBSET["tasks"]:
        toml = tomllib.loads((CHECKOUT / "tasks" / t["id"] / "task.toml").read_text())
        assert toml["environment"]["docker_image"] == t["docker_image"]
        assert toml["metadata"]["language"] == t["language"]


# --------------------------------------------------------------------------- #
# Runner: job-dir parsing, config, preflight, housekeeping, fake Pier
# --------------------------------------------------------------------------- #
import asyncio
import os
import re
import signal
import sys
import textwrap
import time

from benchmarks import deepswe as ds

FIXTURES = ROOT / "tests" / "fixtures" / "deepswe_job"
VULTURE = "vulture-persistent-analysis-cache"


def test_scan_fixture_jobs():
    oracle = ds.scan_job_dir(FIXTURES / "smoke-oracle", [VULTURE, "tomlkit-toml-table-converters"])
    assert [t.status for t in oracle] == ["passed", "queued"]
    assert oracle[0].f2p == "24/24" and oracle[0].reward == 1.0 and oracle[0].elapsed() > 0
    nop = ds.scan_job_dir(FIXTURES / "smoke-nop", [VULTURE])
    assert nop[0].status == "failed" and nop[0].f2p == "0/24"
    items = ds.to_item_results(oracle + nop)
    assert [i.status for i in items] == ["correct", "pending", "wrong"]
    # binary reward 0, but the patch broke nothing: partial credit survives
    assert oracle[0].partial == 1.0 and abs(nop[0].partial - 0.9248) < 1e-3
    assert [i.partial for i in items][0] == 1.0 and items[1].partial is None


def test_partial_from_reward_file_and_summary(tmp_path):
    from benchmarks.base import BenchSummary
    d = _trial(tmp_path, "t__1")
    (d / "result.json").write_text(json.dumps(
        {"verifier_result": {"rewards": {"reward": 0, "f2p_total": 4, "f2p_passed": 3}}}))
    (d / "verifier").mkdir()
    (d / "verifier" / "reward.json").write_text(json.dumps({"reward": 0, "partial": 0.5}))
    e = _trial(tmp_path, "t__2", task="x")
    (e / "result.json").write_text(json.dumps({"exception_info": {"exception_type": "Boom"}}))
    trials = [ds.read_trial(d), ds.read_trial(e)]
    assert trials[0].partial == 0.5 and trials[0].f2p == "3/4" and trials[1].status == "error"
    items = ds.to_item_results(trials)
    assert [i.partial for i in items] == [0.5, 0.0]  # errors score 0
    s = BenchSummary.from_results("deepswe_bar6", "m", 2, items, 1.0)
    assert s.mean_partial == 0.25 and s.to_dict()["mean_partial"] == 0.25
    assert "partial" in items[0].to_dict()


def test_job_name_prefix():
    assert re.fullmatch(r"\d{8}_\d{6}_bar6-org_model", ds.new_job_name("org/model", "bar6"))
    assert re.fullmatch(r"\d{8}_\d{6}_m", ds.new_job_name("m"))


def _trial(tmp, name, task=VULTURE):
    d = tmp / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"task": {"path": f"x/tasks/{task}"}}))
    return d


def test_read_trial_phases(tmp_path):
    d = _trial(tmp_path, "a__1")
    assert ds.read_trial(d).status == "building"
    (d / "agent" / "setup").mkdir(parents=True)
    assert ds.read_trial(d).status == "setup"
    (d / "agent" / "mini-swe-agent.txt").write_text(
        "mini-swe-agent (step 1, $0.00):\n...\nmini-swe-agent (step 12, $0.00):\n")
    st = ds.read_trial(d)
    assert st.status == "agent" and st.steps == 12 and st.task == VULTURE
    (d / "verifier").mkdir()
    (d / "verifier" / "run.log").write_text("")
    assert ds.read_trial(d).status == "verifying"
    (d / "result.json").write_text(json.dumps({
        "started_at": "2026-11-27T05:00:00Z", "finished_at": "2026-11-27T05:30:00Z",
        "agent_result": {"n_agent_steps": 40, "n_output_tokens": 900},
        "verifier_result": None,
        "exception_info": {"exception_type": "AgentTimeoutError", "exception_message": "3h"}}))
    st = ds.read_trial(d)
    assert st.status == "error" and "AgentTimeoutError" in st.error
    assert st.steps == 40 and st.elapsed() == 1800


def test_scan_respects_attempts(tmp_path):
    _trial(tmp_path, "a__1")
    trials = ds.scan_job_dir(tmp_path, [VULTURE], attempts=3)
    assert [t.status for t in trials] == ["building", "queued", "queued"]


def test_job_config_points_agent_at_server():
    server = {"url": "http://192.168.86.30:8000", "type": "openai"}
    cfg = ds.build_job_config(server, "qwen3.6-35b", "j", [VULTURE], attempts=3, concurrency=2)
    agent = cfg["agents"][0]
    assert agent["name"] == "mini-swe-agent"
    assert agent["model_name"] == "hosted_vllm/qwen3.6-35b"
    assert "api_base: http://192.168.86.30:8000/v1" in agent["kwargs"]["config_yaml"]
    assert agent["env"]["HOSTED_VLLM_API_BASE"] == "http://192.168.86.30:8000/v1"
    assert cfg["n_attempts"] == 3 and cfg["n_concurrent_trials"] == 2
    assert cfg["datasets"][0]["task_names"] == [VULTURE]
    assert ds.server_port(server) == 8000
    assert ds.server_port({"url": "https://h"}) == 443


def test_preflight_problems(monkeypatch):
    monkeypatch.setattr(ds, "pier_version", lambda: None)
    monkeypatch.setattr(ds, "_run", lambda *a, **k: type("R", (), {"returncode": 1, "stdout": ""})())
    server = {"url": "http://h:5000", "type": "ollama",
              "models": [{"name": "m", "max_context": 8192}]}
    problems = " ".join(ds.preflight(server, "m"))
    assert "OpenAI-compatible" in problems and "Pier is not installed" in problems
    assert "Docker is not available" in problems and "8K context" in problems


def test_preflight_ok(monkeypatch):
    monkeypatch.setattr(ds, "pier_version", lambda: "0.3.1")
    monkeypatch.setattr(ds, "_run", lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "28.5"})())
    monkeypatch.setattr(ds, "docker_free_gb", lambda: 100.0)
    server = {"url": "http://h:8000", "type": "openai", "models": [{"name": "m", "max_context": 262144}]}
    assert ds.preflight(server, "m") == []


def test_kill_hung_cleanup_only_old_compose_down(monkeypatch):
    out = ("  101   300 docker compose --project-name x down --rmi all\n"
           "  102    30 docker compose --project-name y down --rmi all\n"
           "  103   900 docker compose --project-name z up -d\n")
    monkeypatch.setattr(ds, "_run", lambda *a, **k: type("R", (), {"stdout": out})())
    killed = []
    monkeypatch.setattr(ds.os, "kill", lambda pid, sig: killed.append(pid))
    assert ds.kill_hung_cleanup(1) == [101] and killed == [101]


def test_remove_task_images_skips_baseline(monkeypatch):
    calls = []

    def fake_run(cmd, timeout=30):
        calls.append(cmd)
        out = "sha256:old\nsha256:new\n" if "dangling=true" in " ".join(cmd) else ""
        return type("R", (), {"stdout": out, "returncode": 0})()

    monkeypatch.setattr(ds, "_run", fake_run)
    ds.remove_task_images("img:tag", {"sha256:old"})
    rms = [c for c in calls if c[:3] == ["docker", "image", "rm"]]
    assert rms == [["docker", "image", "rm", "img:tag"], ["docker", "image", "rm", "sha256:new"]]
    assert all("-f" not in c for c in rms)


FAKE_PIER = textwrap.dedent('''
    import json, signal, sys, time
    from pathlib import Path
    cfg = json.loads(Path(sys.argv[sys.argv.index("-c") + 1]).read_text())
    mode = __import__("os").environ.get("FAKE_PIER_MODE", "finish")
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # like Pier mid-trial
    job = Path(cfg["jobs_dir"]) / cfg["job_name"]
    for i, task in enumerate(cfg["datasets"][0]["task_names"]):
        d = job / f"{task[:30]}__T{i}"
        (d / "agent").mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"task": {"path": f"tasks/{task}"}}))
        (d / "agent" / "mini-swe-agent.txt").write_text("mini-swe-agent (step 3, $0.00):\\n")
        if mode == "hang":
            time.sleep(600)
        time.sleep(0.3)
        ok = i % 2 == 0
        (d / "result.json").write_text(json.dumps({
            "agent_result": {"n_agent_steps": 5},
            "verifier_result": {"rewards": {"reward": 1 if ok else 0, "f2p_total": 4,
                                            "f2p_passed": 4 if ok else 1}}}))
    print("Results written")
''')


def _fake_run(tmp_path, monkeypatch, mode, tasks):
    script = tmp_path / "fake_pier.py"
    script.write_text(FAKE_PIER)
    monkeypatch.setenv("FAKE_PIER_MODE", mode)
    monkeypatch.setattr(ds, "dangling_images", lambda: set())
    run = ds.DeepSWERun(job_name="j", job_dir=tmp_path / "jobs" / "j", tasks=tasks, attempts=1)
    server = {"url": "http://h:8000", "type": "openai"}
    return run, server, [sys.executable, str(script)]


def test_run_deepswe_with_fake_pier(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "POLL_S", 0.1)
    tasks = [VULTURE, "tomlkit-toml-table-converters", "geo-shapeindex-serialization"]
    run, server, cmd = _fake_run(tmp_path, monkeypatch, "finish", tasks)
    updates = []

    async def on_update(trials):
        updates.append([t.status for t in trials])

    asyncio.run(ds.run_deepswe(server, "m", run, on_update=on_update,
                               cleanup_images=False, pier_cmd=cmd))
    assert run.returncode == 0 and not run.stopped
    assert [t.status for t in run.trials] == ["passed", "failed", "passed"]
    assert [t.f2p for t in run.trials] == ["4/4", "1/4", "4/4"]
    assert any("agent" in u for u in updates)
    assert json.loads((tmp_path / "jobs" / "j.json").read_text())["job_name"] == "j"


def test_run_deepswe_cancel_stops_pier(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "POLL_S", 0.1)
    monkeypatch.setattr(ds, "STOP_GRACE_S", 5)
    removed = []
    monkeypatch.setattr(ds, "remove_trial_containers", lambda names: removed.extend(names))
    run, server, cmd = _fake_run(tmp_path, monkeypatch, "hang", [VULTURE])
    stopping = []

    async def go():
        task = asyncio.ensure_future(ds.run_deepswe(
            server, "m", run, cleanup_images=False, pier_cmd=cmd,
            on_stopping=lambda: stopping.append(True)))
        for _ in range(100):
            await asyncio.sleep(0.1)
            if any(t.status == "agent" for t in run.trials):
                break
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert run.stopped and stopping == [True]
    assert run.returncode is not None          # process really exited
    assert run.trials[0].status == "agent"     # partial state kept
    assert removed and removed[0].startswith(VULTURE[:30])


# --------------------------------------------------------------------------- #
# Tool-call probe
# --------------------------------------------------------------------------- #
class _FakeToolClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def chat_with_tools(self, messages, tools, max_tokens=None):
        self.calls += 1
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _probe(replies):
    from benchmarks.deepswe import probe_tool_calls
    fake = _FakeToolClient(replies)
    return asyncio.run(probe_tool_calls({}, "m", client=fake)), fake


def test_probe_passes_on_bash_call():
    ok = ("", [{"id": "1", "name": "bash", "arguments": {"command": "ls"}}], None)
    problem, fake = _probe([ok])
    assert problem is None and fake.calls == 1


def test_probe_retries_text_reply_then_passes():
    ok = ("", [{"id": "1", "name": "bash", "arguments": {"command": "ls"}}], None)
    problem, fake = _probe([("I would run ls.", [], None), ok])
    assert problem is None and fake.calls == 2


def test_probe_fails_on_text_only():
    problem, fake = _probe([("```bash\nls\n```", [], None)] * 2)
    assert "text instead of calling" in problem and fake.calls == 2


def test_probe_fails_on_wrong_tool_or_args():
    bad = ("", [{"id": "1", "name": "bash", "arguments": {"cmd": "ls"}}], None)
    problem, _ = _probe([bad, bad])
    assert problem is not None


def test_probe_server_rejects_tools():
    from client import ModelServerError
    err = ModelServerError('"auto" tool choice requires --enable-auto-tool-choice', status=400)
    problem, fake = _probe([err])
    assert "--enable-auto-tool-choice" in problem and fake.calls == 1


def test_job_config_passes_effort_as_extra_body():
    yaml = pytest.importorskip("yaml")
    server = {"url": "http://h:8000", "type": "openai"}
    body = {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            "reasoning_effort": "high"}
    cfg = ds.build_job_config(server, "m", "j", [VULTURE], attempts=1, concurrency=1,
                              extra_body=body)
    parsed = yaml.safe_load(cfg["agents"][0]["kwargs"]["config_yaml"])
    assert parsed["model"]["model_kwargs"]["extra_body"] == body
    assert parsed["model"]["model_kwargs"]["api_base"] == "http://h:8000/v1"
    plain = ds.build_job_config(server, "m", "j", [VULTURE], attempts=1, concurrency=1)
    assert "extra_body" not in plain["agents"][0]["kwargs"]["config_yaml"]


def test_resolve_pier_prefers_override_then_managed_then_path(monkeypatch, tmp_path):
    from benchmarks import deepswe as ds
    managed = tmp_path / "bin" / "pier"
    monkeypatch.setattr(ds, "MANAGED_PIER", managed)
    monkeypatch.delenv("MODEL_CHAT_PIER", raising=False)
    assert ds.resolve_pier() == ["pier"]
    assert ds.pier_env()["PATH"] == __import__("os").environ.get("PATH", "")
    managed.parent.mkdir(parents=True)
    managed.write_text("#!/bin/sh\n")
    assert ds.resolve_pier() == [str(managed)]
    assert ds.pier_env()["PATH"].startswith(str(managed.parent))
    monkeypatch.setenv("MODEL_CHAT_PIER", "python fake_pier.py")
    assert ds.resolve_pier() == ["python", "fake_pier.py"]
