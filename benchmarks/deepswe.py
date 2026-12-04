"""DeepSWE-BAR-6: a frozen 6-task subset of Datacurve's DeepSWE, run through Pier.

The task list, display name, save key and run-name prefix all come from
deepswe_subset.json (the older DeepSWE-10 list is kept in deepswe10_subset.json
for historical runs only).

Pier runs mini-swe-agent inside each task's
Docker sandbox, talking to the selected vLLM server, and grades the agent's
patch with the task's hidden tests in a separate container. Pier is installed
into a private virtualenv under ~/.model_chat_bench/tools/pier by
benchmarks/tools/setup_deepswe.py (the app offers to run it); a `pier` on PATH
is used only when that copy is absent.

Things learned running Pier 0.3.1 by hand (see README "DeepSWE-BAR-6"):
  * A job is started from a JobConfig JSON: `pier run -c job.json -y -q`.
    Trials land in <jobs_dir>/<job_name>/<task>__<id>/; each finished trial
    writes result.json (agent_result, verifier_result.rewards, exception_info).
  * The sandbox reaches the model only through Pier's squid proxy, which allows
    ports 80/443. A server on :8000 needs benchmarks/tools/patch_pier_ports.py.
  * `docker compose ... down` during Pier's cleanup can hang after the work is
    done; we kill it after CLEANUP_HANG_S (scoped to our Pier process).
  * Pier ignores SIGINT while trials run; stopping uses SIGTERM.
"""
import asyncio
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional
from urllib.parse import urlparse

from benchmarks.base import ItemResult
from benchmarks.datasets import BENCH_HOME

SUBSET_FILE = Path(__file__).with_name("deepswe_subset.json")
CHECKOUT_DIR = BENCH_HOME / "deepswe"
JOBS_DIR = BENCH_HOME / "deepswe_jobs"
PATCH_TOOL = Path(__file__).with_name("tools") / "patch_pier_ports.py"
SETUP_TOOL = Path(__file__).with_name("tools") / "setup_deepswe.py"
# Pier lives in its own virtualenv here (see setup_deepswe.py). Pinned: the
# port patch and the trial-dir parsing were written against this version.
PIER_HOME = BENCH_HOME / "tools" / "pier"
MANAGED_PIER = PIER_HOME / "bin" / "pier"
PIER_VERSION = "0.3.1"

MIN_CONTEXT = 64 * 1024
MIN_DOCKER_FREE_GB = 30
CLEANUP_HANG_S = 120
POLL_S = 2.0


def resolve_pier() -> List[str]:
    """The Pier command: $MODEL_CHAT_PIER (e.g. a fake Pier for testing the UI),
    else the app-managed install, else `pier` on PATH."""
    override = os.environ.get("MODEL_CHAT_PIER")
    if override:
        return shlex.split(override)
    if MANAGED_PIER.exists():
        return [str(MANAGED_PIER)]
    return ["pier"]


def pier_env() -> dict:
    """Environment for running Pier: the managed venv's bin dir goes first on
    PATH so anything Pier runs from its own install is found."""
    env = os.environ.copy()
    if MANAGED_PIER.exists():
        env["PATH"] = f"{MANAGED_PIER.parent}{os.pathsep}{env.get('PATH', '')}"
    return env
STOP_GRACE_S = 60

_STEP_RE = re.compile(r"mini-swe-agent \(step (\d+)")

UpdateCB = Optional[Callable[[List["TrialState"]], Awaitable[None]]]


def load_subset() -> dict:
    return json.loads(SUBSET_FILE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Trial state from the job directory
# --------------------------------------------------------------------------- #
@dataclass
class TrialState:
    task: str
    trial: str = ""            # Pier trial dir name ("" while queued)
    status: str = "queued"     # queued | building | setup | agent | verifying | passed | failed | error
    steps: int = 0
    started: Optional[float] = None
    finished: Optional[float] = None
    reward: Optional[float] = None
    partial: Optional[float] = None  # 0..1 share of tests passing (verifier "partial")
    f2p: Optional[str] = None  # "passed/total" of the target tests
    error: str = ""
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None

    @property
    def done(self) -> bool:
        return self.status in ("passed", "failed", "error")

    def elapsed(self, now: Optional[float] = None) -> float:
        if self.started is None:
            return 0.0
        end = self.finished if self.finished is not None else (now or time.time())
        return max(0.0, end - self.started)


def _ts(value) -> Optional[float]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _task_of(trial_dir: Path) -> str:
    """Task id from the trial's config.json (dir names are truncated)."""
    try:
        cfg = json.loads((trial_dir / "config.json").read_text())
        return Path(cfg["task"]["path"]).name
    except (OSError, ValueError, KeyError, TypeError):
        return trial_dir.name.split("__")[0]


def _last_step(log: Path) -> int:
    try:
        with log.open("rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 65536))
            tail = f.read().decode("utf-8", "replace")
    except OSError:
        return 0
    steps = _STEP_RE.findall(tail)
    return int(steps[-1]) if steps else 0


def _reward_file(trial_dir: Path) -> dict:
    """verifier/reward.json (reward, f2p_*/p2p_* counts, partial), or {}."""
    try:
        data = json.loads((trial_dir / "verifier" / "reward.json").read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read_trial(trial_dir: Path) -> TrialState:
    """Current state of one trial directory."""
    st = TrialState(task=_task_of(trial_dir), trial=trial_dir.name)
    try:
        st.started = (trial_dir / "config.json").stat().st_mtime
    except OSError:
        st.started = None

    result = trial_dir / "result.json"
    if result.exists():
        try:
            r = json.loads(result.read_text())
        except (OSError, ValueError):
            r = None
        if r is not None:
            st.started = _ts(r.get("started_at")) or st.started
            st.finished = _ts(r.get("finished_at")) or time.time()
            agent = r.get("agent_result") or {}
            st.steps = agent.get("n_agent_steps") or r.get("n_agent_steps") or _last_step(
                trial_dir / "agent" / "mini-swe-agent.txt")
            st.input_tokens = agent.get("n_input_tokens")
            st.output_tokens = agent.get("n_output_tokens")
            rewards = ((r.get("verifier_result") or {}).get("rewards")) or {}
            if "partial" not in rewards:
                rewards = {**_reward_file(trial_dir), **rewards}
            if "f2p_total" in rewards:
                st.f2p = f"{int(rewards.get('f2p_passed', 0))}/{int(rewards['f2p_total'])}"
            exc = r.get("exception_info") or {}
            if "partial" in rewards:
                st.partial = float(rewards["partial"])
            if "reward" in rewards:
                st.reward = float(rewards["reward"])
                st.status = "passed" if st.reward >= 1 else "failed"
            else:
                st.status = "error"
            if exc:
                st.error = f"{exc.get('exception_type', 'Error')}: {exc.get('exception_message', '')}"[:200]
                if "reward" not in rewards:
                    st.status = "error"
            return st

    if (trial_dir / "verifier").exists() and any((trial_dir / "verifier").iterdir()):
        st.status = "verifying"
    elif (trial_dir / "agent" / "mini-swe-agent.txt").exists():
        st.status = "agent"
        st.steps = _last_step(trial_dir / "agent" / "mini-swe-agent.txt")
    elif (trial_dir / "agent" / "setup").exists():
        st.status = "setup"
    else:
        st.status = "building"
    return st


def scan_job_dir(job_dir: Path, tasks: List[str], attempts: int = 1) -> List[TrialState]:
    """One TrialState per (task, attempt): started trials, then queued placeholders."""
    started: Dict[str, List[TrialState]] = {t: [] for t in tasks}
    if job_dir.exists():
        for d in sorted(job_dir.iterdir(), key=lambda p: p.stat().st_mtime):
            if d.is_dir() and (d / "config.json").exists():
                st = read_trial(d)
                started.setdefault(st.task, []).append(st)
    out = []
    for t in tasks:
        trials = started.get(t, [])[:attempts]
        out.extend(trials)
        out.extend(TrialState(task=t) for _ in range(attempts - len(trials)))
    return out


def to_item_results(trials: List[TrialState]) -> List[ItemResult]:
    """Map trials onto the shared result type (reward 1 -> correct).

    partial is the verifier's partial credit; without it, the binary reward;
    an errored trial scores 0.
    """
    status = {"passed": "correct", "failed": "wrong", "error": "error"}
    out = []
    for i, t in enumerate(trials):
        partial = None
        if t.done:
            partial = t.partial if t.partial is not None else (t.reward or 0.0)
        out.append(ItemResult(
            index=i, item_id=f"deepswe/{t.task}", status=status.get(t.status, "pending"),
            extracted=t.f2p, gold="pass", error=t.error,
            completion_tokens=t.output_tokens or 0, latency=t.elapsed(), partial=partial))
    return out


# --------------------------------------------------------------------------- #
# Setup checks
# --------------------------------------------------------------------------- #
def _run(cmd: List[str], timeout: float = 30) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def pier_version() -> Optional[str]:
    cmd = resolve_pier()
    if not shutil.which(cmd[0]):
        return None
    try:
        out = _run(cmd + ["--version"]).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"\d+\.\d+\.\d+", out)
    return m.group(0) if m else out or "unknown"


def server_port(server: dict) -> int:
    u = urlparse(server["url"])
    return u.port or (443 if u.scheme == "https" else 80)


def ports_patch_ok(port: int) -> bool:
    """True if Pier's egress proxy allows `port` (80/443 always work)."""
    if port in (80, 443):
        return True
    try:
        return _run([sys.executable, str(PATCH_TOOL), "--pier", resolve_pier()[0],
                     "--check", str(port)]).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def apply_ports_patch(port: int) -> str:
    out = _run([sys.executable, str(PATCH_TOOL), "--pier", resolve_pier()[0], str(port)])
    return (out.stdout or out.stderr).strip()


def docker_free_gb() -> Optional[float]:
    try:
        root = _run(["docker", "info", "--format", "{{.DockerRootDir}}"]).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    path = Path(root or "/var/lib/docker")
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return None


def model_context(server: dict, model: str) -> Optional[int]:
    for m in server.get("models", []):
        if isinstance(m, dict) and m.get("name") == model:
            return m.get("max_context")
    return None


def preflight(server: dict, model: str) -> List[str]:
    """Problems that block a run (empty list = ready). Port patch is reported separately."""
    problems = []
    if server.get("type") != "openai":
        problems.append("DeepSWE needs an OpenAI-compatible server (vLLM). Ollama's default "
                        "context window is far too small for long agent runs.")
    if pier_version() is None:
        problems.append("Pier is not installed: run `python benchmarks/tools/setup_deepswe.py`.")
    try:
        ok = _run(["docker", "info", "--format", "{{.ServerVersion}}"]).returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        problems.append("Docker is not available (is the daemon running and are you in the docker group?).")
    else:
        free = docker_free_gb()
        if free is not None and free < MIN_DOCKER_FREE_GB:
            problems.append(f"Only {free:.0f} GB free for Docker; need about {MIN_DOCKER_FREE_GB} GB.")
    ctx = model_context(server, model)
    if ctx is not None and ctx < MIN_CONTEXT:
        problems.append(f"{model} has a {ctx // 1024}K context; agent runs need at least "
                        f"{MIN_CONTEXT // 1024}K.")
    return problems


# mini-swe-agent acts only through a `bash` tool call with a `command` argument.
PROBE_TOOL = {"type": "function", "function": {
    "name": "bash",
    "description": "Execute a bash command and return its output.",
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "description": "The bash command to run."}},
        "required": ["command"]},
}}
PROBE_MESSAGES = [
    {"role": "system", "content": "You are a coding agent. You act only by calling the bash tool."},
    {"role": "user", "content": "List the files in the current directory."},
]
PROBE_TRIES = 2
PROBE_MAX_TOKENS = 4096  # room for reasoning models to think before calling


async def probe_tool_calls(server: dict, model: str, client=None) -> Optional[str]:
    """Check the server returns real tool calls for this model, like the agent needs.

    Returns None if it works, else a message saying what's wrong. Server errors
    stop at once; a text-only reply gets one more try before failing.
    """
    from client import ModelClient, ModelServerError
    import httpx

    client = client or ModelClient(server, model)
    reply = ""
    for _ in range(PROBE_TRIES):
        try:
            reply, calls, _ = await client.chat_with_tools(
                list(PROBE_MESSAGES), [PROBE_TOOL], max_tokens=PROBE_MAX_TOKENS)
        except ModelServerError as e:
            msg = str(e)
            if "tool" in msg.lower():
                return ("The server rejected a tool-calling request. On vLLM, start it with "
                        "--enable-auto-tool-choice and the right --tool-call-parser for this "
                        f"model. Server said: {msg[:200]}")
            return f"Tool-call check failed: {msg[:200]}"
        except (httpx.HTTPError, OSError, ValueError) as e:
            return f"Tool-call check failed: could not reach the server ({type(e).__name__}: {e})"
        for call in calls:
            if call.get("name") == "bash" and isinstance(
                    (call.get("arguments") or {}).get("command"), str):
                return None
    snippet = " ".join((reply or "").split())[:120]
    return ("The model answered in text instead of calling the bash tool"
            + (f' ("{snippet}")' if snippet else "")
            + ". The agent can only act through tool calls. On vLLM this usually means "
            "--tool-call-parser is missing or wrong for this model.")


def ensure_checkout(commit: str) -> Path:
    """Clone (once) and pin the DeepSWE task repo."""
    if not (CHECKOUT_DIR / ".git").exists():
        CHECKOUT_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", load_subset()["deepswe_repo"], str(CHECKOUT_DIR)],
                       check=True, timeout=600)
    head = _run(["git", "-C", str(CHECKOUT_DIR), "rev-parse", "HEAD"]).stdout.strip()
    if head != commit:
        if _run(["git", "-C", str(CHECKOUT_DIR), "cat-file", "-e", commit]).returncode != 0:
            subprocess.run(["git", "-C", str(CHECKOUT_DIR), "fetch", "-q", "origin"],
                           check=True, timeout=600)
        subprocess.run(["git", "-C", str(CHECKOUT_DIR), "checkout", "-q", commit],
                       check=True, timeout=120)
    return CHECKOUT_DIR


# --------------------------------------------------------------------------- #
# Job config
# --------------------------------------------------------------------------- #
def build_job_config(server: dict, model: str, job_name: str, tasks: List[str],
                     attempts: int, concurrency: int, jobs_dir: Path = JOBS_DIR,
                     tasks_dir: Path = CHECKOUT_DIR / "tasks",
                     extra_body: Optional[dict] = None) -> dict:
    """Pier JobConfig for mini-swe-agent against an OpenAI-compatible server.

    `hosted_vllm/` goes through LiteLLM chat completions (`openai/` would make
    Pier use the Responses API). The api_base inside config_yaml is also what
    Pier reads to allowlist the server in the sandbox proxy.

    `extra_body` (e.g. reasoning effort / chat_template_kwargs) is merged
    into every request the agent sends, via LiteLLM's extra_body.
    """
    base = server["url"].rstrip("/") + "/v1"
    model_yaml = f"model:\n  model_kwargs:\n    api_base: {base}\n    api_key: none\n"
    if extra_body:
        # JSON is valid YAML flow style
        model_yaml += f"    extra_body: {json.dumps(extra_body)}\n"
    return {
        "job_name": job_name,
        "jobs_dir": str(jobs_dir),
        "n_attempts": attempts,
        "n_concurrent_trials": concurrency,
        "quiet": True,
        "environment": {"type": "docker", "delete": True},
        "agents": [{
            "name": "mini-swe-agent",
            "model_name": f"hosted_vllm/{model}",
            "env": {"MSWEA_API_KEY": "none", "HOSTED_VLLM_API_BASE": base,
                    "HOSTED_VLLM_API_KEY": "none"},
            "kwargs": {
                "cost_limit": 0,
                "config_yaml": model_yaml,
            },
        }],
        "datasets": [{"path": str(tasks_dir), "task_names": list(tasks)}],
    }


# --------------------------------------------------------------------------- #
# Docker housekeeping (only ever touches this job's containers/images)
# --------------------------------------------------------------------------- #
def _docker_ids(args: List[str]) -> set:
    try:
        return set(_run(["docker"] + args).stdout.split())
    except (OSError, subprocess.SubprocessError):
        return set()


def dangling_images() -> set:
    return _docker_ids(["images", "-q", "--no-trunc", "--filter", "dangling=true"])


def remove_task_images(image: str, baseline_dangling: set) -> None:
    """Remove a finished task's image and the untagged verifier images Pier left
    behind. No -f: anything still used by a running container is kept."""
    cmds = [["docker", "image", "rm", image]] if image else []
    leftover = dangling_images() - baseline_dangling
    if leftover:
        cmds.append(["docker", "image", "rm", *sorted(leftover)])
    for cmd in cmds:
        try:
            _run(cmd, timeout=300)
        except (OSError, subprocess.SubprocessError):
            pass


def remove_trial_containers(trial_names: List[str]) -> None:
    """Force-remove containers left by these trials (compose names are lowercased)."""
    ids = set()
    for name in trial_names:
        ids |= _docker_ids(["ps", "-aq", "--filter", f"name={name.lower()}"])
    if ids:
        try:
            _run(["docker", "rm", "-f", *sorted(ids)], timeout=120)
        except (OSError, subprocess.SubprocessError):
            pass


def kill_hung_cleanup(pier_pid: int, max_age: float = CLEANUP_HANG_S) -> List[int]:
    """Kill `docker compose ... down` children of our Pier process stuck > max_age."""
    try:
        out = _run(["ps", "-o", "pid=,etimes=,args=", "--ppid", str(pier_pid)]).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    killed = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or not parts[1].isdigit():
            continue
        pid, age, args = int(parts[0]), int(parts[1]), parts[2]
        if args.startswith("docker compose") and " down" in args and age > max_age:
            try:
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
            except OSError:
                pass
    return killed


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
@dataclass
class DeepSWERun:
    job_name: str
    job_dir: Path
    tasks: List[str]
    attempts: int
    trials: List[TrialState] = field(default_factory=list)
    log_path: Optional[Path] = None
    returncode: Optional[int] = None
    stopped: bool = False
    extra_body: Optional[dict] = None   # merged into the agent's requests

    def last_log_line(self) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        try:
            lines = [l for l in self.log_path.read_text(errors="replace").splitlines()
                     if l.strip() and "LiteLLM" not in l]
        except OSError:
            return ""
        return lines[-1][-200:] if lines else ""


def new_job_name(model: str, prefix: str = "") -> str:
    """<timestamp>_<prefix>-<model>, e.g. 20261129_101500_bar6-qwen38-flash-next."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("_")[:40] or "model"
    return f"{datetime.now():%Y%m%d_%H%M%S}_{prefix + '-' if prefix else ''}{slug}"


async def run_deepswe(server: dict, model: str, run: DeepSWERun, concurrency: int = 2,
                      on_update: UpdateCB = None, cleanup_images: bool = True,
                      pier_cmd: Optional[List[str]] = None,
                      on_stopping: Optional[Callable[[], None]] = None) -> DeepSWERun:
    """Run the job; fills `run.trials` as it goes, so a cancelled caller keeps
    the finished trials. Cancelling stops Pier and removes its containers."""
    subset = load_subset()
    images = {t["id"]: t["docker_image"] for t in subset["tasks"]}
    run.job_dir.parent.mkdir(parents=True, exist_ok=True)
    config_path = run.job_dir.parent / f"{run.job_name}.json"
    config = build_job_config(server, model, run.job_name, run.tasks, run.attempts,
                              concurrency, jobs_dir=run.job_dir.parent,
                              extra_body=run.extra_body)
    config_path.write_text(json.dumps(config, indent=2))
    run.log_path = run.job_dir.parent / f"{run.job_name}.log"
    baseline = dangling_images() if cleanup_images else set()
    cleaned: set = set()

    cmd = (pier_cmd or resolve_pier()) + ["run", "-c", str(config_path), "-y", "-q"]
    with run.log_path.open("w") as log:
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            env=pier_env(), start_new_session=True)  # own process group: TUI Ctrl+C doesn't reach it

    async def refresh():
        run.trials = scan_job_dir(run.job_dir, run.tasks, run.attempts)
        if on_update:
            await on_update(run.trials)

    try:
        while proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=POLL_S)
            except asyncio.TimeoutError:
                pass
            await asyncio.to_thread(kill_hung_cleanup, proc.pid)
            await refresh()
            if cleanup_images:
                for task in run.tasks:
                    mine = [t for t in run.trials if t.task == task]
                    if task not in cleaned and mine and all(t.done for t in mine):
                        cleaned.add(task)
                        await asyncio.to_thread(remove_task_images, images.get(task, ""), baseline)
        run.returncode = proc.returncode
    except asyncio.CancelledError:
        run.stopped = True
        if on_stopping:
            on_stopping()
        await asyncio.shield(_stop(proc, run))
        raise
    if not run.stopped:
        await refresh()
    if cleanup_images:
        for task in run.tasks:
            if task not in cleaned:
                await asyncio.to_thread(remove_task_images, images.get(task, ""), baseline)
    return run


async def _stop(proc, run: DeepSWERun) -> None:
    """Stop Pier (it ignores SIGINT mid-trial), then clear this job's containers."""
    if proc.returncode is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + STOP_GRACE_S
        while proc.returncode is None and time.monotonic() < deadline:
            try:
                await asyncio.wait_for(proc.wait(), timeout=POLL_S)
            except asyncio.TimeoutError:
                await asyncio.to_thread(kill_hung_cleanup, proc.pid, 10)
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            await proc.wait()
    run.returncode = proc.returncode
    run.trials = scan_job_dir(run.job_dir, run.tasks, run.attempts)
    names = [t.trial for t in run.trials if t.trial]
    await asyncio.to_thread(remove_trial_containers, names)
