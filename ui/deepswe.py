"""DeepSWE view (BAR-6 suite): agentic coding benchmark run through Pier + mini-swe-agent.

Suite name, save key, run prefix and tasks all come from benchmarks/deepswe_subset.json.
"""
import asyncio
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import List

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from benchmarks import deepswe as ds
from benchmarks.base import BenchSummary
from benchmarks.runner import previous_runs, save_run
from client import ModelClient
from ui.components import CellGrid, ask_effort, effort_label
from ui.interrupt import run_interruptible

_ICONS = {"queued": ("·", "chrome"), "building": ("○", "status.running"),
          "setup": ("○", "status.running"), "agent": ("●", "status.running"),
          "verifying": ("◎", "status.running"), "passed": ("✓", "status.ok"),
          "failed": ("✗", "status.warn"), "error": ("!", "status.error")}
_PHASE = {"queued": "queued", "building": "building image", "setup": "installing agent",
          "verifying": "running tests"}


def _fmt_dur(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _trial_cell(t: ds.TrialState) -> Text:
    icon, style = _ICONS.get(t.status, ("?", "chrome"))
    text = Text()
    text.append(icon + " ", style=style)
    text.append(t.task, style="accent")
    text.append("\n")
    if t.status == "agent":
        text.append(f"step {t.steps}", style="status.running")
        text.append(f"  {_fmt_dur(t.elapsed())}", style="metric.label")
    elif t.done:
        if t.status == "error":
            text.append(t.error or "error", style="status.error")
        else:
            text.append(f"tests {t.f2p or '-'}", style=style)
            if t.partial is not None and t.status == "failed":
                text.append(f" ({t.partial:.2f})", style=style)
            text.append(f"  {t.steps} steps  {_fmt_dur(t.elapsed())}", style="metric.label")
    else:
        text.append(_PHASE.get(t.status, t.status), style="chrome")
        if t.started:
            text.append(f"  {_fmt_dur(t.elapsed())}", style="metric.label")
    return text


class DeepSWEView:
    def __init__(self, console: Console, server: dict, model: str, effort: str = "off"):
        self.console = console
        self.effort = effort
        self.client = ModelClient(server, model)
        self.server = server
        self.model = model
        self.subset = ds.load_subset()
        self.tasks = [t["id"] for t in self.subset["tasks"]]
        self.name = self.subset["name"]
        self.bench_key = self.subset["key"]

    async def run(self) -> None:
        c = self.console
        c.print(Panel(
            f"[accent.bold]{self.name}[/accent.bold]  [chrome]agentic coding · "
            f"{len(self.tasks)} fixed tasks from Datacurve's DeepSWE · Pier + mini-swe-agent[/chrome]",
            border_style="chrome.border", padding=(0, 1)))

        if ds.pier_version() is None and not await self._offer_setup():
            return

        problems = await asyncio.to_thread(ds.preflight, self.server, self.model)
        if problems:
            c.print("\n  [status.error]Can't run DeepSWE yet:[/status.error]")
            for p in problems:
                c.print(Text(f"   • {p}", style="status.warn"))
            return

        c.print("\n  [chrome]Checking tool calling...[/chrome]")
        tool_problem, interrupted = await run_interruptible(
            ds.probe_tool_calls(self.server, self.model))
        if interrupted:
            return
        if tool_problem:
            c.print(f"\n  [status.error]{self.model} can't run DeepSWE yet:[/status.error]")
            c.print(Text(f"   • {tool_problem}", style="status.warn"))
            return
        c.print("  [status.ok]✓ Tool calls work[/status.ok]")

        port = ds.server_port(self.server)
        if not await asyncio.to_thread(ds.ports_patch_ok, port):
            c.print(Text(
                f"\n  Pier's sandbox proxy only allows ports 80/443, but this server is on "
                f":{port}. The fix adds :{port} to Pier's proxy rule (the agent can still only "
                "reach this server). It must be re-applied after upgrading Pier.", style="status.warn"))
            if not Confirm.ask(f"[prompt]Patch Pier to allow port {port}?[/prompt]", default=True):
                return
            c.print(Text("  " + await asyncio.to_thread(ds.apply_ports_patch, port), style="chrome"))
            if not await asyncio.to_thread(ds.ports_patch_ok, port):
                c.print("  [status.error]Patch did not apply.[/status.error]")
                return

        c.print("\n  [chrome]Preparing task checkout...[/chrome]")
        try:
            await asyncio.to_thread(ds.ensure_checkout, self.subset["deepswe_commit"])
        except Exception as e:
            c.print(Text(f"  Could not prepare DeepSWE tasks: {e}", style="status.error"))
            return

        attempts = int(Prompt.ask("[prompt]Attempts per task[/prompt]", choices=["1", "3"], default="1"))
        concurrency = int(Prompt.ask("[prompt]Tasks at a time[/prompt]", choices=["1", "2", "3"],
                                     default="2"))
        self.effort = ask_effort(self.effort)
        try:
            used = await self.client.probe_effort(self.effort)
        except Exception as e:
            c.print(Text(f"  Server error: {type(e).__name__}: {e}", style="status.error"))
            return
        if effort_label(self.effort, used) != self.effort:
            c.print(f"  [chrome]Effort '{self.effort}' isn't supported by this model; "
                    f"the agent runs at '{used or 'on'}'.[/chrome]")
        n = len(self.tasks) * attempts
        lo, hi = n * 30 / concurrency / 60, n * 90 / concurrency / 60
        free = ds.docker_free_gb()
        c.print(Panel(
            f"{n} agent run(s) of up to 3 h each, {concurrency} at a time: expect roughly "
            f"[bold]{lo:.0f}–{hi:.0f} hours[/bold] with a local model.\n"
            f"Needs ~{ds.MIN_DOCKER_FREE_GB} GB of Docker disk "
            f"({free:.0f} GB free); each task's images are deleted when it finishes.\n"
            "The model's code runs inside Docker containers. Keep this window open: "
            "Ctrl+C stops the run and keeps the finished tasks.",
            title="[status.warn]Long run[/status.warn]", border_style="status.warn"))
        if not Confirm.ask(f"[prompt]Start {self.name}?[/prompt]", default=True):
            return

        await self._run_live(attempts, concurrency)

    async def _run_live(self, attempts: int, concurrency: int) -> None:
        job_name = ds.new_job_name(self.model, self.subset.get("run_prefix", ""))
        run = ds.DeepSWERun(job_name=job_name, job_dir=ds.JOBS_DIR / job_name,
                            tasks=self.tasks, attempts=attempts,
                            extra_body=self.client.effort_body(self.effort) or None)
        run.trials = ds.scan_job_dir(run.job_dir, self.tasks, attempts)
        layout = Layout()
        layout.split_column(Layout(name="header", size=3), Layout(name="main", ratio=1),
                            Layout(name="footer", size=6))
        title = (f"[accent.bold]{self.name}[/accent.bold]  [chrome]{self.model} · "
                 f"{attempts} attempt(s) · {concurrency} at a time · effort {self._effort_label()}"
                 "   (Ctrl+C to stop)[/chrome]")
        layout["header"].update(Panel(title, border_style="chrome.border"))
        start = time.monotonic()

        def repaint(trials: List[ds.TrialState]):
            layout["main"].update(CellGrid(trials, _trial_cell, title="Tasks", cell_min_w=34))
            layout["footer"].update(self._stats(trials, run, time.monotonic() - start))

        async def on_update(trials):
            repaint(trials)

        def on_stopping():
            layout["header"].update(Panel(
                "[status.warn]Stopping Pier and removing its containers (up to a minute)...[/status.warn]",
                border_style="status.warn"))

        repaint(run.trials)
        error = None
        try:
            with Live(layout, console=self.console, screen=True, refresh_per_second=2,
                      redirect_stdout=True, redirect_stderr=True):
                _, interrupted = await run_interruptible(ds.run_deepswe(
                    self.server, self.model, run, concurrency=concurrency,
                    on_update=on_update, on_stopping=on_stopping))
        except Exception as e:
            interrupted, error = False, e

        if error is not None:
            self.console.print(Text(f"  DeepSWE run failed: {type(error).__name__}: {error}",
                                    style="status.error"))
        if run.returncode not in (0, None) and not run.stopped:
            self.console.print(Text(f"  Pier exited with code {run.returncode}; "
                                    f"see {run.log_path}", style="status.warn"))
        self._summary(run, time.monotonic() - start, interrupted or run.stopped or error is not None,
                      attempts, concurrency)

    def _effort_label(self) -> str:
        return effort_label(self.effort, self.client.effective_effort(self.effort))

    @staticmethod
    def _stats(trials, run, elapsed) -> Panel:
        done = [t for t in trials if t.done]
        passed = sum(t.status == "passed" for t in done)
        active = [t for t in trials if t.started and not t.done]
        eta = "-"
        if done and len(done) < len(trials):
            eta = _fmt_dur((len(trials) - len(done)) * elapsed / len(done))
        free = ds.docker_free_gb()
        table = Table.grid(padding=(0, 2))
        for _ in range(4):
            table.add_column()
        table.add_row("[chrome.header]Passed[/chrome.header]", f"[status.ok]{passed}[/status.ok] / {len(done)} done",
                      "[chrome.header]Elapsed[/chrome.header]", _fmt_dur(elapsed))
        table.add_row("[chrome.header]Running[/chrome.header]", str(len(active)),
                      "[chrome.header]ETA[/chrome.header]", eta)
        table.add_row("[chrome.header]Docker free[/chrome.header]",
                      f"{free:.0f} GB" if free is not None else "?",
                      "[chrome.header]Total[/chrome.header]", str(len(trials)))
        last = run.last_log_line()
        table.add_row("[chrome.header]Pier[/chrome.header]", Text(last[-70:], style="chrome"), "", "")
        return Panel(table, title="Progress", border_style="chrome.border")

    # ------------------------------------------------------------------ #
    def _summary(self, run: ds.DeepSWERun, wall: float, stopped: bool, attempts: int,
                 concurrency: int) -> None:
        c = self.console
        items = ds.to_item_results(run.trials)
        s = BenchSummary.from_results(self.bench_key, self.model, len(items), items, wall, stopped)
        if s.finished == 0:
            c.print("  [status.warn]No DeepSWE tasks finished.[/status.warn]")
            return
        lo, hi = s.ci
        langs = {t["id"]: t["language"] for t in self.subset["tasks"]}
        roles = {t["id"]: t.get("role", "") for t in self.subset["tasks"]}

        table = Table(title=f"[accent.bold]{self.name} — "
                      + ("Partial Results" if stopped else "Results") + "[/accent.bold]",
                      border_style="chrome.border")
        table.add_column("Task")
        table.add_column("Role", style="chrome")
        table.add_column("Lang", style="chrome")
        table.add_column("Result", justify="center")
        table.add_column("Partial", justify="right")
        table.add_column("Target tests", justify="right")
        table.add_column("Steps", justify="right")
        table.add_column("Time", justify="right")
        for task in self.tasks:
            mine = [t for t in run.trials if t.task == task]
            marks = " ".join(_ICONS[t.status][0] if t.done else "·" for t in mine)
            done = [t for t in mine if t.done]
            table.add_row(task, roles.get(task, ""), langs.get(task, ""), marks,
                          ", ".join("-" if t.partial is None else f"{t.partial:.2f}" for t in done) or "-",
                          ", ".join(t.f2p or "-" for t in done) or "-",
                          ", ".join(str(t.steps) for t in done) or "-",
                          ", ".join(_fmt_dur(t.elapsed()) for t in done) or "-")
        c.print()
        c.print(table)
        if s.mean_partial is not None:
            c.print(Text.assemble(
                ("  Suite score ", "chrome.header"), (f"{s.mean_partial:.2f}", "metric"),
                (f"  (mean partial credit over {s.finished} trials; share of tests passing)",
                 "chrome")))
        c.print(Text.assemble(
            ("  Pass rate ", "chrome.header"), (f"{100 * s.accuracy:.0f}%", "metric"),
            (f"  ({s.correct}/{s.finished} trials, 95% CI {100 * lo:.0f}–{100 * hi:.0f}%)", "chrome")))
        errors = [t for t in run.trials if t.status == "error"]
        if errors:
            c.print(Text(f"  {len(errors)} trial(s) errored (counted as failed), e.g. {errors[0].error}",
                         style="status.warn"))

        self._reference_table(100 * s.accuracy)

        config = {"suite": self.name, "server": self.server.get("url"), "server_type": self.server.get("type"),
                  "attempts": attempts, "concurrency": concurrency, "job_dir": str(run.job_dir),
                  "thinking": self.effort != "off", "effort": self.effort,
                  "effort_used": self.client.effective_effort(self.effort),
                  "pier_version": ds.pier_version(), "deepswe_commit": self.subset["deepswe_commit"],
                  "tasks": self.tasks}
        path = save_run(s, items, config)
        prev = previous_runs(self.bench_key, self.model, limit=5, exclude=path)
        if prev:
            pt = Table(title="Previous runs (this model)", border_style="chrome.border",
                       title_style="chrome.header")
            pt.add_column("When", style="chrome")
            pt.add_column("Trials", justify="right")
            pt.add_column("Pass rate", justify="right")
            pt.add_column("Score", justify="right")
            pt.add_column("Effort", justify="center")
            for r in prev:
                ps, pc = r.get("summary") or {}, r.get("config") or {}
                mp = ps.get("mean_partial")
                # Runs before effort existed used the model's default
                eff = (effort_label(pc["effort"], pc.get("effort_used"))
                       if "effort" in pc else "default")
                pt.add_row((r.get("saved_at") or "")[:16].replace("T", " "), str(ps.get("finished", "")),
                           f"{100 * ps.get('accuracy', 0):.0f}%", "-" if mp is None else f"{mp:.2f}",
                           eff)
            c.print()
            c.print(pt)
        c.print(Text(f"\n  Trajectories: {shlex.join(ds.resolve_pier() + ['view', str(run.job_dir)])}",
                     style="chrome"))

    async def _offer_setup(self) -> bool:
        """Pier is missing: offer to run setup_deepswe.py. True to carry on
        (preflight then reports anything still missing, such as Docker)."""
        c = self.console
        home = str(ds.PIER_HOME).replace(str(Path.home()), "~", 1)
        c.print(Text(
            f"\n  Pier isn't installed. The setup script installs Pier {ds.PIER_VERSION} into its "
            f"own virtualenv in {home} (nothing system-wide), clones the task repo, and "
            "allows this server's port through Pier's proxy. Docker must already be installed.",
            style="status.warn"))
        if not Confirm.ask("[prompt]Run the setup script now?[/prompt]", default=True):
            return False
        cmd = [sys.executable, str(ds.SETUP_TOOL), "--port", str(ds.server_port(self.server))]
        await asyncio.to_thread(subprocess.run, cmd)
        if ds.pier_version() is None:
            c.print("  [status.error]Pier is still not installed; see the output above.[/status.error]")
            return False
        return True

    def _reference_table(self, mine_pct: float) -> None:
        ref = self.subset["reference"]
        models = ref["models"]
        show = models[:4] + [m for m in models if m.get("open")]
        rows = sorted({m["model"]: m for m in show}.values(), key=lambda m: -m["subset_pct"])
        n = len(self.tasks)
        t = Table(title=f"Same {n} tasks, leaderboard models (pass rate)", border_style="chrome.border",
                  title_style="chrome.header")
        t.add_column("Model")
        t.add_column(f"These {n}", justify="right")
        t.add_column("All tasks", justify="right", style="chrome")
        placed = False
        for m in rows:
            if not placed and mine_pct >= m["subset_pct"]:
                t.add_row(f"[accent.bold]▸ {escape(self.model)} (this run)[/accent.bold]",
                          f"[metric]{mine_pct:.0f}%[/metric]", "-")
                placed = True
            t.add_row(escape(m["model"]), f"{m['subset_pct']:.0f}%", f"{m['full_pct']:.0f}%")
        if not placed:
            t.add_row(f"[accent.bold]▸ {escape(self.model)} (this run)[/accent.bold]",
                      f"[metric]{mine_pct:.0f}%[/metric]", "-")
        self.console.print()
        self.console.print(t)
        self.console.print(Text(f"  {ref['note']} Source: {ref['source']}", style="chrome"))
