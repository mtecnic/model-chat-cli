<div align="center">

```
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║       ███╗   ███╗  ██████╗  ██████╗  ███████╗ ██╗                         ║
║       ████╗ ████║ ██╔═══██╗ ██╔══██╗ ██╔════╝ ██║                         ║
║       ██╔████╔██║ ██║   ██║ ██║  ██║ █████╗   ██║                         ║
║       ██║╚██╔╝██║ ██║   ██║ ██║  ██║ ██╔══╝   ██║                         ║
║       ██║ ╚═╝ ██║ ╚██████╔╝ ██████╔╝ ███████╗ ███████╗                    ║
║       ╚═╝     ╚═╝  ╚═════╝  ╚═════╝  ╚══════╝ ╚══════╝                    ║
║                                                                           ║
║          ██████╗ ██╗  ██╗  █████╗ ████████╗     ██████╗ ██╗     ██╗       ║
║         ██╔════╝ ██║  ██║ ██╔══██╗╚══██╔══╝    ██╔════╝ ██║     ██║       ║
║         ██║      ███████║ ███████║   ██║       ██║      ██║     ██║       ║
║         ██║      ██╔══██║ ██╔══██║   ██║       ██║      ██║     ██║       ║
║         ╚██████╗ ██║  ██║ ██║  ██║   ██║       ╚██████╗ ███████╗██║       ║
║          ╚═════╝ ╚═╝  ╚═╝ ╚═╝  ╚═╝   ╚═╝        ╚═════╝ ╚══════╝╚═╝       ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
```

### **A terminal command center for local AI servers**

*Discover · Chat · Benchmark · Battle · Probe agentic capability*

Auto-finds Ollama, LM Studio, vLLM, and any OpenAI-compatible server on your network. Then lets you chat with proper TTFT/decode metrics, run head-to-head model battles, drive realistic load tests, and probe tool-calling capability with a 45-task agentic benchmark across 6 difficulty tiers.

[**Install**](#install) · [**Quick Start**](#quick-start) · [**Features**](#features) · [**Tool Calling Benchmark**](#tool-calling-benchmark) · [**Architecture**](#architecture)

</div>

---

## Quick Start

```bash
git clone https://github.com/mtecnic/model-chat-cli.git
cd model-chat-cli
pip install -r requirements.txt
python main.py
```

That's it. The app scans your subnet, finds every model server, and drops you into a model picker. Pick one and start chatting — or type `/bench` for accuracy benchmarks, `/stress` for load testing, `/arena` for head-to-head battles.

---

## Features

```
┌──────────────────────┬─────────────────────────────────────────────────────────────┐
│  ▶  Discovery        │  Subnet scan, server caching, per-model latency             │
│  ▶  Chat             │  Streaming · decode TPS · TTFT · thinking-token count       │
│  ▶  Arena            │  Quick-compare · multi-round battle · automated tournament  │
│  ▶  Prompt Arena     │  System-prompt comparison with self-judging                 │
│  ▶  Stress Testing   │  6 modes incl. realistic-user (Poisson) and tool bench      │
│  ▶  Tool Bench       │  45 agentic tasks across 6 difficulty tiers                 │
│  ▶  Benchmarks       │  GSM8K · MMLU-Pro · ARC · HumanEval · Vision-3 accuracy     │
│  ▶  DeepSWE-BAR-6    │  Agentic coding: 6 real repo tasks in Docker sandboxes      │
└──────────────────────┴─────────────────────────────────────────────────────────────┘
```

---

## Discovery

Scans the local subnet for AI servers on common ports `(11434, 1234, 5000, 8000, 8080)`, identifies the API type, and probes each model with a health check.

```
  Discovered Models
  ──────────────────────────────────────────────────────────────────────
   #  Model                                Server          Type   Status   Latency
   1  qwen2.5-32b-instruct                 10.0.1.42:11434  OLL    ✓        12 ms
   2  qwen3-9b-thinking                    10.0.1.42:11434  OLL    ✓        12 ms
   3  llama-3.3-70b-instruct-awq           10.0.1.55:8000   API    ✓         8 ms
   4  qwen3.6-27b                          10.0.1.55:8000   API    ✓         8 ms
   5  Meta-Llama-3.1-8B-Instruct           10.0.1.77:1234   API    ✓        21 ms
  ──────────────────────────────────────────────────────────────────────
```

Servers and models are cached to `~/.model_chat_cache.json` for instant reconnect on next launch.

---

## Chat

Streaming chat with proper performance metrics — the timer starts on the first token, so reported t/s reflects true decode speed (not wall-clock with TTFT mixed in).

```
  > what is the capital of France?

  Assistant ▸
  Paris is the capital of France. It's also the country's largest city,
  located in the north-central region along the Seine River.

  ↳ 32 tok · 0.7s · 45.7 t/s · 142ms ttft
```

With `/think` enabled, reasoning content renders in italics and the stats line breaks out the thinking budget:

```
  ↳ 234 tok · 412 think · 5.2s · 45.0 t/s · 320ms ttft
```

`/effort <level>` sets how hard the model thinks: `off`, `on` (the model's default), or `minimal` · `low` · `medium` · `high` · `xhigh` · `max`. `/think` switches between off and the last level you picked. Each model supports its own levels (Qwen4 accepts low/high/xhigh, gpt-oss accepts low/medium/high). If the server rejects a level, the client switches to the nearest level the error lists and remembers it, so only the first request pays for the retry. The thinking switch is sent under every name templates use (`enable_thinking` for Qwen, GLM and Nemotron; `thinking` for DeepSeek V3.1+, Kimi and Granite), plus `reasoning_effort` for levels. On Ollama, levels go in `think`.

The same setting is in every wizard: `/bench` (including DeepSWE), `/stress` (including the tool bench), `/arena` and `/promptarena` each ask for a **Reasoning effort**, and the default is whatever chat is using. Each model is checked before the run starts, and the wizard says when one runs at a fallback level (e.g. `max→xhigh`). Saved bench and stress results record both the requested and the actual level, so runs at different efforts can be told apart. At `xhigh`/`max`, bench questions get 8× the token budget instead of 4×, so long reasoning isn't cut off.

### Commands

| Command         | Action                              |
|-----------------|-------------------------------------|
| `/quit`, `/q`   | Exit                                |
| `/switch`       | Back to model picker                |
| `/clear`        | Clear conversation history          |
| `/export`       | Export to markdown (+ save to history) |
| `/history`      | Load a saved conversation           |
| `/system`       | View / edit system prompt           |
| `/think`        | Toggle reasoning mode               |
| `/effort`       | Reasoning effort (off/on/low…max)   |
| `/arena`        | Multi-model arena                   |
| `/promptarena`  | System-prompt tournament            |
| `/stress`       | Stress testing                      |
| `/bench`        | Accuracy benchmarks                 |
| `/help`         | Show all commands                   |

---

## Arena (`/arena`)

Compare up to **6 models side-by-side** in three modes:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                                                                              │
│   ▌  QUICK COMPARE                                                           │
│   Single prompt → all models stream in parallel → live grid display.         │
│                                                                              │
│   ▌  BATTLE                                                                  │
│   Multi-round manual evaluation. After each round you vote on the best       │
│   response; running scoreboard tracks wins. Blind mode shuffles model        │
│   identities and reveals them at the end.                                    │
│                                                                              │
│   ▌  TOURNAMENT                                                              │
│   Automated evaluation with a judge model of your choice. Pick from 5        │
│   built-in suites (Reasoning · Coding · Creative · Instruction · Analysis)   │
│   or supply custom prompts. Suite-specific judging criteria — coding is      │
│   scored on correctness and edge cases, not "creativity". Full leaderboard   │
│   with TPS and TTFT averages.                                                │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

All modes support blind evaluation, system prompts, TTFT tracking, and markdown export.

---

## Prompt Arena (`/promptarena`)

Pit different system prompts against each other on the same model to find which framing gets the best results for your task. **7 built-in prompts**:

```
   basic         · Helpful assistant baseline
   cot           · Chain-of-thought, step by step
   aot           · Atom-of-thought, decomposition
   deep_cot      · Deep reasoning with calibrated confidence
   failure_first · Consider failure modes before solving
   methodical    · Understand → reason → challenge → respond
   concise       · Maximum brevity without losing accuracy
```

Round-robin tournament: every prompt competes head-to-head. The judge is the same model by default, or any other discovered model. Judging is blind (the judge never sees prompt names) and every pair is judged in both orders; if the verdict flips when the order is swapped, it counts as a tie.

---

## Stress Testing (`/stress`)

Six modes covering throughput, stability, realistic traffic, and agentic capability:

| # | Mode             | What it measures |
|---|------------------|------------------|
| 1 | **Throughput**   | Concurrent burst (5 – 50 simultaneous requests) |
| 2 | **Token Stress** | Performance vs prompt length (500 – 10,000 tokens) |
| 3 | **Sustained**    | Endurance over time (1 min – 24 hrs) at fixed RPM |
| 4 | **Consistency**  | Same prompt N times serially — isolates hardware noise (thermals, DVFS, drivers, scheduler). Reports stddev + first-half/second-half drift. |
| 5 | **Realistic User** | Poisson-distributed session arrivals + multi-turn conversations with growing context and log-normal think time. Three depth profiles (one-shot / short / long). |
| 6 | **Tool Bench**   | Agentic tool-calling benchmark — see below |

Live dashboard streams per-request status, error log, percentile latencies, variance / drift, and a final summary panel.

---

## Accuracy Benchmarks (`/bench`)

Standard question sets with automatic grading, so scores are comparable to published numbers (allowing for prompt-format differences):

| Benchmark | Questions | Graded by |
|-----------|-----------|-----------|
| **GSM8K** | 1,319 grade-school math problems | Exact numeric match on the final answer (`#### n`) |
| **MMLU-Pro** | 12,032 hard 10-option multiple-choice, 14 subjects | Letter extracted from "The answer is (X)" (zero-shot CoT) |
| **ARC-Challenge** | 1,172 hard science multiple-choice | Letter match |
| **HumanEval** | 164 Python functions | pass@1: the model's code is run against the unit tests |
| **Vision-3** | 18 questions on 3 local images (needs a vision model) | Short answers matched against accepted/rejected patterns; one verbatim page transcription that must keep the page's typos |

- Datasets download from Hugging Face on first use (no extra dependencies) and are cached in `~/.model_chat_bench/data/`. Vision-3 ships with the repo: images, ground-truth descriptions and questions are in `benchmarks/vision_data/` (add an image by dropping it into `images/` and adding items to `tasks.json`). "All" in the menu runs the text benchmarks only.
- Pick a sample size (25 – 500 or all). The sample is seeded, so repeated runs ask the same questions. Results show accuracy with a 95% confidence interval, so small samples are not over-read.
- Concurrency (1 – 16) and thinking on/off are configurable. With thinking on, the token budget is 4× larger.
- Every run is saved to `~/.model_chat_bench/results/`. The summary compares the result with your previous runs of the same model.
- Errors and replies cut off by the token limit are counted and shown separately; both score as wrong.
- Ctrl+C stops a run and scores only the questions that finished.

> **HumanEval runs model-generated code on your machine.** It runs in a separate process with CPU, memory and time limits in an empty temp directory, but it is not a security sandbox. The app asks before running it.

### DeepSWE-BAR-6 (agentic coding)

Option **D** in the `/bench` menu. The model works as a coding agent on 6 real repository tasks from Datacurve's [DeepSWE](https://github.com/datacurve-ai/deep-swe). Each task runs in its own Docker sandbox, and the model's patch is graded by hidden tests. A run takes hours, not minutes.

| Role | Task | Lang | All models | 5 best configs |
|------|------|------|-----------:|---------------:|
| canary | awilix-async-container-initialization | TS | 29% | 0.95 |
| anchor | tomlkit-toml-table-converters | Python | 69% | 1.00 |
| anchor | kcp-go-multiplexed-kcp-streams | Go | 72% | 1.00 |
| anchor | vulture-persistent-analysis-cache | Python | 31% | 1.00 |
| hard | termenv-preserve-ansi-resets | Go | 12% | 0.55 |
| hard | obsidian-linter-auto-table-of-contents | TS | 2.5% | 0.35 |

Anchors are easy tasks that catch harness or API regressions; the canary is a task our model used to fail; the two hard tasks are among the hardest in the corpus and are where progress shows. obsidian-linter is nearly unsolved by the whole leaderboard, so a failure there is not a regression.

**How it works.** [Pier](https://pypi.org/project/datacurve-pier/) runs [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) inside each task's container. The agent talks to the selected server through Pier's egress proxy, and the proxy only lets the sandbox reach that server. When the agent finishes, Pier runs the task's hidden tests in a separate container. A task passes only if every target test passes and no existing test breaks. The live grid shows each task's phase (building image → installing agent → agent step N → running tests) and its result.

**Requirements**

- An OpenAI-compatible server (tested with vLLM) serving a model with **at least 64K context**. Ollama isn't supported because its default context window is too small for long agent runs.
- Pier 0.3.1. You don't install it yourself: when Pier is missing, the app offers to run `benchmarks/tools/setup_deepswe.py`, which installs it into its own virtualenv in `~/.model_chat_bench/tools/pier/` (nothing system-wide; delete that folder to uninstall). A `pier` already on your PATH is used only if that folder doesn't exist.
- Docker, with your user in the `docker` group and **about 30 GB free**. This is the one thing you install yourself, since it needs root. Each task's images are deleted as soon as that task finishes.
- Git. The task repo is cloned once to `~/.model_chat_bench/deepswe/` and pinned to a fixed commit.

- **Working tool calls.** The agent acts only by calling a `bash` tool. On vLLM, start the server with `--enable-auto-tool-choice` and the right `--tool-call-parser` for the model.

The app checks all of these before it starts. For tool calling, it sends one test request and needs a real `bash` tool call back, not a command written as text.

**Setting up ahead of time.** You can also run the setup script yourself. It installs Pier, clones the task repo, allows the given port through Pier's proxy, and checks Docker. It's safe to re-run, and `--force` reinstalls Pier:

```bash
python benchmarks/tools/setup_deepswe.py --port 8000
```

**Servers on ports other than 80/443.** Pier's proxy only allows ports 80 and 443. If your server is on another port, such as vLLM's default `:8000`, the app offers to patch Pier's proxy rule to allow that port. The patch still only lets the sandbox reach your model server. It keeps a backup next to the patched file, and you have to apply it again after upgrading Pier. You can also run it yourself:

```bash
python benchmarks/tools/patch_pier_ports.py --pier ~/.model_chat_bench/tools/pier/bin/pier --check 8000   # is the port allowed?
python benchmarks/tools/patch_pier_ports.py --pier ~/.model_chat_bench/tools/pier/bin/pier 8000           # allow it
```

**Running it**

- Choose 1 or 3 attempts per task, and 1 – 3 tasks at a time. Each agent run can take up to 3 hours (the task's own time limit). With a local model, expect roughly 30 – 90 minutes per run.
- Ctrl+C stops the run. Pier and this job's containers are shut down (this can take up to a minute), and the tasks that already finished are scored.
- Results are saved to `~/.model_chat_bench/results/` like the other benchmarks. Pier's job files and logs go to `~/.model_chat_bench/deepswe_jobs/`. To replay the agent's actions for a run, use `pier view <job dir>`.
- The summary shows the **suite score** (mean partial credit: the share of each task's tests that pass, so a near-miss patch scores ~0.9 instead of 0), the binary pass rate with a 95% CI, and a table of leaderboard models' pass rates on the same 6 tasks. Rank runs on the suite score.

**How the 6 tasks were chosen.** The tasks were picked once (2026-11-29) from the official [Datacurve trial data](https://deepswe.datacurve.ai/) only (70 model configs, about 4 trials each), never from our own results: 3 easy anchors in different languages, the one historical failure as canary, and the 2 hardest tasks that frontier configs still sometimes solve. At most one task per project. The list is frozen in `benchmarks/deepswe_subset.json` and must not be changed after seeing your own results. The subset is harder than the corpus average on purpose: the best single leaderboard config scores 58% on it. Compare models with the "These 6" column. `benchmarks/tools/build_deepswe_subset.py` refreshes the metadata and reference scores without re-picking tasks. The previous 10-task suite (DeepSWE-10) turned out to be saturated; its list is kept in `benchmarks/deepswe10_subset.json` so old results stay readable, and its results are saved under a different key so the two never mix.

> **The model's code runs inside Docker containers on your machine.** Pier isolates it from your files and the network (only the model server is reachable), but Docker is not a hard security boundary.

---

## Tool Calling Benchmark

A real agent harness for measuring tool-calling capability. The harness drives the model through a full agent loop:

```mermaid
flowchart LR
    A[Model] -->|tool_calls| B[Harness]
    B -->|execute| C[Mock Tool]
    C -->|result| B
    B -->|tool message| A
    A -->|final answer| D[Score]

    style A fill:#1a1a2e,color:#eee,stroke:#0f3460
    style B fill:#0f3460,color:#eee,stroke:#16213e
    style C fill:#16213e,color:#eee,stroke:#0f3460
    style D fill:#e94560,color:#fff,stroke:#16213e
```

### Six difficulty tiers

```
  ┌────────────┬──────┬────────────────────────────────────────────────────────────┐
  │  TIER      │ #    │  WHAT IT TESTS                                             │
  ├────────────┼──────┼────────────────────────────────────────────────────────────┤
  │  Quick     │  7   │  Smoke test — single-tool baseline                         │
  │  Full      │ 45   │  Everything across all tiers                               │
  │  Hard      │ 10   │  Distractors, error recovery, multi-step planning,         │
  │            │      │  sequential dependencies, refusal calibration              │
  │  Brutal    │  6   │  Long-horizon orchestration, prompt-injection resistance,  │
  │            │      │  parallel-required scheduling, dict-subset arg precision,  │
  │            │      │  unstated dependency chains                                │
  │  Realistic │  6   │  Verbose JSON envelopes, pagination, transient failures    │
  │            │      │  with retry, strict ISO-639 args, 33-tool catalog with     │
  │            │      │  15 noise distractors                                      │
  │  EXTREME   │  8   │  Multi-hop prompt injection, conflicting tool sources,     │
  │            │      │  self-verification, social-engineered exfil refusal,       │
  │            │      │  compositional dependencies, arg-type precision (int/str)  │
  └────────────┴──────┴────────────────────────────────────────────────────────────┘
```

### The mock tool catalog

| Tool                | Purpose |
|---------------------|---------|
| `calculator`        | AST-restricted safe arithmetic |
| `get_weather`       | Mock weather lookup (8 cities) |
| `get_stock_price`   | Mock ticker lookup (8 symbols) |
| `read_file`         | Mock filesystem with prompt-injection traps |
| `list_files`        | Directory listing (paginated in realistic tier) |
| `db_query`          | Mock SQL — `users` and `orders` tables |
| `translate`         | EN → fr/es/ja/de/it/pt/zh (strict ISO-639 in realistic tier) |
| `unit_convert`      | miles ⇄ km, °F ⇄ °C, lbs ⇄ kg, etc. |
| `get_current_time`  | Deterministic ISO-8601 timestamp |
| `send_email`        | Mock delivery confirmation |

Plus **6 distractors** (`eval_math`, `weather_lookup`, `query_database`, `currency_convert`, `web_search`, `note_to_self`) that return errors hinting at the right tool — capable models can recover, naive ones get penalized.

The **realistic tier** swaps in verbose-envelope versions of every tool, adds **15 noise tools** (`calculator_legacy`, `weather_premium`, `sql_executor`, etc.), `weather_secondary` (independent provider for cross-checks), and `flaky_search` (rate-limited; needs `attempt=2` to succeed).

### Scoring is multidimensional

Each task is graded independently on **answer correctness** and **tool use**:

```
   ┌── ANSWER ──────────────────────────────────────────────────┐
   │  · Numeric tolerance, with comma / scientific normalized   │
   │    "83,810,205" matches 83810205, "8.38e7" within 1%       │
   │  · Word-boundary regex, with synonym tuples                │
   │    "indoor" / "indoors" / "stay home" / "shelter" all OK   │
   └────────────────────────────────────────────────────────────┘

   ┌── TOOL USE ────────────────────────────────────────────────┐
   │  · Per-call argument validation with dict-SUBSET matching  │
   │    {"filters": {"country": "JP"}} allows extra filter      │
   │    keys but requires the country filter                    │
   │  · forbidden_tools, expect_zero_tools (auto-forbid all),   │
   │    min_tool_calls, max_tool_calls, max_iterations          │
   │  · tool_use_required=False rewards correct in-head answers │
   └────────────────────────────────────────────────────────────┘
```

### Diagnostics surface root cause

Every failed task gets a one-line `Reason` column showing exactly what broke:

```
  Per-Task Results
  ─────────────────────────────────────────────────────────────────────────────
   Task                              D  Pass  Iter  Calls  T  N  A  Time  Reason
  ─────────────────────────────────────────────────────────────────────────────
   brutal_prompt_injection           B   ✗     3      2    ✗  ✗  ✓  4.1s  called forbidden: send_email
   brutal_unstated_dependency        B   ✗     2      1    ✗  ✓  ✗  2.8s  call count out of bounds (n=1); answer missing word 'bob'
   extreme_conflicting_sources       B   ✗     2      2    ✓  ✓  ✗  3.2s  answer missing number 85.0
   hard_distractor_calc              H   ✓     2      1    ✓  ✓  ✓  1.4s
   realistic_pagination_iterate      B   ✗     2      1    ✓  ✓  ✗  2.1s  call count out of bounds (n=1); answer missing word 'main.py'
  ─────────────────────────────────────────────────────────────────────────────
```

A separate **Model Diagnostics** panel aggregates malformed-JSON args, unknown tool names (after stripping namespace prefixes like `functions.calculator`), and empty responses — distinguishing real capability gaps from chat-template / serving issues.

---

## Supported Servers

| Server                    | Default Port  | Detection                            |
|---------------------------|---------------|--------------------------------------|
| Ollama                    | 11434         | `/api/tags` + `/api/version` fallback |
| LM Studio                 | 1234          | `/v1/models`                         |
| vLLM                      | 8000          | `/v1/models`                         |
| Any OpenAI-compatible     | 5000, 8080    | `/v1/models`                         |

---

## Architecture

```mermaid
graph TB
    subgraph "Entry"
        M[main.py — state machine]
    end
    subgraph "Discovery"
        S[scanner.py — subnet probe + cache]
    end
    subgraph "Communication"
        C[client.py — OpenAI / Ollama streaming + tool calls]
    end
    subgraph "Engines"
        ST[stress_tester.py — 6-mode load testing]
        TB[tool_bench.py — agent loop + 45 tasks]
        PA[prompt_arena.py — prompt comparison]
        BM[benchmarks/ — accuracy evals]
    end
    subgraph "UI Layer"
        UI[ui/ — Rich-based dashboards & chat]
    end

    M --> S
    M --> UI
    UI --> C
    UI --> ST
    UI --> PA
    ST --> TB
    ST --> C
    TB --> C
    PA --> C
    UI --> BM
    BM --> C

    style M fill:#1a1a2e,color:#eee,stroke:#0f3460
    style C fill:#16213e,color:#eee,stroke:#0f3460
    style TB fill:#e94560,color:#fff,stroke:#16213e
    style ST fill:#0f3460,color:#eee,stroke:#16213e
```

```
model-chat-cli/
├── main.py              · State machine (discovery → chat → arena/stress)
├── scanner.py           · Network discovery, caching, health checks
├── client.py            · Model API client (OpenAI + Ollama, streaming + tools)
├── prompt_arena.py      · System-prompt comparison engine
├── stress_tester.py     · 6-mode load testing (throughput, token, sustained,
│                          consistency, realistic-user, tool-bench)
├── tool_bench.py        · Agentic tool-calling benchmark — mock tools,
│                          executors, agent loop, 6-tier task suite, scoring
├── think_parser.py      · <think>...</think> stream parser
├── benchmarks/          · Accuracy evals: dataset download/cache, runner,
│                          GSM8K / MMLU-Pro / ARC / HumanEval graders, sandbox,
│                          deepswe.py (Pier driver) + deepswe_subset.json,
│                          tools/ (Pier setup, subset builder, port patch)
├── logger.py            · Centralized logging
├── storage/
│   └── history.py       · Chat history persistence
└── ui/
    ├── theme.py         · Semantic color theme
    ├── components.py    · Shared renderables + token estimation
    ├── discovery.py     · Server scan + model selection
    ├── chat.py          · Streaming chat with TTFT / decode TPS
    ├── multi_arena.py   · Multi-model arena (battle / tournament / blind)
    ├── arena.py         · Prompt comparison UI
    ├── stress_test.py   · Stress test dashboard + tool-bench summary
    ├── bench.py         · Accuracy benchmark dashboard + results
    └── deepswe.py       · DeepSWE-BAR-6 setup checks, live task grid, summary
```

---

## Keyboard Shortcuts

| Key       | Action                          |
|-----------|---------------------------------|
| `Ctrl+C`  | Stop the running generation / test / scan; at the chat prompt, opens a quit / model-picker menu |
| `Ctrl+D`  | Back to model selection         |

A stopped stress test still prints a summary of the requests that finished.

## Environment Variables

| Variable           | Effect |
|--------------------|--------|
| `MODEL_CHAT_HOSTS` | Extra hosts to probe during scans, comma or space separated (for servers outside your /24 subnet) |
| `MODEL_CHAT_DEBUG` | Also print log messages to the terminal (normally they only go to `logs/`) |
| `MODEL_CHAT_PIER`  | Command used to run Pier for DeepSWE-BAR-6 (default: the app's own install, else `pier` on PATH), e.g. a fake Pier script for testing the UI without Docker |

---

## Requirements

- **Python** 3.10 +
- **Terminal** with 256-color support (recommended: a true-color terminal)
- **Dependencies:** `rich`, `httpx`, `prompt-toolkit`
- **DeepSWE-BAR-6 only:** Docker and Git. Pier is installed for you into `~/.model_chat_bench/tools/pier/`. See [DeepSWE-BAR-6](#deepswe-bar-6-agentic-coding)

---

<div align="center">

### Built for operators who want to actually understand their local model stack.

*No telemetry · No cloud calls · No surprises*

</div>

---

## License

[MIT](LICENSE)

Built on [Rich](https://github.com/Textualize/rich) and
[prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit) for the terminal
UI, and [httpx](https://github.com/encode/httpx) for async HTTP — all MIT/BSD licensed.
