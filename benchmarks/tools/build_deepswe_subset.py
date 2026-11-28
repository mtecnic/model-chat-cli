#!/usr/bin/env python3
"""Regenerate benchmarks/deepswe_subset.json (the DeepSWE-10 task list + reference scores).

    python benchmarks/tools/build_deepswe_subset.py <deep-swe checkout> <report.html>

<report.html> is the unofficial community analysis page
(https://phly95.github.io/deepswe-interactive-report/), saved locally. Its
TASKS / HEATMAP_DATA / MODELS tables give per-task solve rates for each
leaderboard model (~4 trials per model per task).

The task list is FIXED (chosen by the rule in SELECTION_RULE using other
models' results only). Re-running this script refreshes metadata and
reference scores; it never re-picks tasks.
"""
import json
import re
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

DEEPSWE_COMMIT = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
REPORT_URL = "https://phly95.github.io/deepswe-interactive-report/"
FETCHED = "2026-11-27"

TASKS = [
    "happy-dom-abort-pending-body-reads",
    "sql-formatter-bigquery-pipe-formatting",
    "awilix-async-container-initialization",
    "ofetch-per-origin-circuit-breaker",
    "returns-validated-error-accumulation",
    "vulture-persistent-analysis-cache",
    "tomlkit-toml-table-converters",
    "ytt-jsonpath-query-api",
    "geo-shapeindex-serialization",
    "kcp-go-multiplexed-kcp-streams",
]

SELECTION_RULE = (
    "Chosen 2026-11-27 from other models' results only (never the user's): GitHub repo "
    "<15 MB; 25-75% solve rate across all leaderboard models; 10-60% average among the 7 "
    "open-weight models with >=2 of them solving it; at most one task per project. "
    "Do not swap tasks after seeing your own results."
)

OPEN_MODELS = ["deepseek-v4-pro", "glm-5-1", "kimi-k2-6", "minimax-m2-7",
               "mimo-v2-5", "mimo-v2-5-pro", "qwen3-6-plus"]


def _js_value(src: str, name: str):
    """Extract `const NAME = <json-ish literal>` from the report's script."""
    i = src.index(name + " =") + len(name) + 2
    while src[i] not in "[{":
        i += 1
    depth = 0
    for j in range(i, len(src)):
        if src[j] in "[{":
            depth += 1
        elif src[j] in "]}":
            depth -= 1
            if depth == 0:
                return json.loads(re.sub(r",\s*([\]}])", r"\1", src[i:j + 1]))
    raise ValueError(f"unterminated {name}")


def main(checkout: Path, report: Path) -> dict:
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != DEEPSWE_COMMIT:
        sys.exit(f"checkout is at {head or '?'}, expected {DEEPSWE_COMMIT}")

    src = report.read_text(encoding="utf-8", errors="replace")
    rates = {t["name"]: t for t in _js_value(src, "TASKS")}
    heat = _js_value(src, "HEATMAP_DATA")

    tasks = []
    for tid in TASKS:
        meta = tomllib.loads((checkout / "tasks" / tid / "task.toml").read_text())
        md = meta["metadata"]
        h = heat[tid]
        tasks.append({
            "id": tid,
            "title": md.get("display_title", ""),
            "language": md["language"],
            "repository": md["repository_url"].removeprefix("https://github.com/").removesuffix(".git"),
            "docker_image": meta["environment"]["docker_image"],
            "community_solve_rate": rates[tid]["rate"],
            "open_model_solve_rate": round(statistics.mean(h[m] for m in OPEN_MODELS if m in h), 1),
        })

    models = sorted({m for t in heat.values() for m in t})
    reference = []
    for m in models:
        full = [heat[t][m] for t in heat if m in heat[t]]
        sub = [heat[t][m] for t in TASKS if m in heat[t]]
        if len(sub) == len(TASKS):
            reference.append({"model": m, "subset_pct": round(statistics.mean(sub), 1),
                              "full_pct": round(statistics.mean(full), 1)})
    reference.sort(key=lambda r: -r["full_pct"])

    return {
        "name": "DeepSWE-10",
        "deepswe_repo": "https://github.com/datacurve-ai/deep-swe",
        "deepswe_commit": DEEPSWE_COMMIT,
        "selection_rule": SELECTION_RULE,
        "tasks": tasks,
        "reference": {
            "source": REPORT_URL,
            "note": ("Unofficial community data, ~4 trials per model per task, fetched "
                     f"{FETCHED}. The subset is easier than the full 113 tasks."),
            "models": reference,
        },
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    out = Path(__file__).resolve().parent.parent / "deepswe_subset.json"
    data = main(Path(sys.argv[1]), Path(sys.argv[2]))
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(data['tasks'])} tasks, {len(data['reference']['models'])} reference models)")
