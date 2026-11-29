#!/usr/bin/env python3
"""Regenerate benchmarks/deepswe_subset.json (the DeepSWE-BAR-6 task list + reference scores).

    python benchmarks/tools/build_deepswe_subset.py <deep-swe checkout> <pass_rates.json>

Reference data is the official Datacurve trial data. Each task page
(https://deepswe.datacurve.ai/data/v1.1/tasks/<id>) is server-rendered HTML
listing every model config with its pass/fail/error trials. If
<pass_rates.json> does not exist it is scraped from the site (all tasks in the
checkout, needed for the full-set scores) and saved there for reuse:
{task: {model_config: [passed, trials]}}.

The task list is FROZEN (chosen by SELECTION_RULE using other models' results
only). Re-running this script refreshes metadata and reference scores; it never
re-picks tasks. The old DeepSWE-10 list lives on in deepswe10_subset.json for
historical runs only.
"""
import concurrent.futures as cf
import json
import re
import statistics
import subprocess
import sys
import tomllib
import urllib.request
from pathlib import Path

DEEPSWE_COMMIT = "0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea"
SITE = "https://deepswe.datacurve.ai/data/v1.1/tasks/"
FETCHED = "2026-11-29"

# (task id, role). Roles: canary = the model's one historical failure;
# anchor = easy (frontier top-5 avg 1.00) to catch harness drift; hard = the bar.
TASKS = [
    ("awilix-async-container-initialization", "canary"),
    ("tomlkit-toml-table-converters", "anchor"),
    ("kcp-go-multiplexed-kcp-streams", "anchor"),
    ("vulture-persistent-analysis-cache", "anchor"),
    ("termenv-preserve-ansi-resets", "hard"),
    ("obsidian-linter-auto-table-of-contents", "hard"),
]

SELECTION_RULE = (
    "Frozen 2026-11-29 from official Datacurve trial data only (never our own): 3 easy "
    "anchors (top-5 avg 1.00, spread of languages), the model's one historical failure as "
    "canary, and the 2 hardest official tasks with non-trivial top-5 rates. One task per "
    "project. Ceiling test: do not swap after seeing our results."
)

# Model-config name prefixes counted as open-weight in open_model_solve_rate.
OPEN_PREFIXES = ("deepseek", "glm", "kimi", "qwen", "grok")

_ITEM_RE = re.compile(r'<span class="text-sm font-medium truncate">([^<]+)</span>'
                      r'<div class="flex flex-wrap[^>]*>(.*?)</div>', re.S)


def scrape_task(task: str) -> dict:
    """{model_config: [passed, trials]} from one official task page."""
    req = urllib.request.Request(SITE + task, headers={"User-Agent": "deepswe-subset-builder"})
    with urllib.request.urlopen(req, timeout=60) as r:
        html = r.read().decode("utf-8", "replace")
    out = {}
    for name, block in _ITEM_RE.findall(html):
        p, f, e = block.count(">pass<"), block.count(">fail<"), block.count(">error<")
        if p + f + e:
            out[name.strip()] = [p, p + f + e]
    return out


def scrape_all(tasks):
    res = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for task, models in zip(tasks, ex.map(scrape_task, tasks)):
            if not models:
                sys.exit(f"{task}: no model rows found (page layout changed?)")
            res[task] = models
            print(f"  {task}: {len(models)} model configs", file=sys.stderr)
    return res


def _rate(pn) -> float:
    return pn[0] / pn[1]


def main(checkout: Path, rates_path: Path) -> dict:
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != DEEPSWE_COMMIT:
        sys.exit(f"checkout is at {head or '?'}, expected {DEEPSWE_COMMIT}")

    if rates_path.exists():
        rates = json.loads(rates_path.read_text())
    else:
        all_tasks = sorted(p.parent.name for p in (checkout / "tasks").glob("*/task.toml"))
        rates = scrape_all(all_tasks)
        rates_path.write_text(json.dumps(rates, indent=1))

    tasks = []
    for tid, role in TASKS:
        meta = tomllib.loads((checkout / "tasks" / tid / "task.toml").read_text())
        md = meta["metadata"]
        per = rates[tid]
        best5 = sorted((_rate(v) for v in per.values()), reverse=True)[:5]
        open_rates = [_rate(v) for k, v in per.items() if k.startswith(OPEN_PREFIXES)]
        tasks.append({
            "id": tid,
            "role": role,
            "title": md.get("display_title", ""),
            "language": md["language"],
            "repository": md["repository_url"].removeprefix("https://github.com/").removesuffix(".git"),
            "docker_image": meta["environment"]["docker_image"],
            "community_solve_rate": round(100 * statistics.mean(_rate(v) for v in per.values()), 1),
            "top5_model_avg": round(statistics.mean(best5), 2),
            "open_model_solve_rate": round(100 * statistics.mean(open_rates), 1) if open_rates else None,
        })

    ids = [t for t, _ in TASKS]
    models = sorted({m for per in rates.values() for m in per})
    reference = []
    for m in models:
        full = [_rate(rates[t][m]) for t in rates if m in rates[t]]
        sub = [_rate(rates[t][m]) for t in ids if m in rates[t]]
        if len(sub) == len(ids):
            reference.append({"model": m, "open": m.startswith(OPEN_PREFIXES),
                              "subset_pct": round(100 * statistics.mean(sub), 1),
                              "full_pct": round(100 * statistics.mean(full), 1)})
    reference.sort(key=lambda r: -r["full_pct"])
    top5 = statistics.mean(t["top5_model_avg"] for t in tasks)
    best = max(reference, key=lambda r: r["subset_pct"])

    return {
        "name": "DeepSWE-BAR-6",
        "key": "deepswe_bar6",
        "run_prefix": "bar6",
        "deepswe_repo": "https://github.com/datacurve-ai/deep-swe",
        "deepswe_commit": DEEPSWE_COMMIT,
        "selection_rule": SELECTION_RULE,
        "tasks": tasks,
        "reference": {
            "source": "https://deepswe.datacurve.ai/",
            "note": (f"Official Datacurve trial data, {len(models)} model configs, ~4 trials each, "
                     f"fetched {FETCHED}. The subset is harder than the corpus average by design "
                     f"(mean of each task's 5 best configs: {top5:.2f}; best single config: "
                     f"{best['model']} {best['subset_pct']:.0f}%)."),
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
