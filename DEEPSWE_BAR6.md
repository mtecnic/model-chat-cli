# DeepSWE-BAR-6 — benchmark revision plan (2026-11-29)

Status: **applied 2026-11-29.** Old list kept as `benchmarks/deepswe10_subset.json`.
Corrections found while applying:
- "Top-5 avg" is the mean of each task's 5 best configs, not any one model's
  score. The best *single* config on BAR-6 is kimi-k3 [max] at 58% (median 37.5%),
  so the 0.81 figure and the "a good local model scores ~5/6" line below overstate
  the bar; the reference note in the subset JSON says this.
- "Open models" = configs prefixed deepseek/glm/kimi/qwen/grok (14 configs);
  kcp-go comes out 78.0 (vs 78.2 below) with an unweighted mean.
- The `scratch/` files referenced below live in
  `~/.ramp/profiles/default/cache/scratch/d8f76fc7968045da/`, not the repo.

## Why the DeepSWE-10 no longer measures us

Run `20261128_194031` (qwen38-flash-next @ 192.168.86.39:8000): **9/10, 0 errors**.
That is a saturated measurement (95% CI 0.60–0.98), and the one "failure" was a
typecheck technicality — awilix `partial` was 0.871, p2p 162/162, all 24 f2p lost
to `TS7006` because the patch exposed an options field named `initializer` next
to a method of the same name (contextual typing dies; gold uses `init`). True
behavioral score: ~9.5/10.

Per-task difficulty audit against the **official** trial data
(`https://deepswe.datacurve.ai/data/v1.1/tasks/<id>`, 70 model configs × ~4
trials; the old subset rates came from the unofficial phly95 report):

| DeepSWE-10 task | official all-models % | top-5-model avg | verdict |
|---|---|---|---|
| happy-dom-abort-pending-body-reads | 89.8 | 1.00 | too easy — drop |
| returns-validated-error-accumulation | 86.3 | 1.00 | too easy — drop |
| sql-formatter-bigquery-pipe-formatting | 86.2 | 1.00 | too easy — drop |
| ofetch-per-origin-circuit-breaker | 82.8 | 1.00 | too easy — drop |
| ytt-jsonpath-query-api | 80.2 | 1.00 | too easy — drop |
| geo-shapeindex-serialization | 75.8 | 1.00 | too easy — drop |
| kcp-go-multiplexed-kcp-streams | 71.7 | 1.00 | keep as easy anchor |
| tomlkit-toml-table-converters | 68.6 | 1.00 | keep as easy anchor |
| vulture-persistent-analysis-cache | 31.1 | 1.00 | keep as easy anchor (open-models 42.9%) |
| awilix-async-container-initialization | 29.3 | 0.95 | **keep — our known failure** |

Six of ten were in the corpus's easiest ~20%. The selection rule targeted
25–75% community solve rate, but frontier models sit at 1.00 top-5 on most of
the set, so it cannot cap our ceiling and cannot reliably rank small deltas.

## The new suite: BAR-6

Design: 3 easy anchors (detect harness drift / API regressions) + 1 known
failure (sensitivity canary) + 2 official hard tasks (the bar itself).
Keep the one-task-per-project rule. All six already exist in the pinned
`~/.model_chat_bench/deepswe/tasks` checkout — no re-pull needed.

| role | task id | lang | official % | top-5 avg | open-models % | est. |
|---|---|---|---|---|---|---|
| canary | `awilix-async-container-initialization` | ts | 29.3 | 0.95 | 39.3 | ~22 m |
| anchor | `tomlkit-toml-table-converters` | py | 68.6 | 1.00 | 85.7 | ~19 m |
| anchor | `kcp-go-multiplexed-kcp-streams` | go | 71.7 | 1.00 | 78.2 | ~31 m |
| anchor | `vulture-persistent-analysis-cache` | py | 31.1 | 1.00 | 42.9 | ~23 m |
| **hard** | `termenv-preserve-ansi-resets` | go | **11.8** | **0.55** | 3.6 | ~21 m |
| **hard** | `obsidian-linter-auto-table-of-contents` | ts | **2.5** | **0.35** | 7.1 | ~18 m |

`termenv` and `obsidian-linter` are the corpus's #4 and #1 hardest tasks by
frontier pass rate (obsidian-linter: 0.03 across all 70 configs — the entire
leaderboard barely solves it). Est. total ≈ **2 h 05 m** wall at concurrency 2
using measured per-task rates (1411 s avg on the old set). Comfortably inside
the 6 h budget; headroom left for a 2nd model same-day or a retry slot.

### Reference points for the bar

- Frontier top-5 average on this exact set: **0.81** → a "good" local model
  scores ~5/6.
- Our current model's expected profile: anchors + canary ≈ 3–4/6; the two hard
  tasks are the differentiators. **4/6 = holding position; any hard pass =
  measurable progress; 6/6 ≈ frontier-class.**
- Alternates if the bar needs tuning: `gql-incremental-graphql-delivery`
  (top-5 0.35, corpus #2 hardest), `bandit-structured-nosec-directives`
  (0.55, 69 f2p tests), `sqlfmt-create-table-ddl-formatting` (0.75, a middle
  rung instead of a cliff).

## Program changes at that level

1. **`benchmarks/deepswe_subset.json`** → new file (keep the old one for the
   historical runs; results are keyed `deepswe10`):
   - `name`: `"DeepSWE-BAR-6"`, same `deepswe_repo`/`deepswe_commit` pin.
   - `selection_rule`: "Frozen 2026-11-29 from official Datacurve trial data
     only (never our own): 3 easy anchors (top-5 avg 1.00, spread of languages),
     the model's one historical failure as canary, and the 2 hardest official
     tasks with non-trivial top-5 rates. One task per project. Ceiling test:
     do not swap after seeing our results."
   - `tasks`: the six rows above (fields as today + `top5_model_avg`).
     `docker_image` values are in this file's appendix below and in
     `scratch/six.json`; official pass stats scraped 2026-11-29 into
     `scratch/pass_rates.json` (per-task, per-model-config p/n).
   - `reference`: switch `source` to the official site, note "70 model configs,
     ~4 trials each, fetched 2026-11-29; subset is *harder* than the corpus
     average" (inverted from the old note by design).

2. **`benchmarks/tools/build_deepswe_subset.py`**: update `TASKS` to the six;
   the official site is server-rendered HTML, so replace the phly95 table
   parser with the small regex scrape (pattern in `scratch/scrape_pass.py`:
   `<span class="text-sm font-medium truncate">NAME</span>` blocks, counting
   `>pass<`/`>fail<`/`>error<`). Keep "never re-picks tasks".

3. **Scoring — make `partial` a first-class metric.** The awilix zero proved
   binary reward hides near-perfect patches (0.871 partial → reward 0). In
   `benchmarks/deepswe.py`, `TrialState` already reads
   `verifier_result.rewards`; also pull `partial` from `reward.json`
   (`verifier/reward.json` in the trial dir has `f2p_passed/f2p_total/
   p2p_passed/p2p_total/partial`) and store it on `ItemResult`, so the UI and
   saved runs show 0.87-style credit and suite score = mean(partial), not just
   count(passed).

4. **`ui/deepswe.py` + `ui/bench.py`**: suite label comes from
   `subset["name"]` (check for hardcoded "DeepSWE-10" strings); 6 tiles instead
   of 10 is a layout no-op if the grid derives from the subset.

5. **`CLAUDE.md`** lines about `deepswe_subset.json`: BAR-6 is also FROZEN;
   record that the official site replaced phly95 as the metadata source.

6. **Run name**: `bar6-<model>`; save key `deepswe_bar6` so old `deepswe10`
   rows remain comparable in storage but never mix.

## Caveats to keep honest

- pier flag names in the scratch command below are inferred from the 11/28
  `config.json`, verify with `pier run --help` before wiring.
- The two hard tasks may score 0 with a *good* patch if they fail the same
  ts-jest/tsc typecheck gate that ate awilix (the reason item 3 matters).
- obsidian-linter (2.5%) may effectively be unsolvable at this model size —
  that is intentional (ceiling probe), but don't read its failure as
  regression; rank on the mean of the 6 partials.

```bash
# manual smoke, from the pinned checkout
cd ~/.model_chat_bench/deepswe && pier run -p tasks \
  --task awilix-async-container-initialization \
  --task tomlkit-toml-table-converters \
  --task kcp-go-multiplexed-kcp-streams \
  --task vulture-persistent-analysis-cache \
  --task termenv-preserve-ansi-resets \
  --task obsidian-linter-auto-table-of-contents \
  --agent mini-swe-agent --model hosted_vllm/qwen38-flash-next \
  --base-url http://192.168.86.39:8000/v1 --concurrency 2 \
  --job-name bar6-qwen38-flash-next
```

## Appendix — docker images for the six (for the new subset json)

| id | docker_image |
|---|---|
| awilix-async-container-initialization | `public.ecr.aws/d3j8x8q7/swe-bench-202605:kh70bg8gy4xks4eyh1s71ecmk9822p9c-v1.1` |
| tomlkit-toml-table-converters | `public.ecr.aws/d3j8x8q7/swe-bench-202605:kh7ezsk4ze1jyjta967ypwnxhh83etpm-v1.1` |
| kcp-go-multiplexed-kcp-streams | `public.ecr.aws/d3j8x8q7/swe-bench-202605:kh72w47mwm321wh9xj47vskc8d822e9t-v1.1` |
| vulture-persistent-analysis-cache | `public.ecr.aws/d3j8x8q7/swe-bench-202605:kh7992s6336c7yhv34x198jqy182zpmt-v1.1` |
| termenv-preserve-ansi-resets | `public.ecr.aws/d3j8x8q7/swe-bench-202605:kh731cskx45z0t0961464d9ezx8220nt-v1.1` |
| obsidian-linter-auto-table-of-contents | `public.ecr.aws/d3j8x8q7/swe-bench-202605:kh74j15mp1vrxx737y8b47tc8h832a37-v1.1` |
