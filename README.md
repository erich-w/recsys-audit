# recsys-audit

Audit a sequential recommender's offline evaluation for data leakage, sampled metrics, weak
baselines, misreported numbers and seed noise, and get a PASS / WARN / FAIL report.

[![PyPI](https://img.shields.io/pypi/v/recsys-audit)](https://pypi.org/project/recsys-audit/)
[![CI](https://github.com/erich-w/recsys-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/erich-w/recsys-audit/actions/workflows/ci.yml)
![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24787111.svg)](https://doi.org/10.5281/zenodo.24787111)

![recsys-audit demo output](docs/demo.svg)

Offline recommender results are often inflated or incomparable because of evaluation mistakes,
not model quality. `recsys-audit` checks for the most common mistakes, using files you already
have: the interactions with their train/valid/test split, and your model's top-N predictions.
It does not train anything.

## Quickstart

```bash
pip install recsys-audit                                   # or: uv tool install recsys-audit
recsys-audit demo                                          # synthetic data with injected flaws; writes recsys-audit-demo.md
recsys-audit demo --save-data demo_data                    # also write the input files to look at
recsys-audit run --interactions data/interactions.csv --predictions "runs/seed_*.jsonl" --report audit.md
```

A full run, with a comparison model, the numbers your paper claims, and CI-friendly exit codes:

```bash
recsys-audit run \
  --interactions data/interactions.csv \
  --predictions "runs/model_seed*.jsonl" \
  --baseline-predictions "runs/sasrec_seed*.jsonl" \
  --reported reported.json \
  --k 10 --k 20 \
  --report audit.md --json audit.json \
  --strict
```

`recsys-audit checks` lists the checks. `recsys-audit run --help` lists every option.

## Input formats

### Interactions: `interactions.csv`

| column | type | notes |
|---|---|---|
| `user_id` | string or int | read verbatim as text (`007` stays `007`) |
| `item_id` | string or int | read verbatim as text |
| `timestamp` | int unix seconds, or ISO 8601 | naive ISO times are read as UTC |
| `split` | `train` / `valid` / `test` | case-insensitive; omit when using separate files |

Separate files work too: `--train train.csv --valid valid.csv --test test.csv` (valid is
optional), each with the first three columns. Every test interaction of a user is a relevant
item for that user. With leave-one-out splits that is exactly one target.

### Predictions: one JSONL file per run

One line per test user, best item first; list at least max K items:

```json
{"user_id": "u1", "ranked_items": ["i9", "i3", "i7"]}
{"user_id": "u2", "ranked_items": ["i2", "i9", "i4"], "candidates": ["i2", "i9", "i4", "i8"]}
```

- `candidates` (optional, on every line or none) means the model only ranked that sampled
  candidate set. This triggers the sampled-metrics check.
- Pass several seeds as a quoted glob: `--predictions "runs/model_seed*.jsonl"`.
- `--baseline-predictions` is a comparison model, used by the significance test.
- `--full-predictions` is full-ranking runs of the same model, used when `--predictions` are
  sampled to compare model orderings under both protocols.

### Reported numbers (optional): `reported.json`

```json
{"NDCG@10": 0.412, "HR@10": 0.655, "MRR@20": 0.301}
```

The values your paper or log claims. They are compared with the mean over the given runs.

Bad input fails with exit code 2 and a message naming the file, line and column, for example
`runs/seed_1.jsonl, line 7, column 'ranked_items': expected unique item ids, got duplicates ['i3']`.

## Checks

| Code | ID | What it detects | FAIL when | Reference |
|---|---|---|---|---|
| C1 | `temporal_leakage` | Test interactions older than training or validation interactions of **any** user (common with leave-last-one-out), and per-user ordering violations | > 50% of test interactions have later training data (WARN > 5%, also for later validation data), or any user's test item precedes their own training or validation data | Ji et al., TOIS 2023 [[1]](#references) |
| C2 | `sampled_metrics` | Metrics computed on sampled candidate sets; compares with a random ranker on the same candidates and, with `--full-predictions`, the model ordering under sampled vs full ranking (Kendall τ) | candidate sets smaller than 100 (WARN for any sampling) | Krichene & Rendle, KDD 2020 [[2]](#references) |
| C3 | `test_composition` | Cold items, cold users, short histories, rows duplicated across splits, and repeat targets made unreachable by silent seen-item filtering | any (user, item, timestamp) row appears in two splits (other findings WARN) | Sun et al., RecSys 2020 [[3]](#references) |
| C4 | `metric_recomputation` | Reported numbers that differ from a reference recomputation of HR/NDCG/MRR@K; best-seed reporting; test users without predictions | a reported value differs by more than 0.005 (WARN if it matches only one seed) | Sun et al., RecSys 2020 [[3]](#references) |
| C5 | `baseline_sanity` | Models that do not clearly beat MostPop / RecentPop on the same users, with the same candidates and seen-item filtering | the model does not beat MostPop (WARN if by less than 5%, or if RecentPop matches it) | Ferrari Dacrema et al., RecSys 2019 [[4]](#references) |
| C6 | `seed_variance` | Single-seed results, improvements smaller than seed-to-seed std, and non-significant improvements (paired Wilcoxon on per-user metrics, rank-biserial effect size, Holm–Bonferroni across metrics and K) | seed std is larger than the gap to the comparison model (WARN for one run or p > 0.05) | Sun et al., RecSys 2020 [[3]](#references) |

Checks that need predictions report SKIP when none are given. Verdicts that compare models use
the primary metric (NDCG by default) at every K.

### Metric definitions

Ranks are 1-indexed, relevance is binary, and metrics are averaged over test users that have
predictions. Users without predictions are counted and reported, never silently dropped.

- **HR@K**: 1 if any relevant item is in the top K.
- **NDCG@K**: DCG/IDCG with gain 1/log2(rank + 1). With one target it is 1/log2(rank + 1), or 0
  outside the top K.
- **MRR@K**: 1/rank of the first relevant item if rank ≤ K, else 0.

## Configuration

Every threshold has a default and can be changed. Change one value at a
time with `--set leak_warn=0.1`, or put settings in a TOML file passed with `--config`. A
top-level table, a `[recsys-audit]` table and `[tool.recsys-audit]` in `pyproject.toml` all work:

```toml
[tool.recsys-audit]
ks = [10, 20]
primary_metric = "NDCG"   # HR, NDCG or MRR
leak_warn = 0.05          # C1
leak_fail = 0.50
min_candidates = 100      # C2
cold_item_warn = 0.05     # C3
cold_user_warn = 0.05
repeat_target_warn = 0.05
min_history = 3
short_history_warn = 0.10
metric_tol = 0.005        # C4
recent_window = 0.10      # C5: final share of the training timeline used by RecentPop
baseline_margin = 0.05
alpha = 0.05              # C6
```

## Python API

```python
from recsys_audit import AuditConfig, audit, load_interactions, load_predictions
from recsys_audit.report import to_markdown

interactions = load_interactions("data/interactions.csv")
predictions = load_predictions("runs/model_seed*.jsonl", baseline="runs/sasrec_seed*.jsonl",
                               reported="reported.json")
report = audit(interactions, predictions, AuditConfig(ks=(10, 20)))

print(report.status)                          # "PASS" / "WARN" / "FAIL"
for result in report.results:
    print(result.check_id, result.status, result.summary)
open("audit.md", "w", encoding="utf-8").write(to_markdown(report))
```

`interactions_from_frame(df)` builds interactions from a pandas DataFrame.
`make_dataset(n_users, n_items, seed, inject={...})` generates synthetic data with any of the
flaws `global_leakage`, `user_order_violation`, `split_overlap`, `cold_items`,
`sampled_candidates`, `weak_model`, `wrong_reported_metric` and `single_seed`.

## Using it in CI

`--strict` makes `run` (and `demo`) exit with code 1 when any check FAILs. Exit code 2 means
invalid input.

```yaml
- run: pip install recsys-audit
- run: recsys-audit run --interactions data/interactions.csv --predictions "runs/*.jsonl" --strict --report audit.md
```

## Example: MovieLens-1M

[`examples/movielens_1m.py`](examples/movielens_1m.py) downloads MovieLens-1M and audits two
splits of it: the common leave-last-one-out split and a global timestamp cutoff. MovieLens
users were active at very different times, so leave-last-one-out puts most test items before
other users' training data and fails C1. The global cutoff passes C1 but creates cold users,
which C3 reports. The example audits only the splits and trains no model.

```bash
uv run python examples/movielens_1m.py   # writes movielens_audit/*.md
```

## Limitations

- **Accuracy metrics only.** HR, NDCG and MRR with binary relevance. Diversity, novelty,
  coverage and fairness are out of scope.
- **Detection, not proof.** A PASS means these specific pitfalls were not found, not that the
  evaluation is sound. C1 measures how much future data is in training, not how much it moves
  your scores.
- **"Seen" means train + valid.** Seen-item filtering (C3, C5) treats a user's train and valid
  interactions as their history at test time.
- **Untuned baselines.** MostPop and RecentPop are simple reference points. Beating them is
  necessary, not sufficient (tuned kNN or matrix-factorisation baselines are often stronger).
- **Coarse ordering check.** C2's sampled-vs-full comparison uses three models: yours, MostPop
  and RecentPop.
- **Few seeds, rough intervals.** Bootstrap intervals over 2–5 seeds only show the spread. The
  paired test averages each user's metric over seeds before comparing the two models.
- **In memory.** Everything is loaded with pandas, and per-user metrics run in Python loops. Data
  around MovieLens-1M size is fast; tens of millions of interactions will be slow.

Future work: beyond-accuracy metrics, more baselines (ItemKNN, BPR), and corrected sampled
metrics as proposed by Krichene & Rendle.

## Development

```bash
uv sync --all-extras
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run python scripts/make_demo_svg.py   # regenerate docs/demo.svg
uvx pre-commit install                   # optional: ruff + mypy on commit, pytest on push
```

All tests use synthetic data, so they need no network access. For every check, clean data must
PASS and data with the corresponding injected flaw must WARN or FAIL.

## References

1. Yitong Ji, Aixin Sun, Jie Zhang, Chenliang Li. *A Critical Study on Data Leakage in
   Recommender System Offline Evaluation.* ACM Transactions on Information Systems 41(3), 2023.
   [doi:10.1145/3569930](https://doi.org/10.1145/3569930)
2. Walid Krichene, Steffen Rendle. *On Sampled Metrics for Item Recommendation.* KDD 2020.
   [doi:10.1145/3394486.3403226](https://doi.org/10.1145/3394486.3403226)
3. Zhu Sun, Di Yu, Hui Fang, Jie Yang, Xinghua Qu, Jie Zhang, Cong Geng. *Are We Evaluating
   Rigorously? Benchmarking Recommendation for Reproducible Evaluation and Fair Comparison.*
   RecSys 2020. [doi:10.1145/3383313.3412489](https://doi.org/10.1145/3383313.3412489)
4. Maurizio Ferrari Dacrema, Paolo Cremonesi, Dietmar Jannach. *Are We Really Making Much
   Progress? A Worrying Analysis of Recent Neural Recommendation Approaches.* RecSys 2019.
   [doi:10.1145/3298689.3347058](https://doi.org/10.1145/3298689.3347058)

## Citation

If `recsys-audit` helps your work, please cite it (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{recsys_audit,
  author = {Erich},
  title  = {recsys-audit: Auditing Sequential Recommender Evaluation Setups},
  year   = {2026},
  url    = {https://github.com/erich-w/recsys-audit},
  doi    = {10.5281/zenodo.24787111},
  version = {0.1.1}
}
```

Please also cite the papers behind the checks you rely on.

## How it was built

Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer, working
from a written specification, with tests, strict type checks and CI as the bar for every
change. Commits written with Claude carry a `Co-Authored-By: Claude` trailer.

## License

[MIT](LICENSE)
