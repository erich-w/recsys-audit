# recsys-audit

Audit sequential recommender evaluation setups for common methodological pitfalls and get a
PASS / WARN / FAIL report.

> **Status: early development.** The package scaffold exists; the audit checks, reports and
> CLI commands described in [SPEC.md](SPEC.md) are not implemented yet.

## Planned checks

| ID | Detects |
|----|---------|
| C1 | Global temporal leakage between train and test |
| C2 | Inflated metrics from sampled candidate sets |
| C3 | Test-set composition issues (cold items/users, repeats, split overlap) |
| C4 | Reported metrics that don't match a reference recomputation |
| C5 | Models that don't beat simple popularity baselines |
| C6 | Single-seed results and missing significance tests |

## Development

```bash
uv sync --all-extras
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
```

## License

[MIT](LICENSE)
