# Testing

## Commands

```bash
pip install -r requirements-dev.txt
python -m pytest            # full suite
ruff check src api app.py app_pages ui tests
DATABASE_URL="sqlite:///ci_migrations.db" alembic upgrade head   # migration smoke test
```

Tests use an isolated SQLite database at `.pytest_cache/api_test.db` (set in `tests/conftest.py`), so
the developer's `data/tickets.db` is never touched.

## What is covered

| Suite | Covers |
|---|---|
| `test_split.py` | Near-duplicate clustering, deterministic split, zero cross-split pairs ≥ 0.90 |
| `test_metrics.py` | Hand-checked accuracy/macro F1, ECE, coverage, threshold quantile, deterministic cluster-bootstrap intervals that widen when groups are few |
| `test_ceiling.py` | Hand-checked oracle and dummy baselines, entropy, masks |
| `test_validation.py` | Schema, nulls, duplicate IDs, labels, categories, ranges, hashed conflicts |
| `test_policy.py` | Probability, margin, high-priority risk and missing-context review rules |
| `test_explainability.py` | Contributions match the prediction, sign correctness, no raw prefixes |
| `test_inference.py` | Contract keys, determinism, CSV mapping/aliases, routing, explanations |
| `test_external.py` | External label rules (Critical → High, unmapped ticket types excluded), rating heuristic boundaries, PII drop list, missing dataset → `None`, conflicting labels counted, report handles a not-downloaded dataset |
| `test_contract.py` | `PREDICTED`/`REVIEW_REQUIRED` status, blank and punctuation-only input, emoji and multilingual text, long text, batch status column, missing artifacts → `ModelUnavailable` → API 503 |
| `test_tickets.py` | Create/read, lifecycle transitions, invalid transition, reviews, filters, pagination |
| `test_api.py` | v1 + legacy routes, probabilities, validation without echo, batch limits, auth, 404/409, review separation |
| `test_smoke.py` | Artifacts load, reports parse, v2 split invariant |

## What is not covered

- **Browser interaction:** the Streamlit pages are verified by loading each page and checking for
  exceptions, not by automated clicking. Streamlit's textarea state cannot be committed by the
  automation used here, so form submission is exercised through `src.inference` and the API instead.
- **PostgreSQL:** the SQLAlchemy layer is tested on SQLite. PostgreSQL is supported by URL and by the
  Alembic migration, but was not reachable from the development machine.
- **Load/performance:** latency is measured per record in the benchmark; no concurrency or soak test.
- **Transformer candidates:** not run (no torch), therefore not tested.

## CI

`.github/workflows/ci.yml` runs Ruff, the full pytest suite, and an Alembic upgrade against a fresh
SQLite database on every push and pull request. The workflow is CPU-only.
