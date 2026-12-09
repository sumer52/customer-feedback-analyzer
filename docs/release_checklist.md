# Release checklist

Run from the repository root before a release or a demo.

## 1. Code and environment

- [ ] `python -m venv .venv` and `pip install -r requirements.txt -r requirements-dev.txt`
- [ ] `python -m pytest -q` → all tests pass (69 at the time of writing)
- [ ] `ruff check src api app.py app_pages ui tests` → clean
- [ ] `DATABASE_URL="sqlite:///ci_migrations.db" alembic upgrade head` → creates `tickets`, `ticket_events`, `reviews`
- [ ] `streamlit run app.py` → all seven pages render without an exception
- [ ] `uvicorn api.main:app --port 8000` → `GET /health` and `GET /ready` answer 200

## 2. Data and models

- [ ] `data/customer_feedback.csv` SHA-256 equals `f65c8c128daffcef4324a9b0570e132b8eba704842ab6182b615847c1a5c692c`
- [ ] `src/inference.load_artifacts()` loads 5 artifacts (4 joblib + `.keras` when `FEEDBACK_ENABLE_ANN=1`)
- [ ] `python src/data/run_quality_report.py`, `python src/evaluation/run_eval_v2.py`,
      `python src/benchmark/run_benchmark.py`, `python src/evaluation/error_analysis.py` run without error
- [ ] Metrics in `README.md` still match `reports/eval_v2.json`

## 3. Honesty checks

- [ ] No score in the README lacks a report behind it
- [ ] Priority is still described as noise-limited (ceiling 0.529 macro F1)
- [ ] The 0.50 out-of-template sentiment result is still shown
- [ ] No claim of autonomous complaint prioritisation

## 4. Deployment (only when accounts exist)

- [ ] Streamlit secret `DATABASE_URL` points at Postgres (a SQLite path does not persist on Community Cloud)
- [ ] Render env: `DATABASE_URL` (with `postgresql+psycopg://`), `API_KEY`, `FEEDBACK_ENABLE_ANN=0`, `ALLOWED_ORIGINS`
- [ ] Public dashboard loads and one prediction returns a review decision
- [ ] Public API `/health` returns `status: ok`; `/ready` returns `ready`
- [ ] Record both URLs in `README.md` only after they answer

## 5. Rollback

- [ ] Previous image tag or commit hash noted
- [ ] Database migrations are additive; restore from the provider snapshot, do not edit migrations in place
