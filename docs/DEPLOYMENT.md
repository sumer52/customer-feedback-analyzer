# Deployment

Two deployables share one inference package: the Streamlit dashboard and the FastAPI service.

## 1. Streamlit Community Cloud (dashboard)

1. Push the repository to GitHub; keep `models/` committed (the app loads artifacts from disk).
2. share.streamlit.io → **New app** → repository → branch `main` → main file `app.py`.
3. Wait for the build: TensorFlow 2.22.0 is a large wheel, so the first deploy takes several minutes.
4. Add secrets in the Cloud UI, never in the repository.

Known limits on Community Cloud:

- ~1 GB RAM; the app loads one 4.5 MB Keras model and caches it, which fits, but 1,000-row batches are
  near the comfortable limit.
- **Ephemeral filesystem:** `data/tickets.db` does not survive a restart. Use the container deployment
  with a mounted volume or PostgreSQL if tickets must persist.

## 2. API container

```bash
docker build -t customer-intelligence-api .
docker run -p 8000:8000 \
  -e API_KEY=change-me \
  -e DATABASE_URL="sqlite:////app/data/tickets.db" \
  -v "$PWD/data:/app/data" \
  customer-intelligence-api
```

Without Docker:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Use **one worker per container**: each worker loads TensorFlow (~300 MB RSS). Scale horizontally.

## 3. PostgreSQL

```bash
export DATABASE_URL="postgresql+psycopg://user:password@host:5432/feedback"
alembic upgrade head
```

The default remains SQLite at `data/tickets.db`. Alembic migrations live in `migrations/`; the initial
revision creates `tickets`, `ticket_events` and `reviews`. Grant the runtime role SELECT/INSERT/UPDATE
on those tables only — no DDL at runtime.

## 4. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `API_KEY` | unset | When set, all data routes require `X-API-Key`; `/health`, `/ready` stay open |
| `DATABASE_URL` | `sqlite:///data/tickets.db` | SQLAlchemy URL (PostgreSQL supported) |
| `FEEDBACK_REVIEW_THRESHOLD` | measured 0.410 | Overrides the review cut |
| `FEEDBACK_MODEL_DIR` | `models` | Artifact directory |
| `FEEDBACK_CONFIG_DIR` | `configs` | Policy/app config directory |
| `ALLOWED_ORIGINS` | unset | Comma-separated CORS allowlist; unset disables CORS |
| `LOG_LEVEL` | `INFO` | API log level |

Never commit `.env`.

## 5. Health and monitoring

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness: process up, model list, review threshold |
| `GET /ready` | readiness: artifacts loaded **and** a database query succeeds |
| `GET /api/v1/metrics` | requests, error rate, p50/p95 latency, prediction mix, review rate, mean confidence/margin |

The Dockerfile health check uses `/health` with a 90-second start period (TensorFlow import).
`/api/v1/metrics` is per worker and resets on restart; aggregate externally. It contains no feedback
text and no headers.

## 6. Limits and security

- Batch limit 200 records per request; text limit 5,000 characters; ticket list limit 200.
- Validation errors never echo submitted text; logs never contain the body.
- Add real authentication (OIDC/JWT) in front of `X-API-Key` before exposing the service publicly.
- Restrict CORS explicitly; never `*`.
- Tickets and reviews contain customer wording: enable encryption at rest, retention policy, access
  control and audit logging at the database layer.

## 7. Post-deploy verification

```bash
curl -s localhost:8000/health
curl -s localhost:8000/ready
curl -s -X POST localhost:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"My order arrived damaged."}'
```

Then open the dashboard, check each page renders and `/api/v1/metrics` increments. HTTP 200 alone does
not prove sane predictions; compare one against the recorded evaluation report.

## 8. Hosting limitations verified for this project

- Streamlit Community Cloud is free but ephemeral and has no GPU.
- Vercel Functions are request-scoped with a 300 s cap and no Streamlit preset; the TensorFlow bundle
  (~1 GB) exceeds its 500 MB Python limit — not used.
- No CUDA device was available, which is why transformer fine-tuning is not part of this deployment.
