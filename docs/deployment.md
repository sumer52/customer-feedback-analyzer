# Deployment

## Streamlit Community Cloud (app)

1. Push the repository to GitHub (the app reads `models/` from the repo, so keep the artifacts committed).
2. On share.streamlit.io choose **New app** → repository → branch `main` → main file `app.py`.
3. Python is selected automatically; `requirements.txt` pins TensorFlow 2.22.0, which has a Linux
   cp312 wheel. The first build takes several minutes because of TensorFlow.

Notes:

- Streamlit Cloud gives roughly 1 GB of RAM; the app loads one TF model (~4.5 MB) and caches it per
  session, which is comfortably inside that budget.
- The app writes tickets to `data/tickets.db`. On Community Cloud the filesystem is ephemeral, so
  tickets do not survive a restart. Use the API/container deployment with a mounted volume if tickets
  must persist.
- Set secrets in the Cloud UI, not in the repo.

## API container

```bash
docker build -t customer-intelligence-api .
docker run -p 8000:8000 -e API_KEY=change-me -v "$PWD/data:/app/data" customer-intelligence-api
```

Without Docker:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Run a single worker per container: each worker loads TensorFlow (~300 MB RSS), so scale by adding
containers rather than workers.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `API_KEY` | unset | When set, all data endpoints require `X-API-Key`. `/health` stays open. |
| `FEEDBACK_REVIEW_THRESHOLD` | value from `reports/eval_v2.json` (0.410) | Override the priority review cut. |
| `TICKETS_DB` | `data/tickets.db` | SQLite file location. |
| `FEEDBACK_MODEL_DIR` | `models` | Model directory. |
| `LOG_LEVEL` | `INFO` | API logging level. |

## PostgreSQL

The ticket store is the only persistence. SQLite is the default because tickets are low volume and
local. If tickets must be shared across replicas, replace `src/inference/tickets.py` with a SQLAlchemy
repository against `DATABASE_URL`; nothing else in the codebase touches persistence.

## Health checks

`GET /health` returns `status: ok` only after the artifacts load (the FastAPI lifespan preloads them),
so it is a real readiness check. The Dockerfile polls it with a 90-second start period.

## Privacy and operations

- Never log request bodies; the middleware logs only id, method, path, status and duration.
- Validation errors are returned without the submitted text.
- Ticket contents are personal data: restrict access, set a retention window, and redact before export.
- Monitor: prediction distribution drift, review-flag rate, ticket correction rate, 4xx/5xx rate.
- Re-derive the review threshold on fresh production data; the current value comes from the v2
  evaluation split.
