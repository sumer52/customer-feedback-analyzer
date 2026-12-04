# Deployment

Two deployables share one inference package: the Streamlit dashboard and the FastAPI service. Both fit
free tiers in December 2026, with the limits listed below. Nothing here deploys automatically.

| Deployable | Free host | Plan | RAM / CPU | Idle behaviour | Card |
|---|---|---|---|---|---|
| Dashboard | Streamlit Community Cloud | Free (public apps) | 690 MB – 2.7 GB, up to 2 cores | sleeps after 12 h without traffic | no |
| API | Render | Free web service | 512 MB / 0.1 CPU, 750 h/month | spins down after 15 min, ~1 min wake | no |

Hugging Face Docker Spaces and Koyeb are **not** free for this use case in 2026: Docker Spaces require a
paid plan to create, and Koyeb's free service now requires a card. Render is the only no-card free host
that runs a long-lived Python process here.

## 1. Streamlit Community Cloud (dashboard)

Everything the app needs at runtime is committed: `app.py`, `app_pages/`, `ui/`, `src/`, `configs/`,
`models/`, `reports/`, `data/customer_feedback.csv`, `.streamlit/config.toml`, `requirements.txt` and
`packages.txt`. Verify with `git ls-files .streamlit models data configs | head`.

1. Push this repository to GitHub (public is simplest; private works, one private app at a time).
2. Sign in at <https://share.streamlit.io> with the GitHub account that has **admin** access to the repo.
3. **Create app** → *Deploy a public app from GitHub* → repository, branch `main`, main file `app.py`.
4. Open **Advanced settings** → **Python version: 3.12** (TensorFlow 2.22.0 and scikit-learn 1.9.1 both
   publish 3.12 wheels). The version can only be changed by deleting and redeploying the app.
5. In **Secrets**, paste only the keys you need (this is `secrets.toml` content, never committed):

   ```toml
   # Optional. Without it, tickets live in data/tickets.db and reset on every restart.
   DATABASE_URL = "postgresql+psycopg://user:password@host/dbname?sslmode=require"

   # Optional. Only needed if you want to run the API with the same review cut.
   # FEEDBACK_REVIEW_THRESHOLD = "0.4097"
   ```

   `app.py` promotes these keys into environment variables, so the dashboard and API read configuration
   the same way. Do **not** set `API_KEY` here: the dashboard calls the models in-process and has no
   API to authenticate against.
6. **Deploy**. The first build installs TensorFlow (~600 MB) and takes several minutes; `packages.txt`
   installs `libgomp1`, which the slim image needs for TensorFlow.
7. Open the app URL (`https://<name>.streamlit.app`) and confirm all seven pages render:
   `/`, `/analyze`, `/batch`, `/tickets`, `/analytics`, `/model_performance`, `/settings`.

What to expect on this tier:

- **Memory**: the app loads four scikit-learn pipelines plus the 4.5 MB Keras model. It fits, but keep
  batch uploads under ~200 rows; the 1,000-row UI cap is well above the comfortable free-tier limit.
- **Ephemeral filesystem**: `data/tickets.db` is recreated empty on every restart. Set `DATABASE_URL` to
  a free PostgreSQL database if tickets and reviews must survive.
- **Sleep**: after 12 h without traffic the app sleeps and the next visitor wakes it.
- **Region and domain**: United States only; the URL is a `*.streamlit.app` subdomain (no custom domain).

## 2. Render free web service (API)

### Option A — blueprint (`render.yaml` is in the repo)

1. Push the repository to GitHub.
2. Render dashboard → **New** → **Blueprint** → select the repository → **Apply**.
   Render reads `render.yaml`: Docker runtime, plan `free`, health check `/health`,
   `FEEDBACK_ENABLE_ANN=0`.
3. When prompted for the `sync: false` variables, fill in:

   | Key | Value |
   |---|---|
   | `API_KEY` | a long random string (`python -c "import secrets;print(secrets.token_urlsafe(32))"`) |
   | `DATABASE_URL` | optional; without it SQLite lives on ephemeral disk |
   | `ALLOWED_ORIGINS` | optional; comma-separated browser origins allowed to call the API |

4. Wait for the first build (TensorFlow is installed from `requirements.txt` but never imported while
   `FEEDBACK_ENABLE_ANN=0`), then open `https://<service>.onrender.com/health`.

### Option B — manual web service

1. Render dashboard → **New** → **Web Service** → connect the repository.
2. Language **Docker**, branch `main`, Dockerfile path `./Dockerfile`, plan **Free**.
3. Health check path `/health`. Render injects `PORT`; the Dockerfile already binds `${PORT:-8000}`.
4. Add the same environment variables as above.

### Why `FEEDBACK_ENABLE_ANN=0`

Measured on this machine while preparing the deploy: **198 MB RSS without TensorFlow** versus **267 MB
right after loading it**, growing to **430 MB** after sustained prediction traffic. A 512 MB free instance
leaves almost no headroom for request bodies and pandas copies, and the TensorFlow import is also the
slowest part of a cold start. With the flag off, `src/inference/core.py` never imports TensorFlow and
loads only the four scikit-learn pipelines (ready in ~2 s instead of waiting on Keras). Consequences are
visible in the API rather than silent:

- `GET /api/v1/models` lists four models; `priority_ann` is absent from the registry.
- Predictions omit the `priority_ann` comparison column.
- Priority, sentiment, complaint type, probabilities, review policy, routing and metrics are unchanged.

Set `FEEDBACK_ENABLE_ANN=1` only on a host with at least ~1 GB of RAM.

### Render free-tier realities

- 750 instance hours per workspace per month, 5 GB bandwidth; **spins down after 15 idle minutes** and
  takes about a minute to wake.
- Filesystem is ephemeral and lost on every spin-down/redeploy. Render's own free PostgreSQL **expires
  after 30 days**; for durable tickets use an external free PostgreSQL (for example Neon or Supabase) by
  putting its connection string in `DATABASE_URL`.
- One worker only. Each worker would load its own copy of the models; horizontal scaling means more
  instances, not more workers in one process.

## 3. PostgreSQL (optional, for persistent tickets)

```bash
export DATABASE_URL="postgresql+psycopg://user:password@host:5432/feedback?sslmode=require"
alembic upgrade head        # run once, from your machine, against the hosted database
```

The API also calls `ensure_schema()` on startup: it creates missing tables and adds missing columns to a
legacy `tickets` table without dropping rows. Migrations remain the source of truth for new databases.

## 4. Local Docker (what Render builds)

```bash
docker build -t customer-intelligence-api .
docker run -p 8000:8000 \
  -e API_KEY=change-me \
  -e FEEDBACK_ENABLE_ANN=0 \
  -e DATABASE_URL="sqlite:////app/data/tickets.db" \
  -v "$PWD/data:/app/data" \
  customer-intelligence-api
```

## 5. Environment variables

| Variable | Default | Used by | Purpose |
|---|---|---|---|
| `API_KEY` | unset | API | When set, data routes require `X-API-Key`; `/health`, `/ready` stay open |
| `DATABASE_URL` | `sqlite:///data/tickets.db` | API, dashboard | SQLAlchemy URL; PostgreSQL supported |
| `FEEDBACK_ENABLE_ANN` | `1` | API, dashboard | `0`/`false`/`no`/`off` skips TensorFlow and the Keras ANN |
| `FEEDBACK_REVIEW_THRESHOLD` | measured 0.410 | API, dashboard | Overrides the review probability cut |
| `FEEDBACK_MODEL_DIR` | `models` | API, dashboard | Artifact directory |
| `FEEDBACK_CONFIG_DIR` | `configs` | API, dashboard | Policy/app config directory |
| `ALLOWED_ORIGINS` | unset | API | Comma-separated CORS allowlist; unset disables CORS |
| `LOG_LEVEL` | `INFO` | API | API log level |
| `PORT` | `8000` | API | Bind port; Render injects its own |

Never commit `.env`. On Streamlit Community Cloud put the same keys in **Secrets** (TOML); on Render use
**Environment**. The dashboard does not call the API, so `API_KEY` is not needed there.

## 6. Health and monitoring

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness: process up, model list, review threshold, version |
| `GET /ready` | readiness: artifacts loaded **and** a database query succeeds |
| `GET /api/v1/metrics` | requests, error rate, p50/p95 latency, prediction mix, review rate, confidence/margin |

Metrics are per worker and reset on restart or spin-down; aggregate externally if you need history. They
contain no feedback text and no headers.

## 7. Post-deploy verification

```bash
curl -s https://<service>.onrender.com/health      # version, models, threshold
curl -s https://<service>.onrender.com/ready
curl -s https://<service>.onrender.com/api/v1/models | head -c 400   # no priority_ann when ANN is off
curl -s -X POST https://<service>.onrender.com/api/v1/predict \
  -H 'Content-Type: application/json' -H "X-API-Key: $API_KEY" \
  -d '{"text":"My order arrived damaged."}'
```

Then open the dashboard, visit each page, and confirm **Settings** shows the expected number of loaded
artifacts (5 with the ANN, 4 without). HTTP 200 alone does not prove sane predictions; compare one
result against `reports/eval_v2.json`.

## 8. Limits and security

- Batch limit 200 records per request (API) and 1,000 rows (dashboard UI); 5,000 characters per text.
- Validation errors never echo submitted text; request logs never contain the body.
- `X-API-Key` is a shared secret, not user authentication. Put real auth (OIDC/JWT) in front before
  exposing the service to untrusted users.
- Restrict CORS explicitly; never `*`.
- Tickets and reviews contain customer wording: enable encryption at rest and a retention policy at the
  database layer.
- Free tiers are for demos and coursework, not production traffic.

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Streamlit build fails on `tensorflow==2.22.0` | Python version without a wheel | Redeploy with Python 3.12 |
| Dashboard shows "Oh no." / over resource limits | Batch too large for 2.7 GB | Reduce rows; load fewer artifacts |
| Tickets disappear | Ephemeral SQLite | Set `DATABASE_URL` to hosted PostgreSQL |
| Render service dies during boot | TensorFlow loaded in 512 MB | Set `FEEDBACK_ENABLE_ANN=0` |
| Render returns 502 on first request | Free instance spinning up | Wait ~60 s and retry |
| Secrets ignored on Streamlit Cloud | Key not pasted into **Secrets**, or read via `os.environ` only | Keys are promoted in `app.py`; re-save secrets and reboot the app |
| `/api/v1/*` returns 401 | `API_KEY` set but header missing | Send `X-API-Key` |
