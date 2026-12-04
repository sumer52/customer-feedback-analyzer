# Architecture

```mermaid
flowchart TB
    subgraph Clients
        UI[Streamlit dashboard<br/>7 pages]
        HTTP[API clients]
    end

    subgraph Presentation
        THEME[ui.theme<br/>dark theme + components]
        PAGES[app_pages/*]
    end

    subgraph Service
        API[FastAPI<br/>/api/v1/*]
        INF[src.inference.core<br/>load / analyze / explain]
        POLICY[inference.policy<br/>review rules]
        ROUTE[recommendations.routing<br/>rule-based]
        EXPL[explainability.linear<br/>coefficients]
        MON[monitoring<br/>privacy-safe metrics]
    end

    subgraph Artifacts
        ART[models/*.joblib<br/>priority_ann.keras<br/>configs]
        REP[reports/*.json]
    end

    subgraph Persistence
        REPO[persistence.repository]
        DB[(SQLite default<br/>PostgreSQL via DATABASE_URL)]
    end

    PAGES --> THEME
    PAGES --> INF
    HTTP --> API
    API --> MON
    API --> INF
    API --> REPO
    PAGES --> REPO
    INF --> POLICY
    INF --> ROUTE
    INF --> EXPL
    INF --> ART
    API --> REP
    REPO --> DB
```

## Modules

| Module | Responsibility |
|---|---|
| `src/config.py` | App metadata and JSON config loading. |
| `src/data/validation.py` | Schema/label/duplicate checks, quality report (no raw text). |
| `src/evaluation/split.py` | Char-TFIDF union-find clustering, cluster-grouped split. |
| `src/evaluation/metrics.py` | Metrics, ECE, Brier, coverage/threshold helpers. |
| `src/evaluation/ceiling.py` | Oracle majority-per-text ceiling and dummies. |
| `src/benchmark/run_benchmark.py` | Candidate models, priority ablations, experiment log. |
| `src/explainability/linear.py` | Class-specific positive/negative contributions. |
| `src/recommendations/routing.py` | Deterministic team/SLA rules (not model output). |
| `src/inference/policy.py` | Probability/margin/high-risk/missing-context review decision. |
| `src/inference/core.py` | The only place that loads models and computes predictions. |
| `src/persistence/` | SQLAlchemy models, repository, lifecycle, reviews. |
| `src/monitoring.py` | In-process request/prediction metrics without text. |
| `api/main.py` | v1 API + legacy aliases, validation, auth, metrics. |
| `ui/theme.py` | Dark theme CSS and small display helpers. |
| `app_pages/` | Seven pages; no model code. |

## Request flow (single prediction)

1. Validate input (Pydantic: ≤ 5,000 characters, bounded numbers).
2. `prepare_frame` fills absent context with training medians.
3. Four scikit-learn pipelines score sentiment, complaint type, priority and a text-only priority
   comparison; the Keras ANN adds a comparison prediction.
4. `review_decision` combines probability, top-two margin, High-priority risk and missing context.
5. `routing.route` maps category/priority to a team and SLA target (rule-based, labelled as such).
6. Optional explanation returns class-specific positive and negative coefficients.

## Database

| Table | Purpose |
|---|---|
| `tickets` | Prediction snapshot, review status, lifecycle status, correction mirror, model version. |
| `ticket_events` | Append-only lifecycle/audit trail (`created`, `transition`, `reviewed`). |
| `reviews` | Human decisions and corrections, stored separately from the model prediction. |

Lifecycle: `new → open → in_progress → resolved → closed`, with explicit allowed reopen edges.
Invalid transitions raise `InvalidTransition` and return HTTP 409.

## Trust boundaries

| Boundary | Control |
|---|---|
| HTTP → API | optional `X-API-Key`; batch ≤ 200; text ≤ 5,000 chars; CORS only when configured |
| Validation errors | handler strips `input` from Pydantic errors so text is not echoed |
| Logs | request id, method, path, status, duration only — never the body |
| Metrics | aggregate counts and latency; no text, no headers |
| Tickets/reviews | local SQLite by default, gitignored; treat as personal data |
| Artifacts | read-only at runtime; candidates live in `models/candidates/` |

## Design decisions

- **One inference package** prevents the UI and API from drifting.
- **Rule-based routing kept separate** from model output so it is never mistaken for a learned score.
- **Explanations limited to linear models**; no SHAP installed and no invented attributions.
- **SQLite default, PostgreSQL optional** keeps the capstone runnable offline while allowing a
  shared deployment.
- **Reviews never retrain automatically**; they are evidence for a future, reviewed model update.
