# Architecture

```mermaid
flowchart LR
    subgraph Clients
        UI[Streamlit app<br/>5 pages]
        HTTP[API clients]
    end

    subgraph Service
        API[FastAPI<br/>/predict /batch /model-card /tickets]
        INF[src.inference.core<br/>load_artifacts / analyze_frame]
        ROUTE[Routing + SLA rules]
    end

    subgraph Artifacts
        M1[sentiment_pipeline.joblib]
        M2[complaint_type_pipeline.joblib]
        M3[priority_pipeline.joblib]
        M4[priority_context_pipeline.joblib]
        M5[priority_ann.keras]
        CFG[classes + context defaults]
    end

    subgraph Data
        T[(SQLite tickets)]
        R[reports/*.json]
        D[data/*.csv]
    end

    UI --> INF
    HTTP --> API
    API --> INF
    INF --> ROUTE
    INF --> M1 & M2 & M3 & M4 & M5 & CFG
    UI --> T
    API --> T
    API --> R
    UI --> D
```

## Why one inference package

`src/inference/core.py` is the only place that loads artifacts or builds predictions. The Streamlit
pages and the FastAPI routes both call `analyze_frame` / `analyze_text`, so a change to thresholds,
routing or output columns cannot drift between the two surfaces.

## Request paths

1. **Single record:** `analyze_text` → `prepare_frame` (fills missing context with training medians,
   caps text at 5,000 characters) → four scikit-learn models + the Keras ANN → review flag from the
   coverage-derived threshold → routing suggestion → optional explanation (linear coefficients).
2. **Batch:** the same path over a DataFrame; the ANN is scored in 256-row chunks so memory stays flat.
3. **Tickets:** analyzed records can be persisted to SQLite. Corrections are stored alongside the model
   label (`corrected_priority`) so disagreement can be measured later.

## Trust boundaries

| Boundary | Control |
|---|---|
| Public HTTP → API | optional `X-API-Key`; 200-record batch cap; 5,000-character text cap |
| Validation errors | custom handler strips the submitted text from the response |
| Application logs | request id, path, status, duration only — never the feedback body |
| Tickets | local SQLite file, gitignored; treat contents as personal data |
| Model artifacts | read-only at runtime; new candidates go to `models/candidates/` |

## Deployment topology

The Streamlit app runs on Streamlit Community Cloud (or any host with Python). The API runs as a
container (`Dockerfile`) or under `uvicorn`. Both need the repository's `models/` directory; neither
needs a database unless tickets must persist centrally, in which case point `TICKETS_DB` at a shared
volume or move the store to PostgreSQL/external — the ticket functions are the only persistence code.
