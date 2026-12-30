# Customer Feedback Analyzer — Customer Intelligence Platform

An uncertainty-aware NLP and customer intelligence application for sentiment, complaint categorization, priority assessment and ticket review.

[Hosted Streamlit dashboard](https://customer-feedback-analyzergit-ehxftfxrzsa8zzntez6thx.streamlit.app/) · [Project case study](https://sumer-ai-engineering-lab.vercel.app/projects/feedback/) · [Developer portfolio](https://sumer-ai-engineering-lab.vercel.app/)

## Project snapshot

| Area | Overview |
| --- | --- |
| **Engineering focus** | Text pipelines, leakage-aware evaluation, label-noise analysis, probability estimates, human review, dashboard and REST API. |
| **Technology stack** | Python, scikit-learn, TensorFlow/Keras (ANN experiment), FastAPI, Streamlit, pandas, SQLAlchemy. |
| **Current scope** | Educational NLP application with documented dataset and grouped-evaluation limitations. Priority outputs need human review. |

**Explore the repository:** [Training/inference code](src/) · [API](api/) · [Tests](tests/) · [Evaluation reports](reports/)

> Documentation and source manifest review only. Existing deployment links are references; no production promotion is implied.

> [!WARNING]
> **Current CI caveat:** The [30 December 2026 GitHub Actions run](https://github.com/sumer52/customer-feedback-analyzer/actions/runs/52708300692) reported 55 passed, 11 failed and 13 errors. The model-artifact loading path raised a TensorFlow-related `_tf_api_names` `AttributeError`. Current clean-CI inference is therefore not verified; the saved results below are historical.


Turn customer feedback into sentiment, complaint category and priority — with **probability
distributions**, **human-review flags**, **linear explanations**, a **rule-based routing suggestion**, a
**ticket workflow** and an **API** — on top of the supplied 30,000-row dataset.

The defining result of this build is honesty about what the data supports: sentiment and complaint
type are template-determined, and priority is label-noise limited (97.2% of texts carry more than one
priority label). The platform therefore ships an uncertainty-first workflow rather than promising
accuracy it cannot deliver.

---

## What you get

**Seven-page dark dashboard** (`streamlit run app.py`)

| Page | Contents |
|---|---|
| Overview | Dataset composition, label conflicts, live ticket queue, model status |
| Single feedback | Predictions, probabilities, margin, review reasons, explanations, routing, ticket + review |
| Bulk CSV | Explicit column mapping, row-level validation, progress, filters, export, ticket creation |
| Tickets | Search/filter, lifecycle transitions, review corrections, lifecycle history |
| Analytics | Filtered distributions, cross-tabs, exportable summaries |
| Model performance | v1 vs v2 metrics, per-class tables, confusion matrices, review trade-offs, ablations, probe |
| Settings | Model registry, review policy, export preferences, runtime info |

**FastAPI service** (`uvicorn api.main:app`): `GET /health`, `GET /ready`, `GET /api/v1/models`,
`POST /api/v1/predict`, `POST /api/v1/predict/batch`, full ticket CRUD + `POST /tickets/{id}/review`,
`GET /api/v1/metrics`, generated OpenAPI docs at `/docs`.

**Engineering**: shared `src/inference` layer, SQLAlchemy persistence (SQLite default, PostgreSQL via
`DATABASE_URL`), Alembic migrations, pytest suite, Ruff, GitHub Actions, Dockerfile, privacy-safe logs.

---

## Measured results

### Evaluation split

| | v1 (original) | v2 (this build) |
|---|---|---|
| Grouping | exact `feedback_text` | char-TFIDF cosine ≥ 0.90 clusters |
| Clusters | 2,154 texts | 390 |
| Train / test rows | 24,259 / 5,741 | 23,978 / 6,022 |
| Test texts with a train neighbour ≥ 0.90 | 86.1% | **0%** |
| Test texts with a train neighbour ≥ 0.80 | 99.5% | 88.4% (median 0.834) |

Raising the cluster threshold removes near-twins but **not** paraphrase families, so the holdout still
rewards template recall. The out-of-template probe is the honest signal.

### Model scores on the v2 holdout

| Model | Accuracy | Macro F1 | ECE |
|---|---:|---:|---:|
| Sentiment | 1.000 | 1.000 | 0.007 |
| Complaint type | 1.000 | 1.000 | 0.033 |
| Priority — text only | 0.492 | 0.477 | 0.008 |
| Priority — context | 0.492 | 0.475 | 0.011 |
| Priority — Keras ANN | 0.480 | 0.442 | 0.003 |

95% intervals come from a cluster bootstrap (1,000 resamples over the 70 test clusters): priority
text-only 0.477 [0.457, 0.490], context 0.475 [0.457, 0.489], ANN 0.442 [0.417, 0.461]. Sentiment
and complaint report [1.000, 1.000] because no holdout error occurred in those clusters; that is not
a claim of zero error on new wording. The probe is that check.

### Priority ceiling

| Reference | Accuracy | Macro F1 |
|---|---:|---:|
| Stratified dummy | 0.333 | 0.333 |
| Most-frequent dummy | 0.327 | 0.164 |
| **Oracle (majority per text)** | **0.532** | **0.529** |
| Best shipped priority model | 0.492 | 0.477 |

~90% of achievable macro F1 is already recovered; the rest is label noise. High-priority recall is
0.672 for the text ablation and 0.675 for the combined model — reported because missing a High
priority matters more than overall accuracy.

### Candidates (trained on v2 train rows only)

| Task | Candidate | Macro F1 | Latency ms/row | Size KB |
|---|---|---:|---:|---:|
| Sentiment | word LogReg | 1.000 | 0.19 | 34 |
| Sentiment | word+char LogReg | 1.000 | 1.05 | 91 |
| Sentiment | word LinearSVC | 1.000 | 0.17 | 34 |
| Complaint | word LogReg | 1.000 | 0.14 | 61 |
| Complaint | word+char LogReg | 1.000 | 0.63 | 173 |
| Complaint | word LinearSVC | 1.000 | 0.11 | 62 |

The holdout cannot separate them, so cost decides. LinearSVC is fastest but has no probabilities, so it
cannot drive the review policy. **No candidate was promoted**; shipped artifacts remain the baseline.

Priority ablation (v2 holdout): text-only 0.457 macro F1, context-only 0.336, combined 0.461. Retraining
the same combined recipe on v2 gives 0.461 versus 0.475 for the shipped artifact replayed on v2 — the
small gap is the v1 training rows the shipped artifact already saw, which is why both numbers are
published.

### Out-of-template probe (16 author-written sentences)

| Model | Sentiment | Complaint |
|---|---:|---:|
| Shipped | 0.500 | 0.750 |
| word LogReg | 0.500 | 0.875 |
| word+char LogReg | 0.438 | 0.875 |

Sentiment at 50% on three classes is near chance. This is the most important limitation in the project,
and it is shown in the app rather than hidden.

### External domain check (Kaggle)

Shipped models replayed on three public datasets, one row per unique text, no retraining:

| Task | Texts | Accuracy | Macro F1 [95% CI] |
|---|---:|---:|---|
| Sentiment — Flipkart reviews | 10,187 | 0.457 | 0.354 [0.345, 0.363] |
| Sentiment — clothing reviews (rating heuristic) | 20,000 | 0.236 | 0.217 [0.211, 0.223] |
| Complaint type — support tickets (synthetic) | 5,045 | 0.183 | 0.080 [0.076, 0.085] |
| Priority — support tickets (synthetic) | 8,247 | 0.316 | 0.310 [0.300, 0.321] |

Sentiment falls to 0.22–0.35 macro F1 on real review wording. Complaint type is close to useless
on the ticket text. The ticket set is **synthetic**: every description keeps the generator
placeholders such as `{product_purchased}`, so those two rows are a template test, not a real-world
test. Dataset sources, licences, provenance and label rules: `docs/KAGGLE_DATASETS.md`.

### Review policy

Priority confidence < **0.410** (coverage-derived, 20% of the holdout), top-two margin < 0.08, or
High-priority probability ≥ 0.35 without a High prediction. The old hard-coded 0.60 flagged ~87% of
records and was unusable.

---

## Quickstart

Python 3.12–3.13, Windows 11 or Linux.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt      # pytest, ruff, httpx

streamlit run app.py                     # http://127.0.0.1:8501
uvicorn api.main:app --host 127.0.0.1 --port 8000   # http://127.0.0.1:8000/docs
```

Optional: `alembic upgrade head` to create the schema through migrations instead of the automatic
`create_all` on startup.

## Reproduce every number

```bash
python src/data/run_quality_report.py       # reports/data_quality.{json,md}
python src/evaluation/snapshot_baseline.py  # reports/baseline_v1.json (hashes v1 artifacts)
python src/evaluation/run_eval_v2.py        # reports/eval_v2.json + evaluation_report_v2.md
python src/benchmark/run_benchmark.py       # candidates, ablations, probe, experiments.jsonl
python src/evaluation/error_analysis.py     # reports/error_analysis.{json,md}
python src/data/external_report.py --download  # Kaggle sets + reports/external_datasets.*
python src/evaluation/run_external_eval.py  # reports/external_eval.{json,md}
python -m pytest                            # tests
```

None of these modify `models/` or the v1 reports.

## API example

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"My order arrived late and the box was damaged.","channel":"Email"}'
```

Returns labels, full probability distributions, `priority_margin`, `high_priority_probability`,
`needs_review`, `review_reasons`, `suggested_team`/`suggested_sla_hours` (rule-based), an explicit
`status` (`PREDICTED` or `REVIEW_REQUIRED`) and the model version. Blank or punctuation-only text is
rejected with 422; missing or incompatible artifacts answer 503 `model_unavailable`. Set `API_KEY`
to require `X-API-Key` on data routes.

## Free deployment

The dashboard deploys to Streamlit Community Cloud and the API to a Render free web service. Exact steps,
secrets, environment variables and the free-tier limits are in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md);
`render.yaml` is a deployment blueprint. The separately hosted Streamlit dashboard is linked above; current clean-CI inference remains unverified. This repository does not automatically deploy either service.

## Project layout

```
app.py, app_pages/, ui/        seven-page dashboard + dark theme
api/main.py                    FastAPI v1 + legacy aliases
src/inference/                 shared load/predict/explain/policy (single source of truth)
src/explainability/            linear coefficient contributions
src/recommendations/           rule-based routing and SLA
src/persistence/               SQLAlchemy models, repository, lifecycle, reviews
src/data/                      validation + quality report
src/evaluation/                clustered split, metrics, ceiling, v2 evaluation
src/benchmark/                 candidates, ablations, experiment log
migrations/                    Alembic (initial revision)
configs/                       review policy, app metadata
reports/                       v1 + v2 metrics, data quality, experiments, baseline hashes
docs/                          audit, architecture, model card, dataset card, label policy, Kaggle sources,
                               limitations, testing, deployment, implementation tracker, release checklist
tests/                         pytest suite (69 tests)
data/sample_sanitized.csv      20-row sample for the bulk-CSV page
```

## Limitations

- Priority is noise-limited; the ceiling is 0.529 macro F1. Do not claim otherwise.
- Sentiment/complaint models memorise templates (probe 0.50).
- 88.4% of held-out texts still have a ≥ 0.80 training neighbour.
- Calibration was measured only on that holdout.
- Transformer candidates were **not** run (no torch, ~3 GB free disk); recorded as `not_attempted`.
- No SHAP and no ANN attribution: explanations exist only for the linear models.
- No PII redaction, no fairness audit (no protected attributes in the data).
- `/api/v1/metrics` is per worker and resets on restart.

Full detail: `docs/LIMITATIONS.md`, `docs/MODEL_CARD.md`, `docs/DATASET_CARD.md`.

## Provenance

- v1 metrics: `reports/model_metrics.json`, hashes in `reports/baseline_v1.json`.
- v2 metrics: `reports/eval_v2.json`, `reports/evaluation_report_v2.md`.
- Data quality: `reports/data_quality.json`, `reports/data_quality.md`.
- Experiments: `reports/experiments.jsonl`, `reports/nlp_benchmark_v2.json`.
- Audit: `docs/UPGRADE_AUDIT.md`.
