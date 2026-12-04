# Customer Intelligence Platform

A customer-feedback triage platform built on the supplied 30,000-row dataset. It predicts
**sentiment**, **complaint type** and **priority**, flags low-confidence priority calls for human
review, suggests routing, and stores tickets — through both a Streamlit app and a FastAPI service
that share one inference layer.

The headline finding of the audit behind this version is that most of the original "perfect" scores
came from template repetition, not language understanding. This README reports the measured,
leakage-aware numbers instead.

---

## What is in the repository

| Path | Purpose |
|---|---|
| `data/customer_feedback.csv` | Supplied dataset (30,000 rows, 2,154 unique texts). |
| `data/paraphrase_probe.csv` | 16 independently written sentences used to test out-of-template behaviour. |
| `models/` | The six shipped artifacts. Untouched, hashed in `reports/baseline_v1.json`. |
| `models/candidates/` | Two candidate models trained on the v2 split. Not promoted. |
| `src/train_models.py` | Original training pipeline (v1 split). Preserved. |
| `src/evaluation/` | Near-duplicate split, metrics, noise ceiling, v2 evaluation runner, baseline snapshot. |
| `src/benchmark/` | Candidate benchmark on the v2 holdout. |
| `src/inference/` | Shared inference layer + SQLite ticket store. |
| `app.py`, `app_pages/` | Five-page Streamlit app. |
| `api/main.py` | FastAPI service. |
| `tests/` | 35 pytest tests. |
| `reports/` | v1 metrics (preserved), v2 evaluation, benchmark, baseline snapshot. |
| `docs/` | Architecture, methodology, model card, deployment. |

---

## Verified results

### Evaluation splits

| | v1 (shipped) | v2 (this version) |
|---|---|---|
| Grouping | exact `feedback_text` | character-TFIDF cosine ≥ 0.90 clusters |
| Clusters | 2,154 texts | 390 clusters from 2,154 texts |
| Train / test rows | 24,259 / 5,741 | 23,978 / 6,022 |
| Test texts with a train neighbour ≥ 0.90 | 86.1% | **0%** (by construction) |
| Test texts with a train neighbour ≥ 0.80 | 99.5% | 88.4% (median 0.834) |

Removing near-twins at 0.90 does **not** remove paraphrase families. 88% of test texts still have a
≥ 0.80 neighbour, so the holdout still rewards template memorisation. That is why the independently
written paraphrase probe matters more than the holdout score.

### Model scores on the v2 holdout

| Model | Accuracy | Macro F1 | Notes |
|---|---:|---:|---|
| Sentiment (word TF-IDF + LogReg) | 1.000 | 1.000 | Template-determined in this dataset |
| Complaint type (word TF-IDF + LogReg) | 1.000 | 1.000 | Template-determined in this dataset |
| Priority — text only | 0.492 | 0.477 | |
| Priority — text + context | 0.492 | 0.475 | Shipped "best" model |
| Priority — Keras ANN | 0.480 | 0.442 | |

### Priority has a hard ceiling

97.2% of unique texts carry more than one priority label, so no text-only model can separate them.

| Reference point | Accuracy | Macro F1 |
|---|---:|---:|
| Stratified dummy | 0.333 | 0.333 |
| Most-frequent dummy | 0.327 | 0.164 |
| **Oracle (majority label per text)** | **0.532** | **0.529** |
| Best shipped priority model | 0.492 | 0.477 |

The shipped model recovers ~90% of the achievable macro F1. The remaining gap is label noise, not
model capacity. Any claim that priority can approach 0.9 on this dataset is false.

### Out-of-template paraphrase probe (16 sentences)

| Model | Sentiment accuracy | Complaint accuracy |
|---|---:|---:|
| Shipped | 0.500 | 0.750 |
| Candidate `word_logreg` | 0.500 | 0.875 |
| Candidate `word_char_logreg` | 0.438 | 0.875 |

Sentiment at 50% on three classes is close to chance: the model is recognising template markers, not
sentiment. This is the single most important limitation in the project.

### Review threshold

Derived from coverage rather than accuracy: priority confidence < **0.410** flags 20% of the v2
holdout (the old hard-coded 0.60 flagged 87%). Accuracy among flagged records is 0.378, which is
exactly why they need a human.

---

## Setup

Python 3.12–3.13, Windows 11 or Linux.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt          # runtime pins
pip install -r requirements-dev.txt      # tests + API tooling
```

TensorFlow is pinned to 2.22.0 because `models/priority_ann.keras` was saved with Keras 3.15.1.

## Run

```bash
streamlit run app.py                                  # app on http://127.0.0.1:8501
uvicorn api.main:app --host 127.0.0.1 --port 8000     # API + docs on /docs
```

Pages: **Analyze** (single record, explanation, routing, ticket), **Batch** (paste/CSV, review flags,
export), **Analytics** (dataset structure, v1-vs-v2 scores, ceiling, probe), **Tickets** (SQLite triage),
**Model card**.

## Reproduce every number

```bash
python src/evaluation/snapshot_baseline.py    # freeze v1 artifacts + hashes
python src/evaluation/run_eval_v2.py          # clustered split, re-measure shipped models
python src/benchmark/run_benchmark.py         # candidate models + paraphrase probe
python -m pytest                              # 35 tests
```

`run_eval_v2.py` also writes `reports/evaluation_report_v2.md`. None of these commands modify
`models/` or the v1 reports.

## API

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | model list, review threshold, limits; no auth |
| POST | `/predict` | one record → labels, confidences, review flag, routing |
| POST | `/predict/batch` | ≤ 200 records |
| GET | `/model-card` | metrics read from the reports |
| POST/GET/PATCH | `/tickets` | SQLite-backed triage queue |

Set `API_KEY` to require `X-API-Key`. Validation errors never echo the submitted text. Logs record
request id, path, status and duration — never the feedback body.

## Limitations

- Priority is dominated by label noise; the ceiling is 0.529 macro F1.
- Sentiment/complaint models do not generalise beyond dataset templates (probe: 50% / 87.5%).
- The v2 holdout still has 88% of test texts within 0.80 cosine of training text.
- Confidence is a model probability; ECE is low on the holdout but the holdout is not representative.
- Transformer candidates (MiniLM, DistilBERT) were **not** evaluated: no `torch` on the target machine
  and ~3 GB free disk. `src/benchmark/run_benchmark.py` records this explicitly.
- No PII redaction. Ticket records contain raw customer text and must be handled as personal data.
- The demo is not a production triage system: add monitoring, access control, retention policy and
  human escalation before real use.

## Provenance

- v1 metrics: `reports/model_metrics.json`, `reports/evaluation_report.md`, hashes in `reports/baseline_v1.json`.
- v2 metrics: `reports/eval_v2.json`, `reports/evaluation_report_v2.md`.
- Candidate benchmark: `reports/nlp_benchmark_v2.json`.
- Methodology and threat model: `docs/methodology.md`.
