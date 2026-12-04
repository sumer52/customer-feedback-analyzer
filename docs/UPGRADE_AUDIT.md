# Upgrade audit (Phase 0)

Repository: `sumer52/customer-feedback-analyzer` · audited at `a35bf75` with one uncommitted
`app.py` batch change. This audit was produced by inspecting and running the repository, not by
assuming features exist.

## 1. Repository map

```
data/customer_feedback.csv   30,000 × 9, no nulls, unique feedback_id
src/train_models.py          validation → grouped split → TF-IDF/LR → GroupKFold grid → context model → Keras ANN
models/                      4 joblib pipelines, priority_ann.keras, 2 JSON configs
app.py                       single-page Streamlit form
notebooks/                   3 narrative notebooks over the same code
reports/                     model_metrics.json, data_summary.json, evaluation_report.md, demo script
docs/project_brief.pdf       supplied brief
```

**Not present before this upgrade:** tests, CI, API, database, model registry, explanations,
calibration report, data-quality report, model/dataset cards, dark theme, page separation.

## 2. Verified functionality (non-destructive smoke tests)

| Check | Result |
|---|---|
| Dataset loads | 30,000 rows, 9 columns, 0 nulls, unique IDs |
| Data hash | matches `reports/data_summary.json` |
| Artifacts load | all 6 load under Python 3.13 / scikit-learn 1.9.1 / TensorFlow 2.22.0 |
| v1 metrics reproduce | `reports/model_metrics.json` values reproduce from the saved pipelines |
| App serves | `streamlit run app.py` returned HTTP 200 |

No retraining was required or performed to establish the baseline.

## 3. Findings

| # | Severity | Finding | Evidence | Impact | Fix |
|---|---|---|---|---|---|
| 1 | High | Exact-text grouping still leaks near-duplicates | `src/train_models.py` groups on `feedback_text`; measured 86.1% of held-out texts had a train neighbour > 0.90 cosine | Every v1 score was inflated | `src/evaluation/split.py` clusters char-TFIDF ≥ 0.90 |
| 2 | High | Priority is a noisy target, reported as if solvable | 2,093/2,154 texts carry >1 priority label; oracle ceiling 0.529 macro F1 | Claims of "priority prediction" overstate what is possible | Ceiling + dummies reported beside every priority metric |
| 3 | High | Sentiment/complaint models memorise templates | "Great product, love it!" → Negative 0.45; probe accuracy 50% | Perfect v1 scores are not generalisation | Paraphrase probe added; limitation documented |
| 4 | High | Review threshold unusable | Hard-coded 0.60 flagged 87% of rows | Operators cannot use the flag | Coverage-derived threshold in `configs/review_policy.json` |
| 5 | Medium | All logic inside one Streamlit script | `app.py` | API/UI duplication and drift | `src/inference`, `ui/`, `api/` separation |
| 6 | Medium | No tests or CI | empty tree | Refactors unsafe | `tests/` (60 tests) + GitHub Actions |
| 7 | Medium | No persistence or lifecycle | none | Review outcomes lost | SQLAlchemy tickets + events + reviews, Alembic |
| 8 | Medium | ANN contributes no explanation | `priority_ann.keras` | Users cannot inspect failures | Linear coefficient explanations for linear models; ANN explicitly unsupported |
| 9 | Low | `confidence` presented without context | `app.py` | Over-trust | Probabilities, margin, high-priority risk and review reasons shown |
| 10 | Low | No model/dataset cards | none | No provenance for reviewers | `docs/MODEL_CARD.md`, `docs/DATASET_CARD.md` |

## 4. Fixes and verification

Each fix is verified by a test or a generated report:

- Split leakage → `tests/test_split.py` asserts zero pairs ≥ 0.90 and deterministic output.
- Ceiling → `tests/test_ceiling.py` checks a hand-computed oracle.
- Data quality → `tests/test_validation.py`; `reports/data_quality.md`.
- Review policy → `tests/test_policy.py`.
- Explanations → `tests/test_explainability.py`.
- Persistence/lifecycle/reviews → `tests/test_tickets.py`, `tests/test_api.py`.
- API contracts → `tests/test_api.py` (validation, auth, 404, 409, pagination).

## 5. Prioritised plan (implemented in order)

1. Preserve the baseline and measure honestly (split, metrics, ceiling, quality report).
2. Benchmark candidates on the frozen split, with an experiment log.
3. Explain predictions and make uncertainty actionable.
4. Build the seven-page dashboard.
5. Add the v1 API, persistence and lifecycle.
6. Add CI, monitoring, deployment docs and cards.

Phases 2 (transformer benchmarking) is reported as **not attempted** for compute reasons rather than
simulated; everything else was executed.
