# Model card — Customer Intelligence Platform v2.0.0

## Overview

Three supervised text tasks over e-commerce customer feedback:

| Task | Model | Artifact |
|---|---|---|
| Sentiment (Negative / Neutral / Positive) | TF-IDF (word 1–2 grams) + Logistic Regression | `models/sentiment_pipeline.joblib` |
| Complaint type (8 classes) | TF-IDF (word 1–2 grams) + Logistic Regression | `models/complaint_type_pipeline.joblib` |
| Priority (Low / Medium / High) | TF-IDF + channel/customer-type/order context → Logistic Regression | `models/priority_context_pipeline.joblib` |
| Priority (comparison) | Text-only TF-IDF Logistic Regression | `models/priority_pipeline.joblib` |
| Priority (comparison) | Keras ANN: TextVectorization → Embedding(32) → GAP → Dense(64) → Dropout → Softmax | `models/priority_ann.keras` |

All six artifacts are the originals from commit `a35bf75`; hashes are in `reports/baseline_v1.json`.
Training code: `src/train_models.py` (v1 split, preserved unchanged).

## Intended use

- Assist human triage of English e-commerce feedback in this dataset's domain.
- Prioritise a review queue, with low-confidence records explicitly flagged.
- Not for automated refunds, escalation, account action or customer-standing decisions.
- Not validated on other languages, domains or channels.

## Evaluation

Split: cluster-grouped by character-TFIDF cosine ≥ 0.90 (390 clusters, 23,978 / 6,022 rows).
Full detail: `reports/eval_v2.json`, `reports/evaluation_report_v2.md`.

| Model | Accuracy | Macro F1 | ECE |
|---|---:|---:|---:|
| Sentiment | 1.000 | 1.000 | 0.007 |
| Complaint type | 1.000 | 1.000 | 0.033 |
| Priority (text only) | 0.492 | 0.477 | 0.008 |
| Priority (context) | 0.492 | 0.475 | 0.011 |
| Priority (ANN) | 0.480 | 0.442 | 0.003 |

Priority oracle ceiling: accuracy 0.532, macro F1 0.529.

## Out-of-template behaviour

16 author-written sentences in `data/paraphrase_probe.csv`:

| Model | Sentiment | Complaint |
|---|---:|---:|
| Shipped | 0.500 | 0.750 |
| `word_logreg` candidate | 0.500 | 0.875 |
| `word_char_logreg` candidate | 0.438 | 0.875 |

Example failures: "Great product, love it!" → Negative (0.45); "The item is completely broken." →
Positive (0.42). These reproduce on both the app and the model directly.

## Review policy

- Priority confidence < 0.410 → `needs_review = true` (20% of the v2 holdout).
- Flagged records should be read by a person; the flag is a queueing device, not a probability of error.
- Corrections are stored in tickets (`corrected_priority`) for future measurement.

## Limitations

- Priority is label-noise dominated (97.2% multi-label texts); the ceiling is 0.529 macro F1.
- Sentiment/complaint scores reflect template memorisation, not language understanding.
- Holdout residual similarity: 88.4% of test texts have a ≥ 0.80 training neighbour.
- Calibration was measured only on the template-saturated holdout.
- No transformer benchmark (no `torch`, limited disk).
- Context features are user-supplied and unvalidated; defaults are training medians.
- No PII redaction, bias audit or drift monitoring.

## Ethical and operational notes

- Feedback text is personal data; tickets must be access-controlled and retention-limited.
- Do not use priority output as the sole basis for a customer-impacting action.
- Human review is required for every flagged record and for any High-priority escalation.

## Reproduction

```bash
python src/evaluation/snapshot_baseline.py
python src/evaluation/run_eval_v2.py
python src/benchmark/run_benchmark.py
python -m pytest
```
