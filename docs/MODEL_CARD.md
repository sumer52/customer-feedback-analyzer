# Model card — Customer Intelligence Platform v3.0.0

## Models

| Task | Model | Artifact |
|---|---|---|
| Sentiment (Negative / Neutral / Positive) | TF-IDF (word 1–2 grams) + Logistic Regression | `models/sentiment_pipeline.joblib` |
| Complaint type (8 classes) | TF-IDF + Logistic Regression | `models/complaint_type_pipeline.joblib` |
| Priority (Low / Medium / High) | TF-IDF + channel/customer-type/order context → Logistic Regression | `models/priority_context_pipeline.joblib` |
| Priority comparison | Text-only TF-IDF Logistic Regression | `models/priority_pipeline.joblib` |
| Priority comparison | Keras ANN (TextVectorization → Embedding(32) → GAP → Dense(64) → Dropout → Softmax) | `models/priority_ann.keras` |

All six are the original artifacts from `a35bf75`; hashes are in `reports/baseline_v1.json`. The
training pipeline (`src/train_models.py`) is preserved unchanged. Candidate artifacts live in
`models/candidates/` and are not used by the app or API.

## Intended use

- Assist human triage of English e-commerce feedback in this dataset's domain.
- Surface uncertainty and route low-confidence records to a person.
- **Not** for automated refunds, escalation, account action or customer-standing decisions.
- Not validated on other languages, domains or channels.

## Evaluation

Split: cluster-grouped by character-TFIDF cosine ≥ 0.90 (390 clusters; 23,978 / 6,022 rows; 0
test–train pairs at the threshold). Full detail: `reports/eval_v2.json`,
`reports/evaluation_report_v2.md`.

| Model | Accuracy | Macro F1 | ECE |
|---|---:|---:|---:|
| Sentiment | 1.000 | 1.000 | 0.007 |
| Complaint type | 1.000 | 1.000 | 0.033 |
| Priority (text only) | 0.492 | 0.477 | 0.008 |
| Priority (context) | 0.492 | 0.475 | 0.011 |
| Priority (ANN) | 0.480 | 0.442 | 0.003 |

Priority oracle ceiling: 0.532 accuracy / 0.529 macro F1. High-priority recall: 0.672 (text ablation)
and 0.675 (combined ablation) — reported because false negatives on High matter operationally.

## Out-of-template behaviour

`data/paraphrase_probe.csv` (16 author-written sentences, illustrative):

| Model | Sentiment | Complaint |
|---|---:|---:|
| Shipped | 0.500 | 0.750 |
| word LogReg candidate | 0.500 | 0.875 |
| word+char LogReg candidate | 0.438 | 0.875 |

Sentiment at 50% on three classes is close to chance and is the single most important limitation.

## Uncertainty and review

- Review reasons: `low_confidence`, `ambiguous_margin`, `possible_high_priority`, `missing_context`.
- Default flag: priority probability < 0.410 (20% of the v2 holdout), margin < 0.08, or High-priority
  probability ≥ 0.35 without a High prediction.
- Flagged records are queued for humans; the flag is not a probability of error.

## Explanations

- Linear models: class-specific positive and negative TF-IDF contributions.
- ANN: **no attribution method** in this build (SHAP not installed). No explanation is fabricated.
- Contributions describe model associations, not causality.

## Limitations

See `docs/LIMITATIONS.md`. Summary: priority is label-noise limited (97.2% multi-labelled texts);
sentiment/complaint memorise templates; 88.4% of held-out texts still have a ≥ 0.80 training
neighbour; calibration was measured only on that holdout; no transformer benchmark; no PII redaction;
no fairness audit (no protected attributes in the dataset).

## Ethical and operational notes

- Feedback text is personal data. Tickets and reviews must be access-controlled and retention-limited.
- Human review is required for flagged records and for every High-priority escalation.
- Route suggestions are business rules, not model outputs.
- Reviews are stored separately from predictions and never trigger automatic retraining.

## Reproduction

```bash
python src/data/run_quality_report.py
python src/evaluation/snapshot_baseline.py
python src/evaluation/run_eval_v2.py
python src/benchmark/run_benchmark.py
python -m pytest
```
