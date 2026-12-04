# Evaluation Report v2 — near-duplicate-aware split

Generated: 2026-12-04T18:31:30+00:00 · runtime 34.9s

## Why this report exists

The shipped v1 numbers use a split that groups only *exact* feedback text. Because 92.8% of rows repeat one of 2,154 template texts, paraphrases of the same template still land on both sides of that split. This report re-measures the same frozen models on a split that groups near-duplicates too.

## Split

- Cluster rule: character TF-IDF (3–5 grams), cosine ≥ 0.9
- Unique texts: 2154 → 390 clusters (33 singletons, largest cluster 12 texts)
- Rows: 23978 train / 6022 test (train share 0.799)

### Leakage check on the new split

- Max character-TFIDF cosine between a test text and any train text: 0.896
- Median best-neighbour cosine: 0.834
- Test texts with a train neighbour ≥ 0.90: 0.0%
- Test texts with a train neighbour ≥ 0.80: 88.4%

## Priority: what is achievable on this data

97.2% of unique texts carry more than one priority label; mean within-text entropy is 0.878 nats (max 1.099).

| Reference point | Accuracy | Macro F1 |
|---|---:|---:|
| Stratified dummy | 0.333 | 0.333 |
| Most-frequent dummy | 0.327 | 0.164 |
| **Oracle ceiling (majority per text)** | 0.532 | 0.529 |
| Shipped text-only Logistic Regression | 0.492 | 0.477 |
| Shipped context pipeline | 0.492 | 0.475 |
| Shipped Keras ANN | 0.480 | 0.442 |

## Model scores on the new split

| Model | Accuracy | Macro F1 | ECE (10 bins) | Brier |
|---|---:|---:|---:|---:|
| sentiment | 1.000 | 1.000 | 0.007 | 0.000 |
| complaint_type | 1.000 | 1.000 | 0.033 | 0.002 |
| priority_text | 0.492 | 0.477 | 0.008 | 0.608 |
| priority_context | 0.492 | 0.475 | 0.011 | 0.603 |
| priority_ann | 0.480 | 0.442 | 0.003 | 0.615 |

## v1 vs v2 (same frozen artifacts, different split)

| Model | v1 accuracy | v2 accuracy | v1 macro F1 | v2 macro F1 |
|---|---:|---:|---:|---:|
| sentiment | 1.000 | 1.000 | 1.000 | 1.000 |
| complaint_type | 1.000 | 1.000 | 1.000 | 1.000 |
| priority_text | 0.484 | 0.492 | 0.462 | 0.477 |
| priority_context | 0.489 | 0.492 | 0.467 | 0.475 |
| priority_ann | 0.486 | 0.480 | 0.443 | 0.442 |

## Review threshold (coverage-derived)

Target: flag ~20% of records. Derived cut-off: **priority confidence < 0.410** (flags 20.0% of the test rows).

| Threshold | Flagged share | Accuracy when flagged | Accuracy when kept |
|---|---:|---:|---:|
| 0.400 | 15.8% | 0.363 | 0.516 |
| 0.500 | 59.0% | 0.422 | 0.593 |
| 0.550 | 74.9% | 0.445 | 0.632 |
| 0.600 | 87.0% | 0.467 | 0.655 |
| 0.650 | 94.5% | 0.481 | 0.675 |
| 0.700 | 98.2% | 0.488 | 0.721 |
| 0.800 | 99.9% | 0.492 | 0.833 |
| 0.410 | 20.0% | 0.378 | 0.520 |

## Honest interpretation

- These numbers are lower than v1 and that is expected: v1 benefited from near-duplicate leakage.
- Priority cannot exceed its oracle ceiling on this dataset; the gap to the ceiling, not the raw score, is the meaningful headroom.
- The threshold is derived from coverage on the evaluation split, so re-derive it on fresh production data before relying on the abstain path.
- Nothing was retrained: all six artifacts are the shipped ones from commit `a35bf75`.
- **Contamination caveat:** those artifacts were fitted on the v1 split, so some v2 test rows were seen in training. These rows are a replay check, not a clean generalization estimate. `reports/nlp_benchmark_v2.json` holds the same recipes retrained on the v2 train split.
