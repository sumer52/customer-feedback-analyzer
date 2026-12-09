# Evaluation Report v2 — near-duplicate-aware split

Generated: 2026-12-09T02:44:52+00:00 · runtime 35.2s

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

### Per-class 95% intervals (cluster bootstrap over char-TFIDF text clusters)

1000 percentile resamples, seed 42. The resampling unit is the near-duplicate text cluster (70 clusters in the test split), not the row: rows repeat 2,154 template texts, so a row bootstrap would report intervals that are far too narrow. A zero-width interval (sentiment, complaint type) means no error occurred in these clusters, not that the model cannot fail on new wording: the out-of-template probe is that check.

**sentiment** — macro F1 1.000 [1.000, 1.000]

| Class | Support | Precision | Recall | F1 |
|---|---:|---|---|---|
| Negative | 2730 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Neutral | 1379 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Positive | 1913 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

**complaint_type** — macro F1 1.000 [1.000, 1.000]

| Class | Support | Precision | Recall | F1 |
|---|---:|---|---|---|
| Billing | 604 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Customer Service | 832 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Delivery | 1394 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Packaging | 318 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Pricing | 294 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Product Quality | 1206 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Returns & Refunds | 585 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Technical Issue | 789 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

**priority_text** — macro F1 0.477 [0.457, 0.490]

| Class | Support | Precision | Recall | F1 |
|---|---:|---|---|---|
| High | 2030 | 0.512 [0.481, 0.536] | 0.662 [0.534, 0.754] | 0.577 [0.509, 0.617] |
| Low | 1970 | 0.512 [0.484, 0.541] | 0.550 [0.414, 0.658] | 0.530 [0.455, 0.582] |
| Medium | 2022 | 0.417 [0.391, 0.441] | 0.264 [0.182, 0.358] | 0.323 [0.252, 0.386] |

**priority_context** — macro F1 0.475 [0.457, 0.489]

| Class | Support | Precision | Recall | F1 |
|---|---:|---|---|---|
| High | 2030 | 0.510 [0.481, 0.533] | 0.668 [0.547, 0.753] | 0.578 [0.516, 0.617] |
| Low | 1970 | 0.514 [0.487, 0.542] | 0.561 [0.438, 0.660] | 0.537 [0.471, 0.585] |
| Medium | 2022 | 0.413 [0.387, 0.438] | 0.247 [0.178, 0.331] | 0.309 [0.247, 0.368] |

**priority_ann** — macro F1 0.442 [0.417, 0.461]

| Class | Support | Precision | Recall | F1 |
|---|---:|---|---|---|
| High | 2030 | 0.512 [0.481, 0.540] | 0.641 [0.496, 0.747] | 0.569 [0.497, 0.612] |
| Low | 1970 | 0.471 [0.437, 0.499] | 0.666 [0.548, 0.767] | 0.551 [0.499, 0.594] |
| Medium | 2022 | 0.400 [0.357, 0.442] | 0.137 [0.069, 0.217] | 0.204 [0.118, 0.281] |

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
