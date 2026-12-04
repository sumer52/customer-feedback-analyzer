# Evaluation report

## Dataset and split

- 30,000 rows and 9 columns; one record per `feedback_id`.
- No null cells, duplicate rows, or duplicate IDs. The data has 2,154 unique exact text strings across 30,000 rows (92.8% repeated beyond unique wording).
- 80/20 GroupShuffleSplit grouped by exact feedback_text (seed 42); 24,259 training rows / 5,741 test rows; no exact-text overlap.
- Summary counts were independently cross-checked by a single-pass CSV reader against pandas counts.

## Held-out performance

| Task/model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Sentiment — TF-IDF Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 |
| Complaint type — tuned TF-IDF Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 |
| Priority — text-only Logistic Regression | 0.484 | 0.463 | 0.478 | 0.462 |
| Priority — text + customer/order context | 0.489 | 0.469 | 0.483 | 0.467 |
| Priority — Keras ANN, text only | 0.486 | 0.459 | 0.480 | 0.443 |

## Findings and caveats

- Sentiment and complaint-type classification each reached 1.000 on the exact-text-grouped holdout. This unusually strong result reflects repeated wording and deterministic text-label patterns; it should not be assumed to generalize to real customer language.
- Priority is substantially harder. 2,093 of 2,154 distinct exact feedback texts appear with multiple priority labels. Text alone does not fully determine the target.
- Adding channel, customer type, order value and days as a customer improved macro F1 only modestly versus the text-only Logistic Regression baseline. The context-aware model is selected for the app, but macro F1 below 0.50 indicates low reliability.
- The text-only Keras ANN is included as the required ANN task; on this holdout its macro F1 is below the Logistic Regression baselines.
- Confidence scores are not calibrated probabilities. Keep human review for high-impact triage; do not use these predictions as automated decisions.

## Complaint-type tuning

GridSearchCV used 3-fold GroupKFold grouped by exact feedback_text and macro F1; best parameters: `{"classifier__C": 0.5, "tfidf__ngram_range": [1, 1]}`. Best grouped-CV macro F1: 1.000.

## Confusion matrices

Rows are actual labels; columns are predicted labels in the listed order.

### Sentiment — labels: Negative, Neutral, Positive

```text
	Negative	Neutral	Positive
Negative	2544	0	0
Neutral	0	1342	0
Positive	0	0	1855
```

### Complaint type — labels: Billing, Customer Service, Delivery, Packaging, Pricing, Product Quality, Returns & Refunds, Technical Issue

```text
	Billing	Customer Service	Delivery	Packaging	Pricing	Product Quality	Returns & Refunds	Technical Issue
Billing	538	0	0	0	0	0	0	0
Customer Service	0	881	0	0	0	0	0	0
Delivery	0	0	880	0	0	0	0	0
Packaging	0	0	0	431	0	0	0	0
Pricing	0	0	0	0	381	0	0	0
Product Quality	0	0	0	0	0	1133	0	0
Returns & Refunds	0	0	0	0	0	0	496	0
Technical Issue	0	0	0	0	0	0	0	1001
```

### Priority text-only — labels: High, Low, Medium

```text
	High	Low	Medium
High	1270	406	352
Low	423	1099	354
Medium	725	704	408
```

### Priority with context — labels: High, Low, Medium

```text
	High	Low	Medium
High	1293	388	347
Low	426	1102	348
Medium	711	712	414
```

### Priority ANN — labels: High, Low, Medium

```text
	High	Low	Medium
High	1242	569	217
Low	367	1307	202
Medium	682	914	241
```
