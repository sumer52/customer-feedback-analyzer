# External evaluation

Generated: 2026-12-09T03:07:58+00:00

Shipped v1 artifacts replayed on external text. One row per unique text; texts with more than one label are dropped and counted. Intervals are 95% percentile bootstraps over texts (500 resamples), valid here because these rows are independent. The ticket set is synthetic: it is a template test, not a real-world test.

| Task | Texts scored | Accuracy | Macro F1 [95% CI] | Mean confidence |
|---|---:|---:|---|---:|
| sentiment_flipkart | 10,187 | 0.457 | 0.354 [0.345, 0.363] | 0.572 |
| sentiment_clothing | 20,000 | 0.236 | 0.217 [0.211, 0.223] | 0.580 |
| complaint_tickets | 5,045 | 0.183 | 0.080 [0.076, 0.085] | 0.473 |
| priority_tickets | 8,247 | 0.316 | 0.310 [0.300, 0.321] | 0.370 |

## sentiment_flipkart

- Dataset author's Sentiment column. Not verified human ground truth.
- Rows loaded 205,050, labelled 205,050, unique texts 10,405, dropped for conflicting labels 218, scored 10,187.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---:|---:|
| Negative | 0.307 | 0.776 | 0.439 [0.425, 0.455] | 2196 |
| Neutral | 0.061 | 0.137 | 0.084 [0.068, 0.100] | 614 |
| Positive | 0.882 | 0.389 | 0.539 [0.528, 0.552] | 7377 |

## sentiment_clothing

- Rating-derived label (>=4 Positive, 3 Neutral, <=2 Negative). Heuristic, not annotation.
- Rows loaded 22,641, labelled 22,641, unique texts 22,634, dropped for conflicting labels 0, scored 20,000.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---:|---:|
| Negative | 0.123 | 0.649 | 0.207 [0.197, 0.215] | 2091 |
| Neutral | 0.106 | 0.244 | 0.148 [0.139, 0.160] | 2484 |
| Positive | 0.848 | 0.179 | 0.296 [0.287, 0.304] | 15425 |

## complaint_tickets

- Synthetic, template-generated ticket text (see docs/KAGGLE_DATASETS.md); only the three ticket types that map onto this project's taxonomy are scored.
- Rows loaded 8,469, labelled 5,133, unique texts 8,325, dropped for conflicting labels 30, scored 5,045.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---:|---:|
| Billing | 0.305 | 0.235 | 0.265 [0.244, 0.288] | 1613 |
| Customer Service | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0 |
| Delivery | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0 |
| Packaging | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0 |
| Pricing | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0 |
| Product Quality | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0 |
| Returns & Refunds | 0.375 | 0.037 | 0.067 [0.052, 0.083] | 1718 |
| Technical Issue | 0.350 | 0.281 | 0.312 [0.291, 0.334] | 1714 |

## priority_tickets

- Critical is mapped to High. The text is synthetic (see docs/KAGGLE_DATASETS.md), so this measures template shift, not real-world tickets. Labels come from the dataset, not from a queue policy.
- Rows loaded 8,469, labelled 8,469, unique texts 8,325, dropped for conflicting labels 78, scored 8,247.

| Class | Precision | Recall | F1 | Support |
|---|---|---|---:|---:|
| High | 0.504 | 0.257 | 0.340 [0.326, 0.356] | 4121 |
| Low | 0.242 | 0.272 | 0.256 [0.240, 0.273] | 1996 |
| Medium | 0.258 | 0.474 | 0.334 [0.319, 0.351] | 2130 |
