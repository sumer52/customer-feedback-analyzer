# Data quality report

Source: `data/customer_feedback.csv` · SHA-256 `f65c8c128daffcef4324a9b0570e132b8eba704842ab6182b615847c1a5c692c` · 30,000 rows

Only counts, distributions and hashed text identifiers appear here. Raw feedback text is deliberately excluded so this report can be shared.

## Checks

| Check | Severity | Detail | Count |
|---|---|---|---:|
| missing_columns | ok | missing=[] | 0 |
| unexpected_columns | ok | extra=[] | 0 |
| null_cells | ok | cells with missing values | 0 |
| duplicate_ids | ok | duplicated feedback_id values | 0 |
| empty_text | ok | blank feedback_text rows | 0 |
| very_short_text | ok | texts shorter than 3 characters | 0 |
| invalid_labels_sentiment | ok | values outside ['Negative', 'Neutral', 'Positive']: [] | 0 |
| invalid_labels_complaint_type | ok | values outside ['Billing', 'Customer Service', 'Delivery', 'Packaging', 'Pricing', 'Product Quality', 'Returns & Refunds', 'Technical Issue']: [] | 0 |
| invalid_labels_priority | ok | values outside ['High', 'Low', 'Medium']: [] | 0 |
| invalid_category_channel | ok | values outside ['Email', 'In-Store', 'Mobile App', 'Phone', 'Website']: [] | 0 |
| invalid_category_customer_type | ok | values outside ['Loyal', 'New', 'Returning']: [] | 0 |
| numeric_order_value | ok | non_numeric=0, negative=0 | 0 |
| numeric_days_as_customer | ok | non_numeric=0, negative=0 | 0 |

**Errors:** 0 · **Warnings:** 0 · **Passed:** True

## Duplication

- Unique raw texts: 2,154 of 30,000 rows (92.8% row repetition).
- Unique normalised texts: 2,154 (92.8% normalised repetition).
- Normalised duplicate groups: 2,136 covering 29,982 rows; largest group is 0.3% of all rows.
- Near-duplicate clusters at cosine ≥ 0.9: 387 (34 singletons, largest 12 texts).

## Label conflicts

| Target | Texts with >1 label | Share |
|---|---:|---:|
| sentiment | 0 | 0.0% |
| complaint_type | 0 | 0.0% |
| priority | 2,093 | 97.2% |

Conflicting texts indicate label noise, not missing model capacity. Priority is the only target where this is material; example text fingerprints are included in the JSON report (['317950a5dac6', '8322fa671537', '30ac4561acc2', 'ae92062f2f0f', 'fbc9c715164e']).

## Class distribution

- **sentiment**: Negative 12,571 (41.9%), Positive 10,916 (36.4%), Neutral 6,513 (21.7%)
- **complaint_type**: Product Quality 5,964 (19.9%), Delivery 5,401 (18.0%), Technical Issue 4,273 (14.2%), Customer Service 4,190 (14.0%), Returns & Refunds 3,078 (10.3%), Billing 2,939 (9.8%), Pricing 2,079 (6.9%), Packaging 2,076 (6.9%)
- **priority**: Low 10,200 (34.0%), Medium 9,900 (33.0%), High 9,900 (33.0%)

## Numeric context

- **order_value**: min 8.00, median 44.29, max 836.63
- **days_as_customer**: min 1.00, median 339.00, max 2385.00
