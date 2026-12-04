# Dataset card

## Identity

| Field | Value |
|---|---|
| File | `data/customer_feedback.csv` |
| Source | Supplied with the capstone brief (`docs/project_brief.pdf`); no external provenance recorded |
| SHA-256 | `f65c8c128daffcef4324a9b0570e132b8eba704842ab6182b615847c1a5c692c` |
| Rows | 30,000 |
| Columns | 9 |
| Grain | one feedback record per `feedback_id` |

## Schema

| Column | Type | Notes |
|---|---|---|
| `feedback_id` | integer | unique |
| `feedback_text` | text | 2,154 unique values; 92.8% row repetition |
| `sentiment` | label | Negative / Neutral / Positive |
| `complaint_type` | label | 8 categories |
| `priority` | label | Low / Medium / High |
| `channel` | category | Email / In-Store / Mobile App / Phone / Website |
| `customer_type` | category | Loyal / New / Returning |
| `order_value` | numeric | 8.00 – 836.63, median 44.29 |
| `days_as_customer` | numeric | 1 – 2,385, median 339 |

There are **no timestamps**, so time trends, seasonality and SLA history cannot be computed from
this dataset.

## Quality

Measured by `src/data/validation.py`; full output in `reports/data_quality.json` / `.md`.

- Schema, null, duplicate-ID, label, category and numeric checks: **no errors**.
- Unique raw texts: 2,154; unique normalised texts: 2,127.
- Near-duplicate clusters at char-TFIDF cosine ≥ 0.90: 387.
- Label conflicts (normalised grouping): sentiment 0, complaint type 0, priority 2,093 texts (97.2%).
- Priority is therefore partly random given the text; the oracle ceiling is 0.529 macro F1.

## Intended use

Training and evaluating text classification for e-commerce feedback in this domain, and demonstrating
a triage workflow. Not suitable for benchmarking general language understanding: the templates are
highly repetitive and the models score 50% on a small out-of-template sentiment probe.

## Privacy and ethics

- No user identifiers beyond `feedback_id`; text is short and generic.
- Reports deliberately exclude raw text; label-conflict examples use hashed fingerprints only.
- Persisted tickets may contain customer wording: treat them as personal data and apply retention and
  access controls.
- No demographic attributes are present, so a fairness audit across protected groups is not possible
  with this dataset.
