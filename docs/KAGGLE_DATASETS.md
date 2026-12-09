# Kaggle datasets

Three public datasets are used to test the shipped models on other domains. One is
documented and deliberately not used. Nothing here trains or replaces a model.

## Status

| Dataset | Licence | Rows | Unique texts | Use |
|---|---|---:|---:|---|
| [Customer Support Ticket Dataset](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset) | CC0 Public Domain | 8,469 | 8,325 | Complaint type and priority on **synthetic** ticket text |
| [Flipkart Product Customer Reviews](https://www.kaggle.com/datasets/niraliivaghani/flipkart-product-customer-reviews-dataset) | not stated on the page | 205,050 | 10,405 | Sentiment on short product reviews |
| [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) | CC0 Public Domain | 22,641 | 22,634 | Sentiment on long reviews (rating heuristic) |
| [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) | CC BY-NC-SA 4.0 | — | — | **Not downloaded** |

Why Twitter is skipped: over 3 million tweets with no sentiment, complaint or priority
labels. It could only serve as unlabelled text, its licence is non-commercial, and the
download is large. Guessing labels for it would break the rule against inventing data.
`src/data/external_sources.py` lists it with `status: not downloaded` and the reason.

## Provenance: the ticket set is synthetic

The Customer Support Ticket Dataset is **not a record of real support tickets**. It is
synthetic text made by a generator. The author does not claim it is real, and the file
shows it:

- All 8,469 `Ticket Description` values still contain the generator tokens
  `{product_purchased}` or `{error_message}`. The values were never filled in. A real
  export cannot contain them.
- The descriptions come from a small set of sentence templates. The most common one
  repeats 25 times, and the top repeated descriptions account for most of the file.
- The names, emails and dates follow generator rules. The author states that the
  `example.com` email domain is deliberate.

Independent work agrees: a 2026 preprint on label noise lists the set as "synthetic ...
created through synthetic methods" with a 54.7% noise rate. The report in
`reports/external_datasets.md` now carries the measured share of texts with an unfilled
placeholder.

Effect on the numbers: `complaint_tickets` and `priority_tickets` are a **template-shift
test**, not a real-world test. They show that the shipped models fail on other wording,
but they cannot show how the models behave on a company's real tickets. Do not quote them
as real-world accuracy.

## How to fetch them

No Kaggle account is needed: the public dataset endpoint serves these files. Raw data
stays in `data/external/raw/` and is ignored by git.

```bash
python src/data/external_report.py --download   # fetch missing sets, then write the report
python src/evaluation/run_external_eval.py      # score the shipped models on them
```

The report also works on a manual copy: put the CSV under
`data/external/raw/<owner>_<dataset>/<file>.csv` and run the same commands.

## Label rules (written down, never inferred)

| Task | Source label | Rule |
|---|---|---|
| Complaint type (tickets) | `Ticket Type` | `Billing inquiry` → Billing, `Technical issue` → Technical Issue, `Refund request` → Returns & Refunds. `Cancellation request` and `Product inquiry` have no defensible match and are **excluded**, not forced. |
| Priority (tickets) | `Ticket Priority` | `Critical` → High. The other three values pass through. |
| Sentiment (Flipkart) | `Sentiment` column | Lower-cased values mapped to Positive/Neutral/Negative. The dataset author's label, not verified human annotation. |
| Sentiment (clothing) | none | Rating heuristic: 4–5 Positive, 3 Neutral, 1–2 Negative. Not an annotation; the report says so. |

Direct identifiers (`Customer Name`, `Customer Email`, `Customer Age`, `Customer Gender`)
are dropped by the loader and never reach a model, a report or a log.

Duplicates are handled before scoring: one row per unique text, and texts that carry
more than one label are dropped and counted instead of being resolved by majority vote.
The counts are in `reports/external_eval.json`.

## Measured results (domain shift, no retraining)

| Task | Texts scored | Accuracy | Macro F1 [95% CI] | Mean confidence |
|---|---:|---:|---|---:|
| Sentiment — Flipkart | 10,187 | 0.457 | 0.354 [0.345, 0.363] | 0.572 |
| Sentiment — clothing | 20,000 | 0.236 | 0.217 [0.211, 0.223] | 0.580 |
| Complaint type — tickets | 5,045 | 0.183 | 0.080 [0.076, 0.085] | 0.473 |
| Priority — tickets | 8,247 | 0.316 | 0.310 [0.300, 0.321] | 0.370 |

Sentiment on real, varied reviews drops to 0.22–0.35 macro F1. Complaint type on the
synthetic ticket text is close to useless (0.08) because the templates and the categories
differ from this project's training data. The ticket rows are a template test, not a
real-world test; only the two sentiment sets use real customer reviews.

The 20,000-row cap on the clothing set is a sampling step (`MAX_ROWS`), recorded in the
JSON as `sampled_to`.

## What this does not prove

- No external label here is verified human ground truth. The ticket labels are generator
  output, the Flipkart labels are the author's, and the clothing labels are a rating
  heuristic.
- Low external scores do not show that a better model is impossible; they show that the
  shipped templates do not transfer.
- The ticket results say nothing about real support tickets. A real, labelled ticket set
  would be needed for that.
- No external data is used for tuning. Any future model must keep an external set out of
  training to stay a fair test.
