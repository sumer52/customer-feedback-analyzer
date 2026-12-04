# Methodology and known limitations

Every number in the README comes from a script in this repository. This document records how the
numbers were produced and what they do not prove.

## 1. Data audit

- 30,000 rows, 9 columns, no nulls, unique `feedback_id` (verified in `reports/data_summary.json`).
- 2,154 unique `feedback_text` values → 92.8% row repetition.
- Sentiment and complaint type are single-labelled per text (0 conflicts).
- Priority is multi-labelled for 2,093 of 2,154 texts (97.2%); only 61 texts are unambiguous.

Consequence: sentiment and complaint are deterministic functions of the template; priority is
partially random given the text.

## 2. Splitting

v1 grouped rows by exact text, then measured the best character-TFIDF cosine between each held-out
text and the training set: **86.1% of held-out texts had a neighbour above 0.90**, median 0.930. Exact
grouping was therefore not enough.

v2 (`src/evaluation/split.py`):

1. Vectorise unique texts with `char_wb` 3–5 grams, sublinear TF-IDF.
2. Union-find every pair with cosine ≥ 0.90 into a cluster.
3. Shuffle clusters with seed 42 and fill the test side until ~20% of rows are held out.

Result: 390 clusters, 23,978 train / 6,022 test rows, **0 test–train pairs ≥ 0.90**. The threshold is
asserted in `tests/test_split.py` and re-measured in `reports/eval_v2.json`.

**Residual risk:** 88.4% of test texts still have a ≥ 0.80 neighbour (median 0.834). Paraphrase families
survive the 0.90 cut, so holdout scores still overstate out-of-template ability. This is stated
wherever the holdout numbers appear.

## 3. Noise ceiling

Because one text can carry several priority labels, no text-only model can beat predicting each
text's majority label. `src/evaluation/ceiling.py` computes that oracle plus stratified and
most-frequent dummies. On the v2 test rows:

| Reference | Accuracy | Macro F1 |
|---|---:|---:|
| Stratified dummy | 0.333 | 0.333 |
| Most-frequent dummy | 0.327 | 0.164 |
| Oracle | 0.532 | 0.529 |

The oracle is an upper bound for text-only models; it is not a target. A model using order context
could in principle exceed it, but the context fields are weak in this dataset and the shipped context
model does not (0.475).

## 4. Metrics and calibration

`src/evaluation/metrics.py` reports accuracy, macro/micro P/R/F1, per-class tables, confusion matrices,
top-label ECE (10 equal-width bins) and the multiclass Brier score. Values are written to
`reports/eval_v2.json`.

Calibration on the v2 holdout (shipped artifacts): priority ECE ≈ 0.011, ANN ≈ 0.003, sentiment ≈ 0.007.
Low ECE on a template-saturated holdout does **not** mean the probabilities are trustworthy on new
wording.

## 5. Review threshold

The old app used a fixed 0.60 cut, which flagged 87% of records — operationally useless. The new
threshold is chosen for coverage: `threshold_for_coverage(confidences, 0.20)` gives **0.410**, flagging
20% of the holdout. It is derived on the evaluation split (disclosed), so re-derive it on a fresh
sample before relying on it in production.

## 6. Candidate benchmark

`src/benchmark/run_benchmark.py` trains two candidates on the v2 train rows only:

- `word_logreg` — the shipped recipe (word 1–2 grams + Logistic Regression), as a control.
- `word_char_logreg` — word 1–2 grams unioned with character 3–5 grams.

Both reach 1.000 macro F1 for sentiment and complaint on the holdout, so the holdout cannot separate
them. The paraphrase probe and cost do: `word_logreg` is 0.12–0.66 ms/record and 61–91 KB, versus
0.58–0.66 ms and 91–173 KB for the character model, with no probe gain. **No candidate was promoted**;
the shipped artifacts remain the baseline, consistent with the rule "only replace on a documented win".

Transformer candidates (`all-MiniLM-L6-v2`, DistilBERT) were not attempted: `torch` is absent and only
~3 GB of disk was free on the target machine. The benchmark report records this as `not_attempted`
rather than silently omitting it.

## 7. What would actually improve generalization

1. Collect or label feedback written outside the template set; the probe shows the current ceiling is
   template recognition.
2. Fine-tune a small transformer on that data, or use sentence embeddings with a logistic head.
3. Treat priority as a distribution/ordinal task with abstention rather than a 3-class label.
4. Add active learning: route flagged records to humans, store corrections, retrain periodically.

## 8. Threat model / privacy

- Feedback text is customer data. It is stored in tickets, never logged by the API.
- Ticket corrections are stored to measure model–human disagreement.
- There is no PII redaction. Before real deployment add redaction, retention limits, access control and
  an audit trail for who viewed or changed a ticket.
