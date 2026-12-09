# Limitations and methodology notes

Every number below is produced by a script in this repository. Nothing here is an estimate presented
as a measurement.

## 1. Near-duplicate leakage and its residual

The original split grouped exact `feedback_text`. Measured against it, **86.1% of held-out texts had a
training neighbour above 0.90 character-TFIDF cosine** (median 0.930).

The v2 split clusters unique texts at cosine ≥ 0.90 and splits by cluster
(`src/evaluation/split.py`). It produces 390 clusters, 23,978 train / 6,022 test rows and **0 pairs at
≥ 0.90**.

**Residual limitation:** 88.4% of test texts still have a training neighbour ≥ 0.80 (median 0.834).
Paraphrase families survive the 0.90 cut, so holdout scores still overstate out-of-template ability.
This is why the paraphrase probe exists and why 1.000 sentiment/complaint scores are not described as
generalisation.

The 95% intervals in `reports/evaluation_report_v2.md` use a cluster bootstrap over the same text
clusters (1,000 resamples, 70 test clusters), so they cover template-family uncertainty. They do not
cover wording outside those families — the probe in §3 is the check for that.

## 2. Priority is noise-limited

97.2% of unique texts carry more than one priority label; mean within-text entropy is 0.878 nats of a
1.099 maximum. The majority-per-text oracle scores **0.532 accuracy / 0.529 macro F1** on the v2
holdout. The shipped priority models reach 0.475–0.477, i.e. ~90% of achievable macro F1. More model
capacity cannot close that gap; only label repair or additional features could.

## 3. Sentiment/complaint are template-bound

On 16 independently written sentences (`data/paraphrase_probe.csv`, illustrative only) sentiment
accuracy is 0.50 for every model, and complaint type 0.75–0.875. Reproduced failures:

| Input | Predicted | Confidence |
|---|---|---|
| "Great product, love it!" | Negative | 0.45 |
| "The item is completely broken." | Positive | 0.42 |

## 4. Calibration

Top-label ECE on the v2 holdout: priority ≈ 0.011, ANN ≈ 0.003, sentiment ≈ 0.007. Low ECE on a
template-saturated holdout does **not** imply trustworthy probabilities on new wording. No
post-hoc calibration was applied, because there is no representative validation sample.

## 5. Review policy

The old app hard-coded 0.60, which flagged ~87% of records. The current policy
(`configs/review_policy.json`, `src/inference/policy.py`) flags on:

- priority probability below the coverage-derived cut (0.410, 20% of the holdout);
- top-two margin below 0.08;
- High-priority probability ≥ 0.35 when High is not the prediction;
- missing context, off by default (reason only).

The cut was chosen for coverage, not tuned on accuracy, and is derived on the evaluation split — re-derive
it on fresh production data. Flagging is queueing, not a probability of error.

## 6. Model comparison

Candidates (word TF-IDF Logistic Regression, word+char, LinearSVC) and the priority ablations
(text-only / context-only / combined) are logged in `reports/experiments.jsonl` and summarised in
`reports/nlp_benchmark_v2.json`. All three text candidates tie at 1.000 macro F1 on the v2 holdout for
sentiment and complaint, so cost and probe behaviour decide; LinearSVC is fastest but cannot drive the
review policy because it has no probabilities. Priority ablations score 0.457 (text), 0.336 (context
only) and 0.461 (combined) macro F1, with High-priority recall 0.672 / 0.448 / 0.675. Nothing was
promoted: the shipped artifacts remain the baseline.

## 7. Not attempted

- **Sentence embeddings and DistilBERT:** `torch` is not installed and free disk was ~3 GB on the
  target machine. The benchmark records `status: not_attempted` with the reason and measured
  feasibility rather than fabricating results.
- **SHAP / ANN attributions:** SHAP is not installed; the ANN has no attribution method in this build.
  Explanations exist only for the linear models and are labelled as coefficient contributions, not
  causes.
- **PII redaction, auth beyond an API key, rate limiting:** documented as deployment prerequisites.
- **Fairness analysis:** the dataset has no protected attributes.

## 8. Operational caveats

- `/api/v1/metrics` is per worker process and resets on restart. Aggregate across workers in Grafana,
  CloudWatch or similar if deployed at scale.
- Live accuracy can only be computed against reviews that arrive later; the review table is the source
  for that, and nothing retrains automatically from it.
- Streamlit Community Cloud has an ephemeral filesystem, so tickets do not survive a restart there; use
  the container deployment with a mounted volume or PostgreSQL.
- Reviews and tickets contain customer text. Set retention, access control and an audit policy before
  production use.
