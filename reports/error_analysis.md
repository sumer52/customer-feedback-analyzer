# Error analysis

Generated: 2026-12-09T02:22:28+00:00

priority errors from the cluster-grouped v2 holdout; sentiment and complaint errors from the out-of-template probe, because the holdout contains none

Every example is identified by a hashed fingerprint. No customer text appears here.

## priority

- Evaluated rows: 6022
- Errors: 3060 (50.8%)
- Categories: {'high_repetition_template': 1812, 'low_confidence': 751, 'ambiguous_margin': 424, 'class_overlap': 73}
- Confusions: {'true=Medium -> predicted=High': 834, 'true=Medium -> predicted=Low': 688, 'true=Low -> predicted=High': 471, 'true=Low -> predicted=Medium': 393, 'true=High -> predicted=Low': 356, 'true=High -> predicted=Medium': 318}
- True High predicted lower: 674 (the most expensive triage error)

| ID | True | Predicted | Confidence | Margin | Category |
|---|---|---|---:|---:|---|
| err-01 | Medium | Low | 0.476 | 0.079 | ambiguous_margin |
| err-02 | Medium | High | 0.473 | 0.068 | ambiguous_margin |
| err-03 | Medium | Low | 0.471 | 0.056 | ambiguous_margin |
| err-04 | Medium | High | 0.470 | 0.070 | ambiguous_margin |
| err-05 | Medium | Low | 0.467 | 0.067 | ambiguous_margin |
| err-06 | Medium | High | 0.466 | 0.073 | ambiguous_margin |
| err-07 | Medium | High | 0.465 | 0.064 | ambiguous_margin |
| err-08 | Medium | Low | 0.465 | 0.046 | ambiguous_margin |
| err-09 | Medium | Low | 0.463 | 0.056 | ambiguous_margin |
| err-10 | Medium | High | 0.462 | 0.074 | ambiguous_margin |
| err-11 | Low | High | 0.462 | 0.076 | ambiguous_margin |
| err-12 | Medium | Low | 0.462 | 0.050 | ambiguous_margin |
| err-13 | Medium | High | 0.462 | 0.070 | ambiguous_margin |
| err-14 | Medium | High | 0.462 | 0.042 | ambiguous_margin |
| err-15 | Medium | Low | 0.462 | 0.072 | ambiguous_margin |
| err-16 | Medium | High | 0.461 | 0.073 | ambiguous_margin |
| err-17 | Low | High | 0.460 | 0.039 | ambiguous_margin |
| err-18 | Medium | Low | 0.460 | 0.058 | ambiguous_margin |
| err-19 | Medium | Low | 0.460 | 0.039 | ambiguous_margin |
| err-20 | Low | High | 0.459 | 0.078 | ambiguous_margin |

## sentiment

- Evaluated rows: 16
- Errors: 8 (50.0%)
- Categories: {'out_of_template_wording': 8}
- Confusions: {'true=Negative -> predicted=Neutral': 3, 'true=Negative -> predicted=Positive': 2, 'true=Neutral -> predicted=Positive': 2, 'true=Positive -> predicted=Negative': 1}

| ID | True | Predicted | Confidence | Margin | Category |
|---|---|---|---:|---:|---|
| err-01 | Neutral | Positive | 0.703 | 0.519 | out_of_template_wording |
| err-02 | Negative | Neutral | 0.698 | 0.507 | out_of_template_wording |
| err-03 | Negative | Positive | 0.633 | 0.409 | out_of_template_wording |
| err-04 | Negative | Neutral | 0.548 | 0.268 | out_of_template_wording |
| err-05 | Positive | Negative | 0.453 | 0.065 | out_of_template_wording |
| err-06 | Negative | Positive | 0.416 | 0.047 | out_of_template_wording |
| err-07 | Negative | Neutral | 0.393 | 0.063 | out_of_template_wording |
| err-08 | Neutral | Positive | 0.365 | 0.007 | out_of_template_wording |

## complaint_type

- Evaluated rows: 16
- Errors: 4 (25.0%)
- Categories: {'out_of_template_wording': 4}
- Confusions: {'true=Delivery -> predicted=Packaging': 1, 'true=Technical Issue -> predicted=Delivery': 1, 'true=Billing -> predicted=Delivery': 1, 'true=Technical Issue -> predicted=Product Quality': 1}

| ID | True | Predicted | Confidence | Margin | Category |
|---|---|---|---:|---:|---|
| err-01 | Delivery | Packaging | 0.701 | 0.516 | out_of_template_wording |
| err-02 | Technical Issue | Delivery | 0.622 | 0.506 | out_of_template_wording |
| err-03 | Technical Issue | Product Quality | 0.476 | 0.097 | out_of_template_wording |
| err-04 | Billing | Delivery | 0.353 | 0.124 | out_of_template_wording |
