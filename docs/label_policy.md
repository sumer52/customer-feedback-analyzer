# Label policy

How the three targets are defined, what the data supports, and when the platform shows
"requires human review" instead of a confident label. Every number is produced by
`src/data/validation.py`, `src/evaluation/run_eval_v2.py` and `src/evaluation/error_analysis.py`.

## 1. Sentiment — Positive / Neutral / Negative

**Definition.** The overall tone of the message toward the company or order.

**Evidence.** 30,000 rows over 2,154 unique texts. No text carries more than one sentiment label
(0 conflicting groups). The shipped model reaches 1.000 macro F1 on the cluster-grouped holdout.

**Why that score is not generalisation.** The holdout still shares templates with training, so the
score measures template recall. On 16 independently written sentences
(`data/paraphrase_probe.csv`) accuracy is 0.50 against 0.333 chance. Reproduced failure:
"Great product, love it!" → Negative 0.45.

**Handling.** Mixed opinions, negation, sarcasm and emoji are not modelled. The UI shows the full
probability distribution and the review decision, never a claim of reliability.

## 2. Complaint type — eight categories

Billing · Customer Service · Delivery · Packaging · Pricing · Product Quality ·
Returns & Refunds · Technical Issue.

**Definition.** The primary process the message is about.

**Evidence.** 0 conflicting groups; holdout macro F1 1.000; probe accuracy 0.75 (shipped) to 0.875
(retrained candidates). Multi-issue messages ("late delivery and a damaged box") get one label; the
model picks the dominant template phrase. Rare classes are supported (6.9% smallest) and reported
per class in `reports/eval_v2.json`.

**Handling.** Overlapping categories are documented, not merged. Routing uses a rule table, not the
model, so an ambiguous category does not change the suggested team on its own.

## 3. Priority — Low / Medium / High

This is the target that the data does not support as a supervised label.

**Measured conflict.** 2,093 of 2,154 unique texts (97.2%) carry more than one priority label across
their 30,000 rows. Mean within-text entropy is 0.878 nats of a 1.099 maximum.

**Measured ceiling.** A majority-per-text oracle scores 0.532 accuracy / 0.529 macro F1 on the v2
holdout. The best shipped model scores 0.477. About 90% of achievable macro F1 is already recovered;
the remaining gap is label noise, not model capacity.

**Decision.** Option A applies to the label, Option B to the action, Option C only as a triage hint:

| Option | Decision |
|---|---|
| A — human review | **Adopted as the gate.** A record whose priority probability is below 0.410, whose top-two margin is below 0.08, or whose P(High) ≥ 0.35 without a High prediction is marked `REVIEW_REQUIRED`. |
| B — transparent rules | **Adopted for routing and SLA.** `src/recommendations/routing.py` maps complaint type and priority to a team and an SLA with a fixed table. No model weights are involved. |
| C — context-aware ML | **Kept, but only as a hint.** The context pipeline (text + channel + customer type + order value + days as customer) is shown with its probabilities, margin and explicit limitation. It is never presented as ground truth. |

Rejected: majority voting over conflicting labels presented as ground truth. It would invent a
target the data does not contain.

**Coverage versus risk.** The threshold is derived from coverage (20% of the holdout), not tuned on
accuracy. `reports/eval_v2.json` lists accuracy of flagged and kept rows at each threshold. Flagging
is queueing, not a probability of error.

## 4. Machine-readable review reasons

| Reason code | Meaning |
|---|---|
| `low_confidence` | Priority probability below the coverage-derived threshold. |
| `ambiguous_margin` | Top-two priority probabilities are closer than 0.08 (`AMBIGUOUS_TARGET`). |
| `possible_high_priority` | P(High) ≥ 0.35 but High is not the predicted class. |
| `missing_context` | Channel or customer type absent; a reason only unless enabled. |
| `MODEL_UNAVAILABLE` | Artifacts missing or incompatible; the API answers 503 `model_unavailable`. |
| `INVALID_INPUT` | Text is blank or contains no letter or digit; rejected before inference. |

`OUT_OF_SCOPE` is documented in this table but not emitted by the current rules: there is no
detector for off-domain text. Adding one without data to validate it would be an unverified claim.

## 5. Failure evidence

`reports/error_analysis.md` holds 20 privacy-safe examples per task. Priority: 3,060 errors in 6,022
holdout rows, of which 674 true-High rows were predicted lower. Sentiment: 8 of 16 probe sentences.
Complaint: 4 of 16. No example text is stored, only a hashed fingerprint.
