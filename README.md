# AI-Powered Customer Feedback Analyzer

A compact capstone project that turns a customer feedback message into three supervised-learning predictions: **sentiment**, **complaint type**, and **priority**. It includes the supplied 30,000-row dataset, repeatable training code, model evaluation, saved pipelines and a Streamlit app.

## What is included

- `data/customer_feedback.csv` — provided dataset.
- `src/train_models.py` — data checks, leakage-aware split, TF-IDF + Logistic Regression baselines, grouped grid search, context-aware priority model, Keras ANN training and model serialization.
- `notebooks/` — three guided notebooks (dataset/EDA, NLP models, ANN comparison).
- `models/` — saved traditional pipelines, context-aware priority pipeline and Keras priority model.
- `docs/project_brief.pdf` — the provided capstone brief.
- `app.py` — Streamlit inference app displaying all three outputs and confidence.
- `reports/` — evaluation metrics, interpretation, EDA chart HTML files, and demo script.

## Setup

Python 3.10–3.13 is recommended. TensorFlow availability depends on your OS/Python version; see TensorFlow's official install guidance if the pinned environment cannot be installed.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate

From this folder, run:

```bash
python src/train_models.py
```

Training creates the three text-only TF-IDF/Logistic Regression pipelines, tunes complaint type with 3-fold GroupKFold, trains an additional priority model with text plus customer/order context, trains the text-only Keras ANN for priority, and writes metrics/confusion matrices to `reports/model_metrics.json`. The 80/20 test split groups identical `feedback_text` strings together so exact repeated text does not appear in both train and test. This is more conservative than a random row split; results may be lower but better reflect generalization to unseen wording.

## Launch the application

```bash
streamlit run app.py
```

![Example app prediction](reports/screenshots/app_result.png)

Paste a customer message and press **Analyze feedback**. Sentiment and complaint type use saved scikit-learn pipelines. Priority uses a context-aware Logistic Regression pipeline; optional channel/customer type and order details help because priority is not determined by text alone. The app also compares text-only Logistic Regression and Keras ANN outputs.

## Project workflow

1. Validate schema, missing values, duplicate identifiers and target classes.
2. Explore distributions and cross-tabulations; see EDA HTML charts in `reports/charts/`.
3. Convert text to TF-IDF features for traditional supervised classifiers.
4. Evaluate on a grouped held-out test set using accuracy, macro precision/recall/F1 and confusion matrices.
5. Tune at least one traditional model using grouped cross-validation.
6. Train and compare a feed-forward Keras ANN for priority prediction.
7. Save pipelines/models and load them for app inference.

## Modeling notes and limitations

- Sentiment and complaint models use feedback text only. The app's main priority model also uses channel, customer type, order value, and days as a customer; these are optional user inputs in the interface.
- The dataset contains extensive repeated wording. Grouping exact text in splitting and CV reduces exact-template leakage; near-duplicate wording may still occur across partitions.
- The same exact text has multiple priority labels in most text groups. Priority is therefore ambiguous from text alone; the context-aware model improves the grouped-holdout macro F1 only modestly (0.467). Sentiment and complaint scores are perfect on this holdout, which likely reflects repeated template structure and should not be treated as expected real-world performance.
- Confidence values are model probabilities, not calibrated guarantees. Human review is recommended before acting on urgency or customer-impact decisions.
- The dataset's provided labels are treated as ground truth; the project does not independently validate label quality.
- The demo is educational, not a production triage system. Add monitoring, human escalation, privacy controls, and calibration before real-world use.

## Explain the ANN

The `TextVectorization` layer maps raw words to integer token IDs. An `Embedding` layer learns dense word representations. `GlobalAveragePooling1D` aggregates the token vectors, a 64-unit ReLU dense layer learns nonlinear combinations, and dropout reduces overfitting. The softmax layer produces probabilities for Low/Medium/High. Sparse categorical cross-entropy measures prediction error; Adam updates weights. Forward propagation computes predictions, while backpropagation propagates the loss gradient to update the trainable weights.

## Deliverables

See `notebooks/` for the learning flow, `reports/evaluation_report.md` for results and `reports/demo_script.md` for a short walkthrough.
