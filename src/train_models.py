"""Train three TF-IDF baselines and a Keras priority ANN."""
from __future__ import annotations
import json, os, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "customer_feedback.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
SEED = 42
TARGETS = ["sentiment", "complaint_type", "priority"]

def set_seeds(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); tf.keras.utils.set_random_seed(seed)

def make_pipeline(c: float = 1.0, ngram=(1, 2)) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=ngram, min_df=2,
            max_features=30000, sublinear_tf=True, strip_accents="unicode")),
        ("classifier", LogisticRegression(C=c, max_iter=1200,
            class_weight="balanced", solver="lbfgs"))
    ])

def score_model(model, X_test, y_test, target):
    pred = model.predict(X_test)
    labels = list(model.classes_)
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, labels=labels,
        average="macro", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
        "labels": labels,
        "classification_report": classification_report(y_test, pred, labels=labels,
            output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
    }

def main():
    set_seeds()
    MODELS.mkdir(parents=True, exist_ok=True); REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA)
    required = {"feedback_text", *TARGETS}
    missing_cols = sorted(required - set(df.columns))
    if missing_cols: raise ValueError(f"Missing required columns: {missing_cols}")
    if df[list(required)].isna().any().any(): raise ValueError("Null text/target values found")
    if df["feedback_id"].duplicated().any(): raise ValueError("feedback_id must be unique")
    X = df["feedback_text"].astype(str).to_numpy()
    X_context = df[["feedback_text", "channel", "customer_type", "order_value", "days_as_customer"]].copy()
    X_context["feedback_text"] = X_context["feedback_text"].astype(str)
    groups = df["feedback_text"].astype(str).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=SEED)
    train_idx, test_idx = next(splitter.split(X, df["sentiment"], groups))
    X_train, X_test = X[train_idx], X[test_idx]
    groups_train = groups[train_idx]
    # Guard against accidental template leakage and missing classes after grouped split.
    assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
    results = {"split": {"method": "80/20 GroupShuffleSplit grouped by exact feedback_text",
        "random_state": SEED, "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
        "train_unique_texts": int(pd.Series(X_train).nunique()),
        "test_unique_texts": int(pd.Series(X_test).nunique()),
        "text_overlap": 0}}
    best_params = None
    fitted = {}
    for target in TARGETS:
        y = df[target].astype(str).to_numpy()
        y_train, y_test = y[train_idx], y[test_idx]
        if set(y_train) != set(y_test):
            raise ValueError(f"Grouped split class coverage mismatch for {target}: train={set(y_train)}, test={set(y_test)}")
        if target == "complaint_type":
            cv = GroupKFold(n_splits=3)
            search = GridSearchCV(make_pipeline(), {
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "classifier__C": [.5, 1.0, 2.0],
            }, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True, verbose=0)
            search.fit(X_train, y_train, groups=groups_train)
            model = search.best_estimator_
            best_params = {k: (list(v) if isinstance(v, tuple) else float(v) if isinstance(v, (np.floating,)) else v)
                           for k, v in search.best_params_.items()}
            results["complaint_grid_search"] = {
                "cv": "3-fold GroupKFold grouped by exact feedback_text",
                "scoring": "macro F1", "best_params": best_params,
                "best_cv_f1_macro": float(search.best_score_),
                "candidates": int(len(search.cv_results_["params"]))}
        else:
            model = make_pipeline()
            model.fit(X_train, y_train)
        fitted[target] = model
        joblib.dump(model, MODELS / f"{target}_pipeline.joblib", compress=3)
        results[target] = score_model(model, X_test, y_test, target)
        results[target]["train_support"] = {str(k): int(v) for k, v in pd.Series(y_train).value_counts().items()}
        results[target]["test_support"] = {str(k): int(v) for k, v in pd.Series(y_test).value_counts().items()}

    # Priority often depends on structured customer/order context as well as wording.
    context_features = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
            max_features=30000, sublinear_tf=True, strip_accents="unicode"), "feedback_text"),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), ["channel", "customer_type"]),
        ("numeric", StandardScaler(), ["order_value", "days_as_customer"]),
    ])
    priority_context_model = Pipeline([
        ("features", context_features),
        ("classifier", LogisticRegression(C=1.0, max_iter=1200,
            class_weight="balanced", solver="lbfgs")),
    ])
    y_priority_text = df["priority"].astype(str).to_numpy()
    priority_context_model.fit(X_context.iloc[train_idx], y_priority_text[train_idx])
    joblib.dump(priority_context_model, MODELS / "priority_context_pipeline.joblib", compress=3)
    context_defaults = {
        "channels": sorted(map(str, df["channel"].dropna().unique())),
        "customer_types": sorted(map(str, df["customer_type"].dropna().unique())),
        "order_value_median": float(df["order_value"].median()),
        "days_as_customer_median": float(df["days_as_customer"].median()),
    }
    with open(MODELS / "priority_context_defaults.json", "w", encoding="utf-8") as fobj:
        json.dump(context_defaults, fobj, indent=2)
    results["priority_context"] = score_model(
        priority_context_model, X_context.iloc[test_idx], y_priority_text[test_idx], "priority")
    results["priority_context"]["features"] = [
        "feedback_text (TF-IDF)", "channel (one-hot)", "customer_type (one-hot)",
        "order_value (standardized)", "days_as_customer (standardized)"
    ]

    # Keras ANN directly accepts raw strings; no external tokenizer state is required.
    le = LabelEncoder()
    y_priority = le.fit_transform(df["priority"].astype(str))
    y_train_ann, y_test_ann = y_priority[train_idx], y_priority[test_idx]
    tf.keras.backend.clear_session(); set_seeds()
    text_vectorizer = layers.TextVectorization(max_tokens=12000,
        output_mode="int", output_sequence_length=80,
        standardize="lower_and_strip_punctuation")
    text_vectorizer.adapt(tf.data.Dataset.from_tensor_slices(X_train).batch(256))
    inp = keras.Input(shape=(1,), dtype=tf.string, name="feedback_text")
    x = text_vectorizer(inp)
    x = layers.Embedding(12000, 32, mask_zero=True, name="word_embedding")(x)
    x = layers.GlobalAveragePooling1D(name="average_word_vector")(x)
    x = layers.Dense(64, activation="relu", name="hidden_dense")(x)
    x = layers.Dropout(.25, name="dropout")(x)
    out = layers.Dense(len(le.classes_), activation="softmax", name="priority_probability")(x)
    ann = keras.Model(inp, out, name="customer_feedback_priority_ann")
    ann.compile(optimizer=keras.optimizers.Adam(learning_rate=.001),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    # Group-aware validation split within training data.
    val_split = GroupShuffleSplit(n_splits=1, test_size=.15, random_state=SEED)
    fit_idx, val_idx = next(val_split.split(X_train, y_train_ann, groups_train))
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=2,
        restore_best_weights=True)]
    history = ann.fit(X_train[fit_idx], y_train_ann[fit_idx],
        validation_data=(X_train[val_idx], y_train_ann[val_idx]),
        epochs=8, batch_size=128, callbacks=callbacks, verbose=0)
    probs = ann.predict(X_test, batch_size=256, verbose=0)
    ann_pred = le.inverse_transform(probs.argmax(axis=1))
    y_test_labels = le.inverse_transform(y_test_ann)
    p, r, f, _ = precision_recall_fscore_support(y_test_labels, ann_pred,
        labels=list(le.classes_), average="macro", zero_division=0)
    results["priority_ann"] = {
        "accuracy": float(accuracy_score(y_test_labels, ann_pred)),
        "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
        "labels": list(map(str, le.classes_)),
        "classification_report": classification_report(y_test_labels, ann_pred,
            labels=list(le.classes_), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test_labels, ann_pred,
            labels=list(le.classes_)).tolist(),
        "epochs_run": len(history.history["loss"]),
        "best_validation_loss": float(min(history.history["val_loss"])),
        "architecture": ["TextVectorization", "Embedding(32)", "GlobalAveragePooling1D",
                         "Dense(64, relu)", "Dropout(0.25)", "Dense(softmax)"],
    }
    ann.save(MODELS / "priority_ann.keras")
    with open(MODELS / "priority_ann_classes.json", "w", encoding="utf-8") as fobj:
        json.dump(list(map(str, le.classes_)), fobj, indent=2)
    priority_candidates = {
        "TF-IDF Logistic Regression": results["priority"]["f1_macro"],
        "TF-IDF + customer/order context": results["priority_context"]["f1_macro"],
        "Keras ANN (text only)": results["priority_ann"]["f1_macro"],
    }
    results["priority_comparison"] = {
        "macro_f1_by_model": priority_candidates,
        "winner_by_macro_f1": max(priority_candidates, key=priority_candidates.get),
        "interpretation": "Scores are measured on a held-out set of feedback texts not seen during training; repeated exact text templates were grouped to reduce leakage."
    }
    with open(REPORTS / "model_metrics.json", "w", encoding="utf-8") as fobj:
        json.dump(results, fobj, indent=2)
    print(json.dumps({"split": results["split"],
        "scores": {k: {m: round(v[m], 4) for m in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]}
                   for k, v in results.items() if isinstance(v, dict) and "accuracy" in v},
        "grid_search": results.get("complaint_grid_search"),
        "comparison": results["priority_comparison"]}, indent=2))

if __name__ == "__main__": main()
