"""
Training Pipeline for Tanglish Sentiment & Context Analyser.
Compares multiple NLP + ML pipelines using word n-grams, char n-grams,
and Tanglish negation-aware lexicon features, then saves the best model.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from util import (
    TanglishLexiconTransformer,
    apply_tanglish_negation,
    normalize_tanglish_text,
)

DEFAULT_DATA_PATH = os.path.join("data", "tanglish_dataset.csv")
DEFAULT_MODEL_PATH = os.path.join("models", "tanglish_model.joblib")
DEFAULT_METRICS_PATH = os.path.join("models", "metrics.json")


def build_feature_union() -> FeatureUnion:
    """Create hybrid Tanglish NLP feature extractor."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_ngrams",
                TfidfVectorizer(
                    preprocessor=apply_tanglish_negation,
                    ngram_range=(1, 3),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=8000,
                ),
            ),
            (
                "char_ngrams",
                TfidfVectorizer(
                    preprocessor=normalize_tanglish_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=10000,
                ),
            ),
            (
                "tanglish_lexicon",
                Pipeline(
                    steps=[
                        ("extract", TanglishLexiconTransformer()),
                        ("scale", MinMaxScaler()),
                    ]
                ),
            ),
        ],
        transformer_weights={
            "word_ngrams": 1.2,
            "char_ngrams": 0.9,
            "tanglish_lexicon": 1.1,
        },
    )


def get_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Return candidate classifiers for Tanglish sentiment analysis."""
    return {
        "Logistic Regression": LogisticRegression(
            C=2.5, max_iter=1500, class_weight="balanced", random_state=random_state
        ),
        "Calibrated LinearSVC": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=random_state),
            cv=5,
            method="sigmoid",
        ),
        "Complement Naive Bayes": ComplementNB(alpha=0.5),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, random_state=random_state, n_jobs=-1
        ),
    }


def extract_top_features(pipeline: Pipeline, top_k: int = 15) -> Dict[str, List[Dict[str, Any]]]:
    """Extract top positive and negative Tanglish n-grams when the classifier exposes linear weights."""
    features_info: Dict[str, List[Dict[str, Any]]] = {"positive": [], "negative": []}
    try:
        union: FeatureUnion = pipeline.named_steps["features"]
        clf = pipeline.named_steps["classifier"]
        word_vec: TfidfVectorizer = union.transformer_list[0][1]
        word_names = list(word_vec.get_feature_names_out())

        if hasattr(clf, "coef_"):
            weights = clf.coef_[0]
            classes = list(clf.classes_)
            # Positive weight aligns with classes[1]
            pos_is_second = classes[1] == "positive"
            word_weights = weights[: len(word_names)]
            if not pos_is_second:
                word_weights = -word_weights

            top_pos_idx = np.argsort(word_weights)[-top_k:][::-1]
            top_neg_idx = np.argsort(word_weights)[:top_k]

            features_info["positive"] = [
                {"term": word_names[i], "weight": round(float(word_weights[i]), 4)}
                for i in top_pos_idx
            ]
            features_info["negative"] = [
                {"term": word_names[i], "weight": round(float(abs(word_weights[i])), 4)}
                for i in top_neg_idx
            ]
        elif hasattr(clf, "calibrated_classifiers_"):
            # Average coefficients across calibrated LinearSVC folds
            coefs = []
            for cal in clf.calibrated_classifiers_:
                est = cal.estimator
                if hasattr(est, "coef_"):
                    coefs.append(est.coef_[0][: len(word_names)])
            if coefs:
                avg_w = np.mean(coefs, axis=0)
                classes = list(clf.classes_)
                if classes[1] != "positive":
                    avg_w = -avg_w
                top_pos_idx = np.argsort(avg_w)[-top_k:][::-1]
                top_neg_idx = np.argsort(avg_w)[:top_k]
                features_info["positive"] = [
                    {"term": word_names[i], "weight": round(float(avg_w[i]), 4)}
                    for i in top_pos_idx
                ]
                features_info["negative"] = [
                    {"term": word_names[i], "weight": round(float(abs(avg_w[i])), 4)}
                    for i in top_neg_idx
                ]
    except Exception:
        pass
    return features_info


def train_and_save(
    data_path: str = DEFAULT_DATA_PATH,
    model_path: str = DEFAULT_MODEL_PATH,
    metrics_path: str = DEFAULT_METRICS_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train candidate models, benchmark them, and persist the best pipeline."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at '{data_path}'.")

    df = pd.read_csv(data_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset CSV must contain 'text' and 'label' columns.")

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["text"].str.len() > 0]
    df = df[df["label"].isin(["positive", "negative"])].drop_duplicates(subset=["text"])

    X = df["text"].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidates = get_candidate_models(random_state=random_state)

    benchmark_results: List[Dict[str, Any]] = []
    best_name = ""
    best_score = -1.0
    best_holdout_metrics: Dict[str, Any] = {}

    for name, clf in candidates.items():
        pipe = Pipeline(
            steps=[
                ("features", build_feature_union()),
                ("classifier", clf),
            ]
        )
        cv_f1 = cross_val_score(pipe, X, y, cv=cv, scoring="f1_weighted")
        cv_acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        holdout_acc = float(accuracy_score(y_test, y_pred))
        holdout_f1 = float(f1_score(y_test, y_pred, average="weighted"))
        holdout_prec = float(precision_score(y_test, y_pred, average="weighted"))
        holdout_rec = float(recall_score(y_test, y_pred, average="weighted"))

        entry = {
            "model": name,
            "cv_accuracy": round(float(cv_acc.mean()) * 100, 2),
            "cv_f1": round(float(cv_f1.mean()) * 100, 2),
            "holdout_accuracy": round(holdout_acc * 100, 2),
            "holdout_f1": round(holdout_f1 * 100, 2),
            "holdout_precision": round(holdout_prec * 100, 2),
            "holdout_recall": round(holdout_rec * 100, 2),
        }
        benchmark_results.append(entry)

        composite = (float(cv_f1.mean()) * 0.6) + (holdout_f1 * 0.4)
        if composite > best_score:
            best_score = composite
            best_name = name
            cm = confusion_matrix(y_test, y_pred, labels=["positive", "negative"]).tolist()
            report = classification_report(y_test, y_pred, output_dict=True)
            best_holdout_metrics = {
                "holdout_accuracy": round(holdout_acc * 100, 2),
                "holdout_f1": round(holdout_f1 * 100, 2),
                "holdout_precision": round(holdout_prec * 100, 2),
                "holdout_recall": round(holdout_rec * 100, 2),
                "cv_accuracy": round(float(cv_acc.mean()) * 100, 2),
                "cv_f1": round(float(cv_f1.mean()) * 100, 2),
                "confusion_matrix": cm,
                "classification_report": report,
            }

    # Refit winning pipeline on 100% of curated dataset for production inference
    winning_clf = get_candidate_models(random_state=random_state)[best_name]
    final_pipeline = Pipeline(
        steps=[
            ("features", build_feature_union()),
            ("classifier", winning_clf),
        ]
    )
    final_pipeline.fit(X, y)

    top_features = extract_top_features(final_pipeline, top_k=15)

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(metrics_path) or ".", exist_ok=True)

    label_counts = df["label"].value_counts().to_dict()
    metrics_payload: Dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_name,
        "dataset_size": int(len(df)),
        "label_distribution": {k: int(v) for k, v in label_counts.items()},
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "best_metrics": best_holdout_metrics,
        "benchmarks": sorted(benchmark_results, key=lambda r: r["cv_f1"], reverse=True),
        "top_features": top_features,
    }

    bundle = {
        "pipeline": final_pipeline,
        "metadata": {
            "best_model": best_name,
            "trained_at": metrics_payload["trained_at"],
            "dataset_size": metrics_payload["dataset_size"],
        },
    }
    joblib.dump(bundle, model_path)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tanglish Sentiment Analyser NLP Model")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to CSV dataset (text,label)")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Output path for trained joblib model")
    parser.add_argument("--metrics", default=DEFAULT_METRICS_PATH, help="Output path for training metrics JSON")
    args = parser.parse_args()

    print("=== Tanglish Sentiment Analyser: Training Pipeline ===")
    metrics = train_and_save(data_path=args.data, model_path=args.model, metrics_path=args.metrics)

    print(f"Dataset size   : {metrics['dataset_size']} samples ({metrics['label_distribution']})")
    print(f"Best model     : {metrics['best_model']}")
    bm = metrics["best_metrics"]
    print(f"5-Fold CV F1   : {bm['cv_f1']}% | CV Accuracy: {bm['cv_accuracy']}%")
    print(f"Holdout Acc    : {bm['holdout_accuracy']}% | Holdout F1: {bm['holdout_f1']}%")
    print("\nModel Comparison:")
    for row in metrics["benchmarks"]:
        print(
            f"  - {row['model']:<24} | CV F1: {row['cv_f1']:>6.2f}% | "
            f"Holdout Acc: {row['holdout_accuracy']:>6.2f}% | Holdout F1: {row['holdout_f1']:>6.2f}%"
        )
    print(f"\nSaved model to   : {args.model}")
    print(f"Saved metrics to : {args.metrics}")


if __name__ == "__main__":
    main()
