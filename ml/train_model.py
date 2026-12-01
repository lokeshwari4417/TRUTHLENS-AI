"""Training pipeline for TruthLens AI (TF-IDF + Logistic Regression)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from ml.evaluate import evaluate_classifier  # noqa: E402
from ml.preprocess import load_dataset  # noqa: E402


def extract_top_features(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    top_n: int = 15,
) -> Dict[str, list[dict[str, Any]]]:
    """Extract highest-weight TF-IDF features for REAL and FAKE classes."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]

    top_real_idx = np.argsort(coefs)[-top_n:][::-1]
    top_fake_idx = np.argsort(coefs)[:top_n]

    return {
        "real_indicators": [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_real_idx
        ],
        "fake_indicators": [
            {"term": str(feature_names[i]), "weight": round(float(abs(coefs[i])), 4)}
            for i in top_fake_idx
        ],
    }


def train_and_save() -> Dict[str, Any]:
    """Load dataset, train TF-IDF + Logistic Regression, evaluate, and persist artifacts."""
    print("Loading and preprocessing dataset...")
    df, dataset_name = load_dataset()

    total_records = int(len(df))
    real_count = int((df["label"] == 1).sum())
    fake_count = int((df["label"] == 0).sum())
    print(f"Loaded {total_records} unique records ({real_count} REAL, {fake_count} FAKE) from {dataset_name}")

    X = df["clean_text"].values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )

    print("Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        min_df=config.TFIDF_MIN_DF,
        max_df=config.TFIDF_MAX_DF,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    print("Training Logistic Regression classifier...")
    model = LogisticRegression(
        C=config.LOGREG_C,
        max_iter=config.LOGREG_MAX_ITER,
        random_state=config.RANDOM_STATE,
        class_weight="balanced",
        solver="lbfgs",
    )
    model.fit(X_train_tfidf, y_train)

    print("Evaluating model on held-out test set...")
    y_pred = model.predict(X_test_tfidf)
    eval_metrics = evaluate_classifier(y_test, y_pred)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH, compress=3)
    joblib.dump(vectorizer, config.VECTORIZER_PATH, compress=3)

    metadata: Dict[str, Any] = {
        "model_name": "TruthLens NLP Classifier v1.0",
        "algorithm": "Logistic Regression (L2 Regularized, Balanced Class Weights)",
        "feature_extraction": (
            f"TF-IDF Vectorizer (1-2 n-grams, max_features={config.TFIDF_MAX_FEATURES}, "
            f"min_df={config.TFIDF_MIN_DF}, max_df={config.TFIDF_MAX_DF}, sublinear_tf=True)"
        ),
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "dataset_name": dataset_name,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "total_records": total_records,
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "class_distribution": {
            "REAL": real_count,
            "FAKE": fake_count,
        },
        "metrics": {
            "accuracy": eval_metrics["accuracy"],
            "precision": eval_metrics["precision"],
            "recall": eval_metrics["recall"],
            "f1_score": eval_metrics["f1_score"],
            "per_class": eval_metrics["per_class"],
            "confusion_matrix": eval_metrics["confusion_matrix"],
        },
        "classification_report": eval_metrics["classification_report"],
        "top_features": extract_top_features(vectorizer, model),
        "hyperparameters": {
            "test_size": config.TEST_SIZE,
            "random_state": config.RANDOM_STATE,
            "tfidf_max_features": config.TFIDF_MAX_FEATURES,
            "tfidf_ngram_range": list(config.TFIDF_NGRAM_RANGE),
            "tfidf_min_df": config.TFIDF_MIN_DF,
            "tfidf_max_df": config.TFIDF_MAX_DF,
            "logreg_C": config.LOGREG_C,
            "logreg_max_iter": config.LOGREG_MAX_ITER,
        },
    }

    with open(config.METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    print("\n--- Evaluation Summary ---")
    print(f"Accuracy : {eval_metrics['accuracy']:.4f}")
    print(f"Precision: {eval_metrics['precision']:.4f}")
    print(f"Recall   : {eval_metrics['recall']:.4f}")
    print(f"F1-score : {eval_metrics['f1_score']:.4f}")
    print("\nClassification Report:\n")
    print(eval_metrics["classification_report"])
    print(f"Artifacts saved to: {config.MODEL_DIR}")

    return metadata


if __name__ == "__main__":
    try:
        train_and_save()
    except FileNotFoundError as exc:
        print(f"\nDATASET ERROR:\n{exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"\nTRAINING ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
