"""Model loading and inference module for TruthLens AI."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

import config
from ml.preprocess import clean_text


class ModelNotAvailableError(RuntimeError):
    """Raised when trained model artifacts are missing or unreadable."""


class InputValidationError(ValueError):
    """Raised when user-submitted news text fails validation."""


_cached_artifacts: Optional[Tuple[Any, Any, Dict[str, Any]]] = None


def clear_model_cache() -> None:
    """Clear the in-memory cached model and vectorizer (useful for tests/reloading)."""
    global _cached_artifacts
    _cached_artifacts = None


def is_model_available() -> bool:
    """Return True if all trained model files exist on disk."""
    return (
        config.MODEL_PATH.exists()
        and config.VECTORIZER_PATH.exists()
        and config.METRICS_PATH.exists()
    )


def load_artifacts() -> Tuple[Any, Any, Dict[str, Any]]:
    """Load trained Logistic Regression model, TF-IDF vectorizer, and metrics metadata."""
    global _cached_artifacts
    if _cached_artifacts is not None:
        return _cached_artifacts

    if not is_model_available():
        raise ModelNotAvailableError(
            "Trained model artifacts are not available. "
            "Please download the dataset (`python ml/download_dataset.py`) and run "
            "`python ml/train_model.py` to train and save the model."
        )

    try:
        model = joblib.load(config.MODEL_PATH)
        vectorizer = joblib.load(config.VECTORIZER_PATH)
        with open(config.METRICS_PATH, "r", encoding="utf-8") as fh:
            metadata = json.load(fh)
    except Exception as exc:
        raise ModelNotAvailableError(
            "Failed to load trained model artifacts. Re-run `python ml/train_model.py`."
        ) from exc

    _cached_artifacts = (model, vectorizer, metadata)
    return _cached_artifacts


def get_model_info() -> Dict[str, Any]:
    """Return model metadata and actual training/evaluation metrics."""
    _, _, metadata = load_artifacts()
    return metadata


def validate_news_text(raw_text: Any) -> str:
    """Validate and normalize raw user input text."""
    if not isinstance(raw_text, str):
        raise InputValidationError("News content must be a text string.")

    text = raw_text.strip()
    if not text:
        raise InputValidationError("Please enter a news headline or article to analyze.")

    if len(text) < config.MIN_TEXT_LENGTH:
        raise InputValidationError(
            f"Input is too short ({len(text)} characters). "
            f"Please provide at least {config.MIN_TEXT_LENGTH} characters for meaningful NLP analysis."
        )

    words = text.split()
    if len(words) < config.MIN_WORD_COUNT:
        raise InputValidationError(
            f"Input contains too few words ({len(words)}). "
            f"Please enter at least {config.MIN_WORD_COUNT} words."
        )

    if len(text) > config.MAX_TEXT_LENGTH:
        raise InputValidationError(
            f"Input exceeds the maximum limit of {config.MAX_TEXT_LENGTH:,} characters."
        )

    return text


def _extract_document_influences(
    tfidf_vector: Any,
    vectorizer: Any,
    model: Any,
    top_k: int = 5,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute top TF-IDF n-grams in the submitted text influencing the prediction."""
    if tfidf_vector.nnz == 0:
        return {"real_signals": [], "fake_signals": []}

    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]
    indices = tfidf_vector.indices
    values = tfidf_vector.data

    contributions = []
    for idx, val in zip(indices, values):
        score = float(coefs[idx] * val)
        contributions.append((str(feature_names[idx]), score))

    real_signals = sorted(
        [(term, score) for term, score in contributions if score > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    fake_signals = sorted(
        [(term, abs(score)) for term, score in contributions if score < 0],
        key=lambda x: x[1],
        reverse=True,
    )[:top_k]

    return {
        "real_signals": [
            {"term": term, "impact": round(score, 4)} for term, score in real_signals
        ],
        "fake_signals": [
            {"term": term, "impact": round(score, 4)} for term, score in fake_signals
        ],
    }


def predict_news(raw_text: str) -> Dict[str, Any]:
    """Run real ML classification on submitted news text and return structured prediction."""
    start = time.perf_counter()

    text = validate_news_text(raw_text)
    model, vectorizer, _ = load_artifacts()

    cleaned = clean_text(text)
    if len(cleaned.split()) < 2:
        raise InputValidationError(
            "After removing punctuation and common stopwords, too few informative tokens remain. "
            "Please enter a more descriptive news headline or article."
        )

    features = vectorizer.transform([cleaned])
    if features.nnz == 0:
        raise InputValidationError(
            "None of the terms in this text matched the model vocabulary. "
            "Please provide a longer English news excerpt."
        )

    if not hasattr(model, "predict_proba"):
        raise ModelNotAvailableError(
            "Loaded classifier does not support probability estimation."
        )

    probabilities = model.predict_proba(features)[0]
    classes = list(model.classes_)
    fake_idx = classes.index(0)
    real_idx = classes.index(1)

    prob_fake = float(probabilities[fake_idx])
    prob_real = float(probabilities[real_idx])

    predicted_class = 1 if prob_real >= prob_fake else 0
    prediction_label = "REAL NEWS" if predicted_class == 1 else "FAKE NEWS"
    confidence = max(prob_real, prob_fake)
    is_low_confidence = confidence < config.LOW_CONFIDENCE_THRESHOLD

    influences = _extract_document_influences(features, vectorizer, model)

    if is_low_confidence:
        explanation = (
            f"The classifier leaned slightly toward {prediction_label} with {confidence * 100:.1f}% "
            f"model confidence, which falls below the {config.LOW_CONFIDENCE_THRESHOLD * 100:.0f}% "
            "clarity threshold. Mixed linguistic patterns were detected; independent verification is strongly advised."
        )
    elif predicted_class == 1:
        explanation = (
            f"Based on TF-IDF lexical and n-gram patterns learned from the training corpus, "
            f"the model assigned a {confidence * 100:.1f}% confidence score to REAL NEWS. "
            "This reflects writing style similarity to factual reporting, not independent fact verification."
        )
    else:
        explanation = (
            f"Based on TF-IDF lexical and n-gram patterns learned from the training corpus, "
            f"the model assigned a {confidence * 100:.1f}% confidence score to FAKE NEWS. "
            "This indicates stylistic similarity to misinformation patterns and should be independently verified."
        )

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    return {
        "prediction": prediction_label,
        "prediction_code": "REAL" if predicted_class == 1 else "FAKE",
        "confidence": round(confidence * 100, 2),
        "probabilities": {
            "REAL": round(prob_real * 100, 2),
            "FAKE": round(prob_fake * 100, 2),
        },
        "is_low_confidence": is_low_confidence,
        "low_confidence_threshold": round(config.LOW_CONFIDENCE_THRESHOLD * 100, 1),
        "explanation": explanation,
        "top_influences": influences,
        "processed_token_count": len(cleaned.split()),
        "matched_vocabulary_terms": int(features.nnz),
        "processing_time_ms": elapsed_ms,
    }
