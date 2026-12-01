"""Flask backend application for TruthLens AI – Intelligent Fake News Detection System."""

from __future__ import annotations

from datetime import datetime, timezone
import uuid
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request

import config
from ml.predict import (
    InputValidationError,
    ModelNotAvailableError,
    get_model_info,
    is_model_available,
    predict_news,
)
from utils.statistics import compute_text_statistics
from utils.text_analyzer import analyze_linguistic_indicators


DISCLAIMER_TEXT = (
    "TruthLens AI performs statistical NLP text classification based on patterns learned "
    "from its training dataset. Predictions reflect model confidence in stylistic similarity, "
    "not objective fact verification. Always corroborate important claims with primary sources "
    "and independent fact-checking organizations."
)


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_REQUEST_BYTES
    app.config["JSON_SORT_KEYS"] = False

    @app.after_request
    def apply_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.route("/", methods=["GET"])
    def index():
        """Serve the main single-page application."""
        return render_template(
            "index.html",
            app_name=config.APP_NAME,
            min_length=config.MIN_TEXT_LENGTH,
            max_length=config.MAX_TEXT_LENGTH,
        )

    @app.route("/api/health", methods=["GET"])
    def health():
        """Check application status and ML model availability."""
        model_ready = is_model_available()
        return jsonify({
            "status": "ok" if model_ready else "degraded",
            "app_name": config.APP_NAME,
            "version": config.APP_VERSION,
            "model_available": model_ready,
            "message": (
                "Application and trained ML model are ready."
                if model_ready
                else "Application is running, but trained model files are missing. Run `python ml/train_model.py`."
            ),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }), 200

    @app.route("/api/model-info", methods=["GET"])
    def model_info():
        """Return actual trained model metadata and evaluation metrics."""
        try:
            info = get_model_info()
            return jsonify({
                "status": "success",
                "model_available": True,
                "model": info,
                "disclaimer": DISCLAIMER_TEXT,
            }), 200
        except ModelNotAvailableError:
            return jsonify({
                "status": "error",
                "error_code": "MODEL_NOT_AVAILABLE",
                "model_available": False,
                "message": (
                    "Trained model artifacts are not available. "
                    "Please prepare the dataset and run `python ml/train_model.py`."
                ),
            }), 503
        except Exception:
            return jsonify({
                "status": "error",
                "error_code": "INTERNAL_ERROR",
                "message": "Unable to retrieve model metadata right now.",
            }), 500

    @app.route("/api/statistics", methods=["GET"])
    def api_statistics():
        """Return system configuration limits and model summary metrics."""
        payload: Dict[str, Any] = {
            "status": "success",
            "limits": {
                "min_text_length": config.MIN_TEXT_LENGTH,
                "min_word_count": config.MIN_WORD_COUNT,
                "max_text_length": config.MAX_TEXT_LENGTH,
                "low_confidence_threshold": round(config.LOW_CONFIDENCE_THRESHOLD * 100, 1),
            },
            "model_available": is_model_available(),
        }

        if payload["model_available"]:
            try:
                info = get_model_info()
                payload["model_summary"] = {
                    "model_name": info.get("model_name"),
                    "dataset_name": info.get("dataset_name"),
                    "training_date": info.get("training_date"),
                    "training_records": info.get("training_records"),
                    "testing_records": info.get("testing_records"),
                    "metrics": info.get("metrics"),
                }
            except Exception:
                payload["model_summary"] = None

        return jsonify(payload), 200

    @app.route("/api/analyze", methods=["POST"])
    def analyze():
        """Analyze submitted news headline/article using the trained ML pipeline."""
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({
                "status": "error",
                "error_code": "INVALID_JSON",
                "message": "Request body must be valid JSON.",
            }), 400

        headline = data.get("headline", "")
        article_text = data.get("text", "")

        if not isinstance(headline, str) or not isinstance(article_text, str):
            return jsonify({
                "status": "error",
                "error_code": "INVALID_INPUT",
                "message": "Headline and article text must be strings.",
            }), 400

        headline_clean = headline.strip()
        article_clean = article_text.strip()

        if headline_clean and article_clean:
            combined_text = f"{headline_clean}\n\n{article_clean}"
        else:
            combined_text = headline_clean or article_clean

        try:
            ml_result = predict_news(combined_text)
            linguistic = analyze_linguistic_indicators(combined_text)
            stats = compute_text_statistics(
                combined_text,
                suspicious_indicator_count=linguistic["indicator_count"],
            )
            model_meta = get_model_info()

            preview_source = headline_clean if headline_clean else article_clean
            preview = preview_source[:140] + ("..." if len(preview_source) > 140 else "")
            excerpt = combined_text[:600] + ("..." if len(combined_text) > 600 else "")

            return jsonify({
                "status": "success",
                "analysis_id": f"tl-{uuid.uuid4().hex[:10]}",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "headline": headline_clean,
                "preview": preview,
                "text_excerpt": excerpt,
                "prediction": ml_result["prediction"],
                "prediction_code": ml_result["prediction_code"],
                "confidence": ml_result["confidence"],
                "probabilities": ml_result["probabilities"],
                "is_low_confidence": ml_result["is_low_confidence"],
                "low_confidence_threshold": ml_result["low_confidence_threshold"],
                "explanation": ml_result["explanation"],
                "top_influences": ml_result["top_influences"],
                "processing_time_ms": ml_result["processing_time_ms"],
                "processed_token_count": ml_result["processed_token_count"],
                "matched_vocabulary_terms": ml_result["matched_vocabulary_terms"],
                "statistics": stats,
                "linguistic_analysis": linguistic,
                "model_summary": {
                    "model_name": model_meta.get("model_name"),
                    "algorithm": model_meta.get("algorithm"),
                    "feature_extraction": model_meta.get("feature_extraction"),
                    "dataset_name": model_meta.get("dataset_name"),
                    "accuracy": model_meta.get("metrics", {}).get("accuracy"),
                },
                "disclaimer": DISCLAIMER_TEXT,
            }), 200

        except InputValidationError as exc:
            return jsonify({
                "status": "error",
                "error_code": "VALIDATION_ERROR",
                "message": str(exc),
            }), 400
        except ModelNotAvailableError:
            return jsonify({
                "status": "error",
                "error_code": "MODEL_NOT_AVAILABLE",
                "message": (
                    "The machine learning model is not currently trained or available. "
                    "Please run `python ml/train_model.py` on the server."
                ),
            }), 503
        except Exception:
            return jsonify({
                "status": "error",
                "error_code": "ANALYSIS_FAILED",
                "message": "An unexpected error occurred while analyzing the text.",
            }), 500

    @app.errorhandler(404)
    def handle_404(_err):
        if request.path.startswith("/api/"):
            return jsonify({
                "status": "error",
                "error_code": "NOT_FOUND",
                "message": "The requested API endpoint does not exist.",
            }), 404
        return render_template(
            "index.html",
            app_name=config.APP_NAME,
            min_length=config.MIN_TEXT_LENGTH,
            max_length=config.MAX_TEXT_LENGTH,
        ), 200

    @app.errorhandler(405)
    def handle_405(_err):
        return jsonify({
            "status": "error",
            "error_code": "METHOD_NOT_ALLOWED",
            "message": "HTTP method is not allowed for this endpoint.",
        }), 405

    @app.errorhandler(413)
    def handle_413(_err):
        return jsonify({
            "status": "error",
            "error_code": "PAYLOAD_TOO_LARGE",
            "message": "Submitted request exceeds the maximum allowed payload size.",
        }), 413

    @app.errorhandler(500)
    def handle_500(_err):
        return jsonify({
            "status": "error",
            "error_code": "INTERNAL_ERROR",
            "message": "An unexpected server error occurred.",
        }), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
