"""Integration tests for TruthLens AI Flask backend endpoints."""

from pathlib import Path
import sys

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import app as flask_app_module  # noqa: E402
import config  # noqa: E402
from ml import predict  # noqa: E402


@pytest.fixture
def client():
    predict.clear_model_cache()
    app = flask_app_module.create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_index_serves_html_and_security_headers(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"TruthLens AI" in resp.data
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["model_available"] is True


def test_model_info_endpoint(client):
    resp = client.get("/api/model-info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["model"]["metrics"]["accuracy"] > 0.85
    assert data["model"]["training_records"] > 1000


def test_statistics_endpoint(client):
    resp = client.get("/api/statistics")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["limits"]["min_text_length"] == config.MIN_TEXT_LENGTH


def test_analyze_endpoint_success(client):
    resp = client.post(
        "/api/analyze",
        json={
            "headline": "Treasury Department Releases Quarterly Economic Outlook",
            "text": (
                "Officials at the Treasury Department reported steady employment gains "
                "and moderate consumer spending growth across the first quarter, "
                "according to economic data published in Washington on Tuesday."
            ),
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["prediction"] in {"REAL NEWS", "FAKE NEWS"}
    assert "statistics" in data
    assert "linguistic_analysis" in data
    assert "disclaimer" in data


def test_analyze_endpoint_validation_errors(client):
    # Empty body / short text
    resp_short = client.post("/api/analyze", json={"headline": "", "text": "too short"})
    assert resp_short.status_code == 400
    assert resp_short.get_json()["error_code"] == "VALIDATION_ERROR"

    # Malformed JSON
    resp_bad_json = client.post("/api/analyze", data="not-json", content_type="application/json")
    assert resp_bad_json.status_code == 400

    # Wrong types
    resp_bad_type = client.post("/api/analyze", json={"headline": 123, "text": ["bad"]})
    assert resp_bad_type.status_code == 400


def test_analyze_handles_missing_model_cleanly(client, monkeypatch, tmp_path):
    predict.clear_model_cache()
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(config, "VECTORIZER_PATH", tmp_path / "missing_vec.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "missing_metrics.json")

    resp = client.post(
        "/api/analyze",
        json={
            "headline": "Central Bank Policy Update",
            "text": "Policymakers announced updated quarterly guidance following board deliberations today.",
        },
    )
    assert resp.status_code == 503
    data = resp.get_json()
    assert data["error_code"] == "MODEL_NOT_AVAILABLE"
    predict.clear_model_cache()


def test_unknown_api_route_returns_404_json(client):
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404
    assert resp.get_json()["error_code"] == "NOT_FOUND"


def test_analyze_security_xss_and_edge_payloads(client):
    # XSS payloads treated strictly as text in JSON, never raw HTML
    xss_payload = "<script>alert('test')</script> <img src=x onerror=alert(1)> Central bank officials released quarterly inflation figures on Wednesday."
    resp_xss = client.post("/api/analyze", json={"headline": "<script>alert(1)</script> Policy Update", "text": xss_payload})
    assert resp_xss.status_code == 200
    assert resp_xss.content_type.startswith("application/json")
    assert resp_xss.get_json()["status"] == "success"

    # Null values rejected cleanly
    resp_null = client.post("/api/analyze", json={"headline": None, "text": None})
    assert resp_null.status_code == 400

    # Empty object (missing text/headline) rejected cleanly
    resp_empty_obj = client.post("/api/analyze", json={})
    assert resp_empty_obj.status_code == 400

    # Missing text field but valid headline works
    resp_headline_only = client.post("/api/analyze", json={"headline": "Federal policymakers voted on Tuesday to approve updated transit funding"})
    assert resp_headline_only.status_code == 200

    # Unexpected content-type rejected cleanly
    resp_plain = client.post("/api/analyze", data="Plain text payload", content_type="text/plain")
    assert resp_plain.status_code == 400

    # Oversized text > MAX_TEXT_LENGTH rejected cleanly with 400
    resp_long_text = client.post("/api/analyze", json={"text": "word " * 6000})
    assert resp_long_text.status_code == 400

    # Oversized HTTP payload > MAX_REQUEST_BYTES rejected with 413
    resp_huge = client.post("/api/analyze", json={"text": "a" * (config.MAX_REQUEST_BYTES + 1024)})
    assert resp_huge.status_code == 413


def test_missing_model_info_returns_503(client, monkeypatch, tmp_path):
    predict.clear_model_cache()
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.joblib")
    monkeypatch.setattr(config, "VECTORIZER_PATH", tmp_path / "missing_vec.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "missing_metrics.json")

    resp = client.get("/api/model-info")
    assert resp.status_code == 503
    assert resp.get_json()["error_code"] == "MODEL_NOT_AVAILABLE"
    predict.clear_model_cache()

