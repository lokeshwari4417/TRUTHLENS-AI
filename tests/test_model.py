"""Unit tests for trained ML model loading and prediction pipeline."""

from pathlib import Path
import sys

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from ml import predict  # noqa: E402


def test_model_artifacts_exist_and_load():
    assert predict.is_model_available(), "Model must be trained before running model tests."
    model, vectorizer, metadata = predict.load_artifacts()
    assert model is not None
    assert vectorizer is not None
    assert metadata["metrics"]["accuracy"] > 0.85


def test_predict_real_news():
    sample_real = (
        "Federal Reserve officials voted Wednesday to keep the benchmark interest rate "
        "steady after quarterly inflation data showed consumer prices moderating in line "
        "with central bank forecasts, according to a policy statement released in Washington."
    )
    result = predict.predict_news(sample_real)
    assert result["prediction"] == "REAL NEWS"
    assert result["prediction_code"] == "REAL"
    assert 0.0 <= result["confidence"] <= 100.0
    assert result["probabilities"]["REAL"] + result["probabilities"]["FAKE"] == pytest.approx(100.0, abs=0.2)


def test_predict_fake_news():
    sample_fake = (
        "SHOCKING BOMBSHELL! Mainstream media refuses to report what anonymous insiders "
        "just leaked about a secret globalist plot! Share this alert before it gets deleted!! "
        "Everyone knows the entire system is rigged and officials are panicking right now!"
    )
    result = predict.predict_news(sample_fake)
    assert result["prediction"] == "FAKE NEWS"
    assert result["prediction_code"] == "FAKE"
    assert 0.0 <= result["confidence"] <= 100.0


@pytest.mark.parametrize("bad_input", ["", "   ", "Too short.", "One two three"])
def test_predict_rejects_empty_and_short_inputs(bad_input):
    with pytest.raises(predict.InputValidationError):
        predict.predict_news(bad_input)


def test_predict_rejects_non_string_and_oversized_input():
    with pytest.raises(predict.InputValidationError):
        predict.predict_news(12345)  # type: ignore[arg-type]

    oversized = "word " * (config.MAX_TEXT_LENGTH // 4)
    with pytest.raises(predict.InputValidationError):
        predict.predict_news(oversized)


def test_missing_model_files_raises_clear_error(monkeypatch, tmp_path):
    predict.clear_model_cache()
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing_model.joblib")
    monkeypatch.setattr(config, "VECTORIZER_PATH", tmp_path / "missing_vec.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", tmp_path / "missing_metrics.json")

    assert not predict.is_model_available()
    with pytest.raises(predict.ModelNotAvailableError):
        predict.predict_news(
            "Central bank policymakers released a detailed monetary stability update today."
        )
    predict.clear_model_cache()


@pytest.mark.parametrize(
    "case_name,sample_text",
    [
        ("short_headline", "Central bank keeps interest rates unchanged this quarter"),
        ("long_article", ("Central bank officials reviewed quarterly inflation and labor market indicators in Washington on Wednesday. " * 150)),
        ("neutral_news", "Municipal transit planners released an updated schedule for regional rail maintenance next month."),
        ("emotional_news", "Outrageous betrayal!! Citizens furious as shocking secret cover-up is exposed today!!"),
        ("numbers_news", "Exports rose 4.7 percent to 128.4 billion dollars in Q3 2025, trade ministry figures showed."),
        ("urls_news", "Read the full policy briefing at https://example.gov/report and https://data.example.org/2025 today."),
        ("special_chars", "Market volatility (~3.2%) prompted urgent talks @ Treasury; analysts noted 'mixed signals' & caution!"),
        ("unicode_news", "European ministers in Zürich & Montréal discussed €12B green bonds — citing resilient growth."),
    ],
)
def test_predict_handles_diverse_unseen_inputs(case_name, sample_text):
    result = predict.predict_news(sample_text)
    assert result["prediction"] in {"REAL NEWS", "FAKE NEWS"}, case_name
    assert 0.0 <= result["confidence"] <= 100.0
    expected_code = "REAL" if result["prediction"] == "REAL NEWS" else "FAKE"
    assert result["prediction_code"] == expected_code
    assert result["probabilities"][expected_code] >= result["probabilities"]["FAKE" if expected_code == "REAL" else "REAL"]

