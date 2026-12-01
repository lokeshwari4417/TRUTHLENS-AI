"""Unit tests for NLP preprocessing, text statistics, and linguistic analysis."""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ml.preprocess import clean_text, normalize_label  # noqa: E402
from utils.statistics import compute_text_statistics  # noqa: E402
from utils.text_analyzer import analyze_linguistic_indicators  # noqa: E402


def test_clean_text_normalizes_urls_html_and_dateline():
    raw = "WASHINGTON (Reuters) - <p>Officials visited https://example.com/report &amp; confirmed the policy.</p>"
    cleaned = clean_text(raw)
    assert "reuters" not in cleaned
    assert "urltoken" in cleaned
    assert "https" not in cleaned
    assert "<p>" not in cleaned
    assert "officials" in cleaned
    assert "confirmed" in cleaned


def test_clean_text_preserves_negations():
    cleaned = clean_text("The ministry did not approve the proposal and never issued a statement.")
    assert "not" in cleaned.split()
    assert "never" in cleaned.split()


def test_clean_text_handles_empty_and_non_string():
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_normalize_label_variants():
    assert normalize_label("REAL") == 1
    assert normalize_label("True") == 1
    assert normalize_label(1) == 1
    assert normalize_label("FAKE") == 0
    assert normalize_label("false") == 0
    assert normalize_label(0) == 0
    assert normalize_label("unknown") is None


def test_compute_text_statistics():
    text = (
        "BREAKING news! Officials announced new GDP data today. "
        "Read more at https://example.org/news?id=1 right now?"
    )
    stats = compute_text_statistics(text, suspicious_indicator_count=2)
    assert stats["total_words"] >= 12
    assert stats["total_characters"] == len(text)
    assert stats["sentence_count"] == 3
    assert stats["uppercase_word_count"] == 1  # BREAKING counted, GDP excluded as common acronym
    assert stats["exclamation_count"] == 1
    assert stats["question_count"] == 1
    assert stats["url_count"] == 1
    assert stats["suspicious_indicator_count"] == 2


def test_analyze_linguistic_indicators_detects_sensational_patterns():
    sensational_text = (
        "SHOCKING BOMBSHELL!! Everyone knows this 100% proven cover-up! "
        "WAKE UP and SHARE BEFORE this is deleted soon!!"
    )
    result = analyze_linguistic_indicators(sensational_text)
    assert result["indicator_count"] >= 3
    types = {ind["type"] for ind in result["indicators"]}
    assert "sensational_wording" in types
    assert "excessive_punctuation" in types
    assert "manipulative_urgency" in types


def test_analyze_linguistic_indicators_neutral_text():
    neutral = (
        "According to a quarterly report released by the ministry on Tuesday, "
        "industrial output rose by two percent compared with the previous year."
    )
    result = analyze_linguistic_indicators(neutral)
    assert result["indicator_count"] == 0


def test_clean_text_handles_unicode_special_chars_numbers_and_long_text():
    unicode_text = "Café owners in Zürich — facing €50M in taxes — met officials #economy @city 12345!"
    cleaned = clean_text(unicode_text)
    assert "cafe" in cleaned
    assert "zurich" in cleaned
    assert "50m" in cleaned
    assert "12345" in cleaned

    long_text = "Officials published quarterly economic growth figures today. " * 350
    cleaned_long = clean_text(long_text)
    assert len(cleaned_long) > 1000
    assert "officials" in cleaned_long

