"""Text statistics computation for TruthLens AI."""

from __future__ import annotations

import re
from typing import Any, Dict


WORD_PATTERN = re.compile(r"\b[\w']+\b")
SENTENCE_SPLIT_PATTERN = re.compile(r"[.!?]+(?:\s+|$)")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

COMMON_ACRONYMS = frozenset({
    "US", "USA", "UK", "UN", "EU", "NATO", "WHO", "CDC", "FDA", "FBI", "CIA",
    "DOJ", "NASA", "GDP", "CEO", "CFO", "AI", "IT", "TV", "AM", "PM", "UTC",
    "GMT", "COVID", "BBC", "CNN", "NPR", "AP", "NYT", "GOP", "SEC", "IMF",
})


def count_uppercase_words(text: str) -> int:
    """Count all-uppercase words of length >= 2, excluding standard acronyms."""
    tokens = WORD_PATTERN.findall(text)
    count = 0
    for token in tokens:
        alpha_only = re.sub(r"[^A-Za-z]", "", token)
        if len(alpha_only) >= 2 and alpha_only.isupper() and alpha_only not in COMMON_ACRONYMS:
            count += 1
    return count


def compute_text_statistics(text: str, suspicious_indicator_count: int = 0) -> Dict[str, Any]:
    """Compute structural and surface-level statistics for a news text."""
    stripped = text.strip()
    url_matches = URL_PATTERN.findall(stripped)
    url_count = len(url_matches)
    # Mask URLs before sentence/punctuation counting so query params (?id=1) are not miscounted
    text_no_urls = URL_PATTERN.sub(" urltoken ", stripped)

    words = WORD_PATTERN.findall(stripped)
    total_words = len(words)
    total_characters = len(stripped)

    sentences = [s.strip() for s in SENTENCE_SPLIT_PATTERN.split(text_no_urls) if s.strip()]
    sentence_count = max(len(sentences), 1) if stripped else 0
    avg_sentence_length = round(total_words / sentence_count, 1) if sentence_count > 0 else 0.0

    uppercase_word_count = count_uppercase_words(text_no_urls)
    exclamation_count = text_no_urls.count("!")
    question_count = text_no_urls.count("?")

    return {
        "total_words": total_words,
        "total_characters": total_characters,
        "sentence_count": sentence_count,
        "avg_sentence_length": avg_sentence_length,
        "uppercase_word_count": uppercase_word_count,
        "exclamation_count": exclamation_count,
        "question_count": question_count,
        "url_count": url_count,
        "suspicious_indicator_count": suspicious_indicator_count,
    }
