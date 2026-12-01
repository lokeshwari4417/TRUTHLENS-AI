"""NLP text preprocessing and dataset loading for TruthLens AI."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Tuple

import pandas as pd

import config


# Preserves negation words so linguistic sentiment/modality isn't lost
NEGATION_WORDS = frozenset({
    "no", "not", "nor", "never", "neither", "none", "nothing", "nowhere",
    "hardly", "scarcely", "barely", "don", "don't", "doesn", "doesn't",
    "didn", "didn't", "won", "won't", "wouldn", "wouldn't", "shouldn",
    "shouldn't", "couldn", "couldn't", "can", "cannot", "isn", "isn't",
    "aren", "aren't", "wasn", "wasn't", "weren", "weren't", "haven",
    "haven't", "hasn", "hasn't", "hadn", "hadn't",
})

# Built-in fallback English stopwords (matches standard NLTK list minus negations)
FALLBACK_STOPWORDS = frozenset({
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "you're", "you've", "you'll", "you'd", "your", "yours", "yourself",
    "yourselves", "he", "him", "his", "himself", "she", "she's", "her",
    "hers", "herself", "it", "it's", "its", "itself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom",
    "this", "that", "that'll", "these", "those", "am", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "having",
    "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "will", "just", "should", "should've", "now", "d", "ll",
    "m", "o", "re", "ve", "y", "ain", "ma", "mightn", "mustn", "needn",
    "shan",
})

_STOPWORDS_CACHE: frozenset[str] | None = None

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Strip wire-service dateline prefixes such as "WASHINGTON (Reuters) - " and wire tag to prevent source-tag leakage
DATELINE_PATTERN = re.compile(
    r"(?:^|\s)(?:[A-Za-z][A-Za-z\s.,/'-]{1,40}\s+)?\(\s*reuters\s*\)\s*[-–—:]?\s*",
    re.IGNORECASE,
)
WIRE_TAG_PATTERN = re.compile(r"\breuters\b", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
NON_WORD_PATTERN = re.compile(r"[^a-z0-9'\s]")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def get_stopwords() -> frozenset[str]:
    """Return English stopwords with negations preserved, using NLTK if available."""
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is not None:
        return _STOPWORDS_CACHE

    words = set(FALLBACK_STOPWORDS)
    try:
        from nltk.corpus import stopwords as nltk_stopwords

        words = set(nltk_stopwords.words("english"))
    except Exception:
        # Use built-in fallback list cleanly if NLTK corpus isn't downloaded
        pass

    _STOPWORDS_CACHE = frozenset(words - NEGATION_WORDS)
    return _STOPWORDS_CACHE


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Clean and normalize news text for TF-IDF feature extraction.

    Preserves negation words and replaces URLs with a normalized token so
    meaningful linguistic cues remain intact without leaking raw domains.
    """
    if not isinstance(text, str):
        return ""

    normalized = unicodedata.normalize("NFKD", html.unescape(text))
    # Strip combining diacritics so accented Latin words (e.g. Café -> cafe) don't get truncated
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    normalized = DATELINE_PATTERN.sub(" ", normalized)
    normalized = WIRE_TAG_PATTERN.sub(" ", normalized)
    normalized = HTML_TAG_PATTERN.sub(" ", normalized)
    normalized = URL_PATTERN.sub(" urltoken ", normalized)
    normalized = EMAIL_PATTERN.sub(" emailtoken ", normalized)
    normalized = normalized.lower()

    # Normalize smart quotes and remove stray punctuation while keeping internal apostrophes
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = NON_WORD_PATTERN.sub(" ", normalized)
    normalized = re.sub(r"(?<!\w)'|'(?!\w)", " ", normalized)
    normalized = MULTI_SPACE_PATTERN.sub(" ", normalized).strip()

    if not normalized:
        return ""

    if remove_stopwords:
        stop_words = get_stopwords()
        tokens = [
            tok for tok in normalized.split()
            if tok not in stop_words and len(tok) > 1
        ]
        return " ".join(tokens)

    return normalized


def normalize_label(raw_label: object) -> int | None:
    """Normalize dataset labels to 1 (REAL) or 0 (FAKE)."""
    if pd.isna(raw_label):
        return None
    if isinstance(raw_label, (int, float)):
        val = int(raw_label)
        if val in (0, 1):
            return val
    text = str(raw_label).strip().lower()
    if text in {"real", "true", "1", "reliable", "genuine"}:
        return 1
    if text in {"fake", "false", "0", "unreliable", "hoax"}:
        return 0
    return None


def load_dataset() -> Tuple[pd.DataFrame, str]:
    """Load and clean the configured public fake news dataset.

    Supports either:
      1. ISOT split files: dataset/True.csv and dataset/Fake.csv
      2. Combined CSV: dataset/fake_or_real_news.csv with text and label columns

    Returns:
        Tuple of (cleaned DataFrame with columns ['raw_text', 'clean_text', 'label'],
        dataset_name).
    """
    if config.TRUE_CSV_PATH.exists() and config.FAKE_CSV_PATH.exists():
        true_df = pd.read_csv(config.TRUE_CSV_PATH)
        fake_df = pd.read_csv(config.FAKE_CSV_PATH)
        true_df["label"] = 1
        fake_df["label"] = 0
        df = pd.concat([true_df, fake_df], ignore_index=True)
        dataset_name = "ISOT Fake News Dataset (True.csv + Fake.csv)"
    elif config.COMBINED_CSV_PATH.exists():
        df = pd.read_csv(config.COMBINED_CSV_PATH)
        dataset_name = f"Public Fake News Dataset ({config.COMBINED_CSV_PATH.name})"
    else:
        raise FileNotFoundError(
            "Dataset files not found. Expected either:\n"
            f"  - {config.TRUE_CSV_PATH} and {config.FAKE_CSV_PATH}\n"
            f"  - {config.COMBINED_CSV_PATH}\n"
            "Run `python ml/download_dataset.py` or see dataset/README.md for setup instructions."
        )

    # Normalize column names
    df.columns = [str(c).strip().lower() for c in df.columns]

    if "text" not in df.columns:
        raise ValueError("Dataset must contain a 'text' column.")
    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column.")

    df["title"] = df["title"].fillna("").astype(str) if "title" in df.columns else ""
    df["text"] = df["text"].fillna("").astype(str)

    # Combine headline and body text
    df["raw_text"] = (df["title"].str.strip() + " " + df["text"].str.strip()).str.strip()
    df["label"] = df["label"].apply(normalize_label)

    # Drop missing labels or empty/very short rows
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df = df[df["raw_text"].str.len() >= config.MIN_TEXT_LENGTH].copy()

    # Preprocess text and deduplicate on cleaned text to prevent train/test leakage
    df["clean_text"] = df["raw_text"].apply(clean_text)
    df = df[df["clean_text"].str.split().str.len() >= 3].copy()
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

    return df[["raw_text", "clean_text", "label"]], dataset_name
