"""Linguistic pattern and suspicious indicator analysis for TruthLens AI.

Important: Detected indicators highlight stylistic patterns often seen in
sensationalized or manipulative writing. They are NEVER proof that an article
is factually false and do not override the machine learning classifier.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from utils.statistics import count_uppercase_words, WORD_PATTERN


SENSATIONAL_TERMS = (
    "shocking", "bombshell", "unbelievable", "miracle", "mind-blowing",
    "mind blowing", "exposed", "cover-up", "coverup", "outrageous",
    "insane", "explosive", "earth-shattering", "jaw-dropping",
    "catastrophic", "horrifying", "scandalous", "terrifying",
    "banned", "censored", "stunning", "shattering", "bizarre",
)

MANIPULATIVE_URGENT_PHRASES = (
    "breaking", "urgent", "act now", "share before", "deleted soon",
    "before it is deleted", "before it's deleted", "must watch", "must read",
    "wake up", "they don't want you to know", "won't tell you",
    "mainstream media", "spread the word", "before it's too late",
    "red alert", "you won't believe", "what they are hiding",
)

UNVERIFIED_ABSOLUTE_CLAIMS = (
    "100% proven", "undeniable proof", "everyone knows", "total hoax",
    "completely fake", "secretly confirmed", "anonymous insider",
    "guaranteed", "irrefutable", "undisputed fact", "exposed the truth",
    "secret plan", "deep state", "rigged",
)

ATTRIBUTION_MARKERS = (
    "according to", "reported by", "said in a statement", "spokesperson",
    "officials said", "study published", "researchers found", "data from",
    "university", "department of", "ministry", "percent", "agency",
    "interview", "court filing", "press release",
)


def _find_matching_phrases(lower_text: str, phrases: tuple[str, ...]) -> List[str]:
    """Find distinct phrases present in lower_text respecting word boundaries."""
    matches: List[str] = []
    for phrase in phrases:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, lower_text):
            matches.append(phrase)
    return matches


def analyze_linguistic_indicators(text: str) -> Dict[str, Any]:
    """Inspect news text for stylistic indicators commonly associated with sensationalism."""
    lower_text = text.lower()
    words = WORD_PATTERN.findall(text)
    total_words = max(len(words), 1)
    indicators: List[Dict[str, Any]] = []

    # 1. Sensational wording
    sensational_hits = _find_matching_phrases(lower_text, SENSATIONAL_TERMS)
    if sensational_hits:
        severity = "high" if len(sensational_hits) >= 3 else "medium" if len(sensational_hits) == 2 else "low"
        indicators.append({
            "type": "sensational_wording",
            "label": "Sensationalist Language",
            "severity": severity,
            "count": len(sensational_hits),
            "matches": sensational_hits[:8],
            "explanation": (
                f"Detected {len(sensational_hits)} sensationalist term(s) "
                f"({', '.join(sensational_hits[:5])}). Emotionally charged adjectives are "
                "frequently used to attract clicks rather than report neutrally."
            ),
        })

    # 2. Urgent or emotionally manipulative framing
    urgent_hits = _find_matching_phrases(lower_text, MANIPULATIVE_URGENT_PHRASES)
    if urgent_hits:
        severity = "high" if len(urgent_hits) >= 2 else "medium"
        indicators.append({
            "type": "manipulative_urgency",
            "label": "Urgent / Manipulative Framing",
            "severity": severity,
            "count": len(urgent_hits),
            "matches": urgent_hits[:8],
            "explanation": (
                f"Detected {len(urgent_hits)} urgency or call-to-action phrase(s) "
                f"({', '.join(urgent_hits[:5])}). Pressure to share quickly or distrust "
                "conventional sources can indicate manipulative framing."
            ),
        })

    # 3. Unusual capitalization
    upper_count = count_uppercase_words(text)
    upper_ratio = upper_count / total_words
    if upper_count >= 3 or (total_words >= 8 and upper_ratio >= 0.15):
        severity = "high" if upper_count >= 6 or upper_ratio >= 0.25 else "medium"
        indicators.append({
            "type": "unusual_capitalization",
            "label": "Unusual Capitalization",
            "severity": severity,
            "count": upper_count,
            "matches": [f"{upper_count} all-caps words ({upper_ratio * 100:.1f}%)"],
            "explanation": (
                f"Found {upper_count} non-acronym uppercase word(s). "
                "Heavy use of ALL CAPS is uncommon in standard editorial journalism."
            ),
        })

    # 4. Excessive punctuation
    exclamations = text.count("!")
    questions = text.count("?")
    repeated_punct = len(re.findall(r"[!?]{2,}", text))
    if exclamations >= 2 or repeated_punct >= 1 or (exclamations + questions) >= 4:
        severity = "high" if repeated_punct >= 1 or exclamations >= 4 else "medium"
        indicators.append({
            "type": "excessive_punctuation",
            "label": "Excessive Punctuation",
            "severity": severity,
            "count": exclamations + repeated_punct,
            "matches": [f"{exclamations} '!'", f"{questions} '?'", f"{repeated_punct} repeated marks"],
            "explanation": (
                f"Observed {exclamations} exclamation mark(s) and {repeated_punct} repeated "
                "punctuation sequence(s). Objective news reporting rarely relies on emphatic punctuation."
            ),
        })

    # 5. Strong claims without supporting attribution
    claim_hits = _find_matching_phrases(lower_text, UNVERIFIED_ABSOLUTE_CLAIMS)
    attribution_hits = _find_matching_phrases(lower_text, ATTRIBUTION_MARKERS)
    if claim_hits or (total_words >= 35 and len(attribution_hits) == 0 and (sensational_hits or urgent_hits)):
        if claim_hits and not attribution_hits:
            severity = "high"
            explanation = (
                f"Found strong/absolute claim phrasing ({', '.join(claim_hits[:4])}) "
                "without clear source attribution markers (e.g., named studies, officials, or agencies)."
            )
        elif claim_hits:
            severity = "medium"
            explanation = (
                f"Found strong absolute phrasing ({', '.join(claim_hits[:4])}). "
                "Verify whether quoted sources substantiate these sweeping claims."
            )
        else:
            severity = "low"
            explanation = (
                "No explicit attribution markers (e.g., 'according to', named institutions, or data citations) "
                "were detected alongside heightened emotional framing."
            )
        indicators.append({
            "type": "unsupported_strong_claims",
            "label": "Strong Claims / Low Attribution",
            "severity": severity,
            "count": max(len(claim_hits), 1),
            "matches": claim_hits[:6] if claim_hits else ["No explicit attribution markers"],
            "explanation": explanation,
        })

    return {
        "indicator_count": len(indicators),
        "indicators": indicators,
        "note": (
            "Linguistic indicators highlight stylistic signals only and do not verify factual truth. "
            "The primary classification is produced independently by the trained ML model."
        ),
    }
