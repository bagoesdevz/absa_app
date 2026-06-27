from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .config import (
    ASPECT_KEYWORDS,
    NEGATIVE_WORDS,
    POSITIVE_WORDS,
    SLANG_MAP,
    STOPWORDS_ID,
)


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
NON_WORD_PATTERN = re.compile(r"[^a-zA-Z0-9\s]+")
REPEATED_CHAR_PATTERN = re.compile(r"([a-z])\1{2,}", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class AspectSentiment:
    aspect: str
    sentiment: str
    confidence_score: float
    keywords_detected: list[str]
    cleaned_text: str


def anonymize_reviewer(value: str | None) -> str:
    raw = (value or "anonymous").strip().lower().encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def normalize_slang(text: str) -> str:
    tokens = text.split()
    normalized = [SLANG_MAP.get(token, token) for token in tokens]
    return " ".join(normalized)


def clean_text(text: str | None, remove_stopwords: bool = False) -> str:
    text = (text or "").lower()
    text = URL_PATTERN.sub(" ", text)
    text = REPEATED_CHAR_PATTERN.sub(r"\1\1", text)
    text = NON_WORD_PATTERN.sub(" ", text)
    text = normalize_slang(text)
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    if remove_stopwords:
        tokens = [token for token in text.split() if token not in STOPWORDS_ID]
        text = " ".join(tokens)

    return text


def detect_aspects(text: str) -> dict[str, list[str]]:
    cleaned = clean_text(text)
    matches: dict[str, list[str]] = {}
    haystack = f" {cleaned} "
    for aspect, keywords in ASPECT_KEYWORDS.items():
        found = []
        for keyword in keywords:
            normalized_keyword = clean_text(keyword)
            if f" {normalized_keyword} " in haystack:
                found.append(keyword)
        if found:
            matches[aspect] = sorted(set(found))

    if not matches:
        matches["General Service"] = []
    return matches


def score_sentiment(text: str, rating: int | float | None = None) -> tuple[str, float]:
    cleaned = clean_text(text)
    haystack = f" {cleaned} "
    positive_score = sum(1 for word in POSITIVE_WORDS if f" {word} " in haystack)
    negative_score = sum(1 for word in NEGATIVE_WORDS if f" {word} " in haystack)

    if "tidak" in cleaned:
        for word in POSITIVE_WORDS:
            if f" tidak {word} " in haystack:
                negative_score += 2
                positive_score = max(0, positive_score - 1)

    if rating is not None:
        try:
            rating_value = float(rating)
        except (TypeError, ValueError):
            rating_value = 0
        if rating_value >= 4:
            positive_score += 1
        elif 0 < rating_value <= 2:
            negative_score += 1

    total = positive_score + negative_score
    if total == 0:
        return "netral", 0.55
    if positive_score > negative_score:
        margin = positive_score - negative_score
        return "positif", min(0.95, 0.6 + (margin / (total + 2)))
    if negative_score > positive_score:
        margin = negative_score - positive_score
        return "negatif", min(0.95, 0.6 + (margin / (total + 2)))
    return "netral", 0.6


def analyze_review(text: str, rating: int | float | None = None) -> list[AspectSentiment]:
    cleaned = clean_text(text, remove_stopwords=True)
    sentiment, confidence = score_sentiment(text, rating)
    aspects = detect_aspects(text)
    return [
        AspectSentiment(
            aspect=aspect,
            sentiment=sentiment,
            confidence_score=confidence,
            keywords_detected=keywords,
            cleaned_text=cleaned,
        )
        for aspect, keywords in aspects.items()
    ]

