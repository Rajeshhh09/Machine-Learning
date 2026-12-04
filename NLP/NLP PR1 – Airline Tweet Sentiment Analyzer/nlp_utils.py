"""Shared text-cleaning and sentiment helpers for the NLP PR1 project."""

import html
import re
import unicodedata
from functools import lru_cache
from typing import Sequence


NEGATION_WORDS = {"no", "not", "nor", "never"}
NEGATION_STOPWORDS = frozenset(NEGATION_WORDS)

POSITIVE_LEXICON = {
    "amazing", "awesome", "best", "comfortable", "easy", "excellent",
    "excited", "enjoy", "enjoyed", "fantastic", "fast", "friendly",
    "good", "great", "happy", "helpful", "impressed", "love", "loved",
    "lovely", "nice", "perfect", "pleased", "smooth", "thanks",
    "thankful", "wonderful", "recommend", "reliable", "safe",
    "satisfied", "superb", "upgrade", "welcome", "on-time",
}

NEGATIVE_LEXICON = {
    "angry", "annoying", "awful", "bad", "cancelled", "canceled",
    "complain", "delay", "delayed", "disappointed", "disappointing",
    "disgusting", "frustrated", "frustrating", "hate", "horrible",
    "lost", "luggage", "misleading", "poor", "problem", "rude",
    "terrible", "tired", "unacceptable", "uncomfortable", "unhappy",
    "worse", "worst", "broken", "crash", "fail", "failed", "late",
    "missed", "nightmare", "overbooked", "slow", "stranded",
}


URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_PATTERN = re.compile(r"(?<!\w)@\w+", re.UNICODE)
HASHTAG_PATTERN = re.compile(r"#([^\W\d_][\w'-]*)", re.UNICODE)
NUMBER_PATTERN = re.compile(r"\b\d+(?:[.,]\d+)*\b", re.UNICODE)
PUNCTUATION_PATTERN = re.compile(r"[^\w\s'-]", re.UNICODE)
WHITESPACE_PATTERN = re.compile(r"\s+", re.UNICODE)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)


def clean_text(text: object) -> str:
    """Normalize one tweet while preserving hashtag words and negations."""
    if text is None:
        return ""

    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = html.unescape(cleaned)
    cleaned = cleaned.lower()
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = MENTION_PATTERN.sub(" ", cleaned)
    cleaned = HASHTAG_PATTERN.sub(r"\1", cleaned)
    cleaned = NUMBER_PATTERN.sub(" ", cleaned)
    cleaned = EMOJI_PATTERN.sub(" ", cleaned)
    cleaned = PUNCTUATION_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def tokenize_clean_text(text: object) -> list[str]:
    """Clean text and return whitespace-delimited tokens."""
    return clean_text(text).split()


def heuristic_sentiment(text):
    """
    Return negative, neutral, or positive using domain-specific lexicons.

    Negative and positive words receive a score. If a negation word appears
    within the previous two tokens, the polarity of the lexicon word is flipped.
    """
    tokens = tokenize_clean_text(text)
    positive_score = 0
    negative_score = 0

    for index, token in enumerate(tokens):
        previous_tokens = tokens[max(0, index - 2):index]
        negated = any(word in NEGATION_WORDS for word in previous_tokens)

        if token in POSITIVE_LEXICON:
            if negated:
                negative_score += 1
            else:
                positive_score += 1
        elif token in NEGATIVE_LEXICON:
            if negated:
                positive_score += 1
            else:
                negative_score += 1

    if positive_score > negative_score:
        return "positive"
    if negative_score > positive_score:
        return "negative"
    return "neutral"


def heuristic_scores(text):
    """Return polarity scores and the lexicon-based predicted label."""
    tokens = tokenize_clean_text(text)
    positive_score = 0
    negative_score = 0

    for index, token in enumerate(tokens):
        previous_tokens = tokens[max(0, index - 2):index]
        negated = any(word in NEGATION_WORDS for word in previous_tokens)

        if token in POSITIVE_LEXICON:
            if negated:
                negative_score += 1
            else:
                positive_score += 1
        elif token in NEGATIVE_LEXICON:
            if negated:
                positive_score += 1
            else:
                negative_score += 1

    if positive_score > negative_score:
        label = "positive"
    elif negative_score > positive_score:
        label = "negative"
    else:
        label = "neutral"

    return {
        "positive_score": positive_score,
        "negative_score": negative_score,
        "label": label,
    }


@lru_cache(maxsize=1)
def _vader_analyzer():
    from nltk.sentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


def vader_sentiment(text: object) -> dict[str, float | str]:
    """Return VADER scores and the standard three-class compound prediction."""
    scores = _vader_analyzer().polarity_scores(str(text or ""))
    compound = scores["compound"]
    label = "positive" if compound >= 0.05 else "negative" if compound <= -0.05 else "neutral"
    return {**scores, "label": label}


def pos_tag_text(text: object) -> list[tuple[str, str]]:
    """Tokenize cleaned text and return Penn Treebank part-of-speech tags."""
    import nltk
    from nltk.tokenize import TreebankWordTokenizer

    tokens = TreebankWordTokenizer().tokenize(clean_text(text))
    if not tokens:
        return []
    return nltk.pos_tag(tokens, lang="eng")


def doc_vector(tokens: Sequence[str], model):
    """Average available word vectors and return a zero vector for no matches."""
    import numpy as np

    vectors = [
        model.wv[token]
        for token in tokens
        if token in model.wv
    ]
    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)