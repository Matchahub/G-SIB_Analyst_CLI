"""Preprocessing helper functions for cleaning and splitting transcript text."""

import re
import pandas as pd


def preprocess_text(text):
    # Normalise punctuation and whitespace without destroying finance terms.
    text = text.replace("\u2019", "'")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def apply_custom_drop(text, extra_drop=None):
    # Drop any lines that match user-provided phrases.
    if not extra_drop:
        return text
    lines = []
    for line in text.splitlines():
        lowered = line.lower()
        if any(re.search(pat, lowered) for pat in extra_drop):
            continue
        lines.append(line)
    return "\n".join(lines)


def split_sentences(text):
    # Split text into sentences using basic punctuation.
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def remove_boilerplate_sentences(sentences):
    # Filter out common legal/operator boilerplate sentences.
    patterns = [
        r"forward[- ]looking statements",
        r"safe harbor",
        r"non-gaap",
        r"press release",
        r"webcast",
        r"earnings call",
        r"presentation materials",
        r"investor relations",
        r"copyright",
        r"all rights reserved",
        r"operator",
        r"conference call",
        r"this call is being recorded",
    ]
    cleaned = []
    for sentence in sentences:
        lowered = sentence.lower()
        if any(re.search(pat, lowered) for pat in patterns):
            continue
        cleaned.append(sentence)
    return cleaned


def build_utterances(sentences, min_length=0):
    # Build the canonical utterances DataFrame.
    if min_length:
        sentences = [s for s in sentences if len(s) >= min_length]
    return pd.DataFrame(
        {
            "utterance_id": list(range(1, len(sentences) + 1)),
            "text_raw": sentences,
            "text_clean": [preprocess_text(s) for s in sentences],
        }
    )