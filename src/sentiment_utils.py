"""Sentiment helpers for running FinBERT on utterances."""

from typing import Any, Dict, Iterable, List

from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline


def run_finbert(df):
    # Run FinBERT sentiment on each cleaned utterance.
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    clf = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)

    raw_output = clf(df["text_clean"].tolist(), truncation=True) or []
    sentiments = [s for s in raw_output if isinstance(s, dict)]
    df = df.copy()
    df["sentiment_label"] = [s.get("label", "") for s in sentiments]
    df["sentiment_score"] = [s.get("score", 0.0) for s in sentiments]
    return df