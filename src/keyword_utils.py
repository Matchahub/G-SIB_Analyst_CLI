"""Keyword search helper functions for filtering utterances."""

import pandas as pd


def find_keyword_hits(df, keywords):
    # Find utterances that contain any of the user keywords.
    hits = []
    for _, row in df.iterrows():
        text = row["text_clean"]
        for keyword in keywords:
            if keyword.lower() in text.lower():
                hits.append(
                    {
                        "utterance_id": row["utterance_id"],
                        "keyword": keyword,
                        "text_clean": text,
                    }
                )
    return pd.DataFrame(hits)


def group_hits_by_keyword(hits_df):
    # Group keyword hits for LLM reporting.
    grouped = {}
    for _, row in hits_df.iterrows():
        grouped.setdefault(row["keyword"], []).append(
            {"utterance_id": row["utterance_id"], "text_clean": row["text_clean"]}
        )
    return grouped