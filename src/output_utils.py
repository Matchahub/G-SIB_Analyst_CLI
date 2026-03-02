"""Output writers for CSV/JSON/text artifacts."""

import json
from pathlib import Path


def write_outputs(df, topics_df, outputs_dir):
    # Write canonical outputs and metrics to disk.
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(outputs_dir) / "utterances.csv", index=False)
    topics_df.to_csv(Path(outputs_dir) / "topic_summaries.csv", index=False)
    metrics = {
        "utterance_count": int(len(df)),
        "topic_count": int(df["topic_id"].nunique()),
        "sentiment_distribution": df["sentiment_label"].value_counts().to_dict(),
    }
    Path(outputs_dir, "metrics.json").write_text(json.dumps(metrics, indent=2))


def write_json_bundle(df, topics_df, outputs_dir):
    # Write a JSON bundle for easy inspection.
    bundle = {
        "utterances": df.to_dict(orient="records"),
        "topic_summaries": topics_df.to_dict(orient="records"),
    }
    Path(outputs_dir, "bundle.json").write_text(json.dumps(bundle, indent=2))


def write_text_output(text, outputs_dir, filename):
    # Write a plain-text output file to disk.
    Path(outputs_dir).mkdir(parents=True, exist_ok=True)
    Path(outputs_dir, filename).write_text(text)