"""Console printing helper function for CLI output."""

def print_sentiment_summary(df):
    # Print a short sentiment breakdown to the console.
    summary = df["sentiment_label"].value_counts().to_dict()
    total = len(df)
    print("\nSentiment summary:")
    for label, count in summary.items():
        pct = (count / total) * 100 if total else 0
        print(f"- {label}: {count} ({pct:.1f}%)")