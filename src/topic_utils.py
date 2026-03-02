"""Topic modeling functions using TF-IDF + KMeans."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


def build_topics(df, n_topics=5):
    # Cluster utterances into topics using TF-IDF + KMeans.
    texts = df["text_clean"].tolist()
    vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
    X = vectorizer.fit_transform(texts)
    n_clusters = min(n_topics, X.shape[0]) if X.shape[0] > 0 else 1
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    topic_ids = kmeans.fit_predict(X)
    df = df.copy()
    df["topic_id"] = topic_ids

    terms = vectorizer.get_feature_names_out()
    topic_summaries = []
    for topic_id in range(n_clusters):
        idxs = (df["topic_id"] == topic_id).values
        if not idxs.any():
            continue
        topic_rows = X[idxs, :]
        tfidf_mean = topic_rows.mean(axis=0).A1
        top_indices = tfidf_mean.argsort()[::-1][:6]
        top_terms = [str(terms[i]) for i in top_indices]
        examples = df.loc[idxs, "text_raw"].head(3).tolist()
        topic_summaries.append(
            {
                "topic_id": topic_id,
                "top_terms": ", ".join(top_terms),
                "example_sentences": " | ".join(examples),
            }
        )

    return df, pd.DataFrame(topic_summaries)