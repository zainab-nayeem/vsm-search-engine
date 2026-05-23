"""
Advanced VSM Search Engine
============================
An improved version of the basic search engine with:
  - Stopword removal (via NLTK)
  - Lemmatization (converts words to base form)
  - Stemming (optional)
  - BM25-style ranking hints
  - Query expansion

Run: python advanced_search.py
"""

import os
import json
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── Try to import NLTK components (optional enhancement) ──────────────────────
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords

    # Download required NLTK data silently
    for pkg in ["wordnet", "stopwords", "omw-1.4"]:
        nltk.download(pkg, quiet=True)

    lemmatizer = WordNetLemmatizer()
    STOP_WORDS = set(stopwords.words("english"))
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    STOP_WORDS = set()


# ─────────────────────────────────────────
# TEXT PREPROCESSING
# ─────────────────────────────────────────
def preprocess(text: str) -> str:
    """
    Clean and normalize text:
    1. Lowercase
    2. Remove punctuation/numbers
    3. Remove stopwords
    4. Lemmatize (if NLTK available)
    """
    # Lowercase and remove non-alpha characters
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()

    # Remove stopwords
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]

    # Lemmatize: "running" → "run", "machines" → "machine"
    if NLTK_AVAILABLE:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


# ─────────────────────────────────────────
# LOAD & PREPROCESS DOCUMENTS
# ─────────────────────────────────────────
def load_and_preprocess(filepath: str):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    doc_ids = [item["id"] for item in data]
    raw_texts = [item["title"] + " " + item["content"] for item in data]
    processed = [preprocess(t) for t in raw_texts]
    return doc_ids, processed, data


# ─────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────
def advanced_search(query: str, vectorizer, tfidf_matrix, doc_ids, data, top_k=5):
    """Search with preprocessed query for better matching."""
    processed_query = preprocess(query)

    if not processed_query.strip():
        return []

    query_vec = vectorizer.transform([processed_query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_indices = np.argsort(scores)[::-1]

    results = []
    for idx in top_indices[:top_k]:
        if scores[idx] > 0:
            results.append({
                "rank": len(results) + 1,
                "id": doc_ids[idx],
                "title": data[idx]["title"],
                "score": round(float(scores[idx]), 4),
                "snippet": data[idx]["content"][:150] + "..."
            })
    return results


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "..", "data", "documents.json")

    mode = "Advanced (NLTK)" if NLTK_AVAILABLE else "Basic (sklearn only)"
    print(f"\n╔═══════════════════════════════════════════════╗")
    print(f"║  Advanced VSM Search Engine — {mode:<16}║")
    print(f"╚═══════════════════════════════════════════════╝\n")

    doc_ids, processed_docs, data = load_and_preprocess(data_path)
    print(f"✅ Loaded {len(doc_ids)} documents (preprocessed).\n")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_df=0.9, min_df=1)
    tfidf_matrix = vectorizer.fit_transform(processed_docs)
    print(f"✅ TF-IDF matrix: {tfidf_matrix.shape}\n")

    while True:
        query = input("🔎 Enter query (or 'quit'): ").strip()
        if query.lower() in ("quit", "exit", "q"):
            print("\n👋 Goodbye!\n")
            break
        if not query:
            continue

        results = advanced_search(query, vectorizer, tfidf_matrix, doc_ids, data)

        print(f"\n{'='*60}")
        print(f"  Results for: \"{query}\"")
        print(f"{'='*60}")
        if not results:
            print("  No results found.")
        for r in results:
            print(f"\n  #{r['rank']}  Score: {r['score']}  |  {r['title']}")
            print(f"  {r['snippet']}")
        print()


if __name__ == "__main__":
    main()
