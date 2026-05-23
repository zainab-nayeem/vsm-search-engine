"""
VSM Search Engine — Demo & Expected Output
============================================
Run this file to see a demonstration of the search engine
with several pre-defined queries and their expected outputs.

Usage: python demo.py
"""

import os
import sys
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Add src folder to path so we can import from search_engine.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from search_engine import load_documents, build_tfidf_matrix, search, display_results


def show_tfidf_explanation(vectorizer, tfidf_matrix, doc_texts, sample_terms):
    """
    Show TF-IDF values for selected terms to explain the concept.
    """
    feature_names = vectorizer.get_feature_names_out()
    print("\n📊 TF-IDF SCORES (sample terms in first 3 documents):")
    print("-" * 65)
    print(f"{'Term':<25} {'DOC001':>10} {'DOC002':>10} {'DOC003':>10}")
    print("-" * 65)

    for term in sample_terms:
        if term in feature_names:
            idx = list(feature_names).index(term)
            scores = [tfidf_matrix[i, idx] for i in range(min(3, tfidf_matrix.shape[0]))]
            row = f"{term:<25}"
            for s in scores:
                row += f" {s:>10.4f}"
            print(row)
    print()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "data", "documents.json")

    print("\n" + "╔" + "═"*58 + "╗")
    print("║        VSM Search Engine — Demo & Output           ║")
    print("╚" + "═"*58 + "╝\n")

    # ── Load and index
    doc_ids, doc_texts, data = load_documents(data_path)
    vectorizer, tfidf_matrix = build_tfidf_matrix(doc_texts)

    print(f"  📂 Documents loaded : {len(doc_texts)}")
    print(f"  🔤 Unique terms     : {tfidf_matrix.shape[1]}")
    print(f"  📐 Matrix shape     : {tfidf_matrix.shape}  (docs × terms)\n")

    # ── Show sample TF-IDF scores
    sample_terms = ["machine", "learning", "neural", "network", "python", "search"]
    show_tfidf_explanation(vectorizer, tfidf_matrix, doc_texts, sample_terms)

    # ── Demo queries with expected output
    demo_queries = [
    "machine learning algorithms",
    "search engine ranking",
    "python data science tools",
    "neural network deep learning",
    "cloud computing services",
]

    print("=" * 65)
    print("  DEMO SEARCH QUERIES")
    print("=" * 65)

    for query in demo_queries:
        results = search(query, vectorizer, tfidf_matrix, doc_ids, data, top_k=3)
        display_results(query, results)

    # ── Cosine similarity explanation
    print("\n📐 COSINE SIMILARITY EXAMPLE:")
    print("  Query: 'machine learning'")
    q_vec = vectorizer.transform(["machine learning"])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    print(f"  Similarity with DOC001 (ML intro)    : {sims[0]:.4f}")
    print(f"  Similarity with DOC007 (Databases)   : {sims[6]:.4f}")
    print(f"  → Higher score means more relevant!\n")

    print("✅ Demo complete! Run `python src/search_engine.py` for interactive mode.\n")


if __name__ == "__main__":
    main()
