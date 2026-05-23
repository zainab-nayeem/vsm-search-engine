"""
VSM Search Engine — Streamlit Web App
======================================
A sleek web interface for the Vector Space Model search engine.
"""

import json
import os
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VSM Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

  html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
  }

  /* Dark background */
  .stApp {
    background: #0a0a0f;
    color: #e8e8f0;
  }

  /* Header */
  .vsm-header {
    text-align: center;
    padding: 3rem 0 1rem 0;
  }
  .vsm-header h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.8rem;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: -1px;
    margin-bottom: 0.3rem;
  }
  .vsm-header .accent {
    color: #6ee7b7;
  }
  .vsm-header p {
    color: #6b7280;
    font-size: 1rem;
    margin-top: 0.4rem;
  }

  /* Search bar */
  .stTextInput > div > div > input {
    background: #12121a !important;
    border: 1.5px solid #2a2a3a !important;
    border-radius: 12px !important;
    color: #e8e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1.1rem !important;
    padding: 0.85rem 1.2rem !important;
    transition: border-color 0.2s !important;
  }
  .stTextInput > div > div > input:focus {
    border-color: #6ee7b7 !important;
    box-shadow: 0 0 0 3px rgba(110, 231, 183, 0.1) !important;
  }

  /* Button */
  .stButton > button {
    background: linear-gradient(135deg, #6ee7b7, #3b82f6) !important;
    border: none !important;
    border-radius: 10px !important;
    color: #0a0a0f !important;
    font-family: 'Space Mono', monospace !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    padding: 0.7rem 2rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover {
    opacity: 0.88 !important;
  }

  /* Result cards */
  .result-card {
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-left: 3px solid #6ee7b7;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s, transform 0.15s;
  }
  .result-card:hover {
    border-left-color: #3b82f6;
    transform: translateX(3px);
  }
  .result-rank {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #6ee7b7;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
  }
  .result-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #f0f0fa;
    margin-bottom: 0.5rem;
  }
  .result-content {
    font-size: 0.9rem;
    color: #9ca3af;
    line-height: 1.6;
    margin-bottom: 0.6rem;
  }
  .result-score {
    display: inline-block;
    background: rgba(110, 231, 183, 0.1);
    color: #6ee7b7;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
  }
  .result-id {
    display: inline-block;
    background: rgba(59, 130, 246, 0.1);
    color: #93c5fd;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    margin-right: 0.5rem;
  }

  /* Stats bar */
  .stats-bar {
    background: #12121a;
    border: 1px solid #1e1e2e;
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    margin-bottom: 1.5rem;
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    color: #6b7280;
  }
  .stats-bar span { color: #6ee7b7; }

  /* No results */
  .no-results {
    text-align: center;
    padding: 3rem;
    color: #4b5563;
    font-family: 'Space Mono', monospace;
  }

  /* Suggestion chips */
  .chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
    margin-top: 1rem;
  }
  .chip {
    background: #12121a;
    border: 1px solid #2a2a3a;
    border-radius: 20px;
    color: #9ca3af;
    font-size: 0.82rem;
    padding: 0.3rem 0.9rem;
    cursor: pointer;
  }

  /* Hide Streamlit branding */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 0 !important; }
</style>
""", unsafe_allow_html=True)


# ─── DATA & MODEL ───────────────────────────────────────────────────────────
DOCUMENTS = [
    {"id": "DOC001", "title": "Introduction to Machine Learning",
     "content": "Machine learning is a subset of artificial intelligence that enables systems to learn from data without explicit programming. Key algorithms include linear regression, decision trees, random forests, and neural networks. Supervised, unsupervised, and reinforcement learning are the three main paradigms used in building intelligent models."},
    {"id": "DOC002", "title": "Natural Language Processing Fundamentals",
     "content": "Natural language processing (NLP) enables computers to understand, interpret, and generate human language. Core tasks include tokenization, part-of-speech tagging, named entity recognition, and sentiment analysis. Libraries like NLTK, spaCy, and Hugging Face Transformers are widely used in NLP pipelines."},
    {"id": "DOC003", "title": "Deep Learning and Neural Networks",
     "content": "Deep learning uses multi-layered neural networks to learn hierarchical representations of data. Convolutional neural networks excel at image recognition, while recurrent networks handle sequential data. Transformers and attention mechanisms have revolutionized NLP and computer vision tasks in recent years."},
    {"id": "DOC004", "title": "Cloud Computing and AWS Services",
     "content": "Cloud computing provides on-demand access to computing resources, storage, and services over the internet. Amazon Web Services (AWS), Microsoft Azure, and Google Cloud Platform are leading providers. Key concepts include virtual machines, containers, serverless functions, and managed database services."},
    {"id": "DOC005", "title": "Python Programming for Data Science",
     "content": "Python is the dominant language for data science and machine learning due to its simplicity and rich ecosystem. Essential libraries include NumPy for numerical computing, Pandas for data manipulation, Matplotlib and Seaborn for visualization, and Scikit-learn for machine learning workflows."},
    {"id": "DOC006", "title": "Database Management and SQL",
     "content": "Relational databases organize data into structured tables with relationships defined by foreign keys. SQL (Structured Query Language) is used to query, insert, update, and delete data. Popular database systems include PostgreSQL, MySQL, SQLite, and Microsoft SQL Server. Indexing improves query performance significantly."},
    {"id": "DOC007", "title": "Cybersecurity Fundamentals",
     "content": "Cybersecurity protects computer systems and networks from digital attacks, unauthorized access, and data breaches. Key areas include network security, encryption, firewalls, intrusion detection, and vulnerability assessment. Common threats include phishing, ransomware, SQL injection, and man-in-the-middle attacks."},
    {"id": "DOC008", "title": "Cloud Storage and Data Management",
     "content": "Cloud storage systems provide scalable, distributed storage solutions for structured and unstructured data. Technologies such as Amazon S3, Google Cloud Storage, and HDFS are widely used. Data lakes and data warehouses help organizations manage massive datasets for analytics and business intelligence applications."},
    {"id": "DOC009", "title": "Computer Vision Applications",
     "content": "Computer vision enables machines to interpret and understand visual information from the world. Applications include object detection, image segmentation, facial recognition, and autonomous vehicles. OpenCV and deep learning frameworks like PyTorch and TensorFlow are central tools in building vision systems."},
    {"id": "DOC010", "title": "Big Data and Apache Spark",
     "content": "Big data technologies handle datasets too large for traditional processing tools. Apache Spark provides distributed computing for batch and stream processing. Hadoop, Kafka, and Hive are other key tools in the big data ecosystem. Data pipelines orchestrate the flow from ingestion through transformation to analysis."},
    {"id": "DOC011", "title": "Reinforcement Learning and Agents",
     "content": "Reinforcement learning trains agents to make decisions by rewarding desired behaviors and penalizing undesired ones. Key concepts include Markov decision processes, Q-learning, and policy gradients. RL has achieved breakthroughs in game playing (AlphaGo), robotics, and autonomous systems."},
    {"id": "DOC012", "title": "Data Structures and Algorithms",
     "content": "Data structures such as arrays, linked lists, stacks, queues, trees, and graphs are foundational to computer science. Algorithms for sorting, searching, and graph traversal determine program efficiency. Big-O notation measures time and space complexity. Mastery of DSA is essential for software engineering interviews."},
    {"id": "DOC013", "title": "Web Development with Flask and Django",
     "content": "Flask is a lightweight Python web framework ideal for building REST APIs and small applications. Django is a full-featured framework with built-in ORM, authentication, and admin panel. Both support template rendering, session management, and database integration for full-stack web development."},
    {"id": "DOC014", "title": "Operating Systems and Process Management",
     "content": "An operating system manages hardware resources and provides services for programs. Core responsibilities include process scheduling, memory management, file systems, and device drivers. Linux, Windows, and macOS are popular operating systems. Kernel design choices affect performance, security, and maintainability."},
    {"id": "DOC015", "title": "Software Engineering Best Practices",
     "content": "Software engineering applies systematic principles to design, development, testing, and maintenance of software. Key practices include version control with Git, agile methodologies, code reviews, unit testing, and CI/CD pipelines. Design patterns like MVC and SOLID principles help teams build scalable, maintainable systems."},
]


@st.cache_resource
def build_index():
    texts = [d["title"] + " " + d["content"] for d in DOCUMENTS]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def search(query: str, top_k: int = 5):
    vectorizer, matrix = build_index()
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({**DOCUMENTS[idx], "score": float(scores[idx]), "rank": len(results) + 1})
    return results


# ─── HEADER ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="vsm-header">
  <h1>VSM <span class="accent">Search</span></h1>
  <p>Vector Space Model · TF-IDF · Cosine Similarity · 15 Technical Documents</p>
</div>
""", unsafe_allow_html=True)

# ─── SEARCH INPUT ───────────────────────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    query = st.text_input("", placeholder="Search e.g. machine learning, cloud computing, neural networks...", label_visibility="collapsed")
with col2:
    search_btn = st.button("Search →")

# Suggestions
st.markdown("""
<div class="chip-row">
  <span class="chip">machine learning</span>
  <span class="chip">cloud computing</span>
  <span class="chip">neural networks</span>
  <span class="chip">Python data science</span>
  <span class="chip">cybersecurity</span>
  <span class="chip">SQL database</span>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── RESULTS ────────────────────────────────────────────────────────────────
if query and (search_btn or query):
    results = search(query, top_k=5)

    if results:
        st.markdown(f"""
        <div class="stats-bar">
            Found <span>{len(results)}</span> results for "<span>{query}</span>" 
            &nbsp;·&nbsp; Corpus: <span>15</span> documents 
            &nbsp;·&nbsp; Model: <span>TF-IDF + Cosine Similarity</span>
        </div>
        """, unsafe_allow_html=True)

        for r in results:
            bar_width = int(r["score"] * 100 * 3)
            bar_width = min(bar_width, 100)
            st.markdown(f"""
            <div class="result-card">
              <div class="result-rank">#{r['rank']} RESULT</div>
              <div class="result-title">{r['title']}</div>
              <div class="result-content">{r['content'][:200]}...</div>
              <span class="result-id">{r['id']}</span>
              <span class="result-score">Score: {r['score']:.4f}</span>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="no-results">
          <div style="font-size:2rem; margin-bottom:0.5rem">∅</div>
          No matching documents found.<br>
          <span style="font-size:0.8rem">Try different keywords.</span>
        </div>
        """, unsafe_allow_html=True)

elif not query:
    st.markdown("""
    <div class="no-results">
      <div style="font-size:2rem; margin-bottom:0.5rem">🔍</div>
      Enter a query above to search the document corpus.
    </div>
    """, unsafe_allow_html=True)

# ─── FOOTER ─────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; color:#2a2a3a; font-family:'Space Mono',monospace; font-size:0.7rem;">
  VSM SEARCH ENGINE · VECTOR SPACE MODEL · INFORMATION RETRIEVAL PROJECT
</div>
""", unsafe_allow_html=True)
