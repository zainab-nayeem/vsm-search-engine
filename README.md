# 🔍 VSM Search Engine

A simple yet powerful search engine built using the **Vector Space Model (VSM)**, **TF-IDF**, and **Cosine Similarity**.

---

## 📌 What is This?

This project implements an Information Retrieval system that:
- Indexes a collection of documents using **TF-IDF** vectorization
- Accepts a user query and converts it to a vector
- Ranks documents by **Cosine Similarity** to the query
- Returns the **top-N most relevant** documents

---

## 🗂️ Project Structure

```
vsm_search_engine/
├── data/
│   └── documents.json       # 15 sample documents (dataset)
├── src/
│   ├── search_engine.py     # Core VSM search engine (basic)
│   └── advanced_search.py   # Advanced version with lemmatization
├── demo.py                  # Demo script showing expected output
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

---

## ⚙️ Setup & Installation

**Prerequisites:** Python 3.9+

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/vsm_search_engine.git
cd vsm_search_engine

# 2. (Optional) Create virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Running the Project

### Option 1 — Interactive Search Engine
```bash
python src/search_engine.py
```
You will see a prompt where you can type any query:
```
🔎 Enter query: machine learning algorithms
```

### Option 2 — Demo (see expected output)
```bash
python demo.py
```

### Option 3 — Advanced (with lemmatization)
```bash
python src/advanced_search.py
```

---

## 📖 How It Works

### Step 1: TF-IDF Vectorization
Each document is converted into a **TF-IDF vector**.
- **TF** = how often a word appears in the document
- **IDF** = how rare the word is across all documents
- **TF-IDF** = TF × IDF → rare words that appear in few docs get higher weight

### Step 2: Query Vectorization
The user's query is also converted to a TF-IDF vector using the **same vocabulary**.

### Step 3: Cosine Similarity
$$\text{sim}(d, q) = \frac{\vec{d} \cdot \vec{q}}{||\vec{d}|| \times ||\vec{q}||}$$

Values range from **0** (no similarity) to **1** (identical).

### Step 4: Ranking
Documents are ranked by their similarity score — the most relevant appear first.

---

## 📊 Example Output

```
======================================================
  🔍 Search Results for: "machine learning algorithms"
======================================================

  Rank #1  |  Score: 0.4821
  📄 [DOC001] Introduction to Machine Learning
  Machine learning is a branch of artificial intelligence...

  Rank #2  |  Score: 0.3145
  📄 [DOC002] Deep Learning and Neural Networks
  Deep learning is a subset of machine learning...
```

---

## 🔧 Improvements (Advanced Features)

| Feature | File | Description |
|---------|------|-------------|
| Stop word removal | `advanced_search.py` | Filters common words (the, is, a) |
| Lemmatization | `advanced_search.py` | "running" → "run" |
| Bigrams | Both | Captures 2-word phrases |
| Top-K control | Both | Adjust `top_k` parameter |

---

## 🌐 Future Extensions

- **Flask Web App** — Add a browser-based search interface
- **Streamlit Dashboard** — Visual search UI with charts
- **BM25 Ranking** — Better scoring than pure TF-IDF
- **Live Web Crawling** — Index real web pages

---

## 📚 References

- Salton, G. & McGill, M. (1983). *Introduction to Modern Information Retrieval*
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.
- scikit-learn documentation: https://scikit-learn.org/stable/modules/feature_extraction.html

---

## 👤 Author

Zainab Nayeem (Information Retrieval TANLP course project).
Reg No.: 202300069

---

## 📄 License

MIT License
