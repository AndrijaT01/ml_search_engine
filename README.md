# ML Search Engine (TF-IDF Baseline)

This is a simple search engine project implemented in **Python**, using TF-IDF vectorization to retrieve relevant documents for a given query. The project includes **data loading, search engine, evaluation metrics, and visualization**.

It is a **baseline system** demonstrating basic information retrieval concepts and can be extended with more advanced models.

---

## Project Structure


---

## 1️⃣ Data Loading

- **Documents** are stored in `data/documents.txt` (TSV format):


- **Queries** are stored in `data/query.txt` (TSV format):




- `load_documents()` and `load_queries()` functions handle reading and parsing data robustly.

---

## 2️⃣ Search Engine (TF-IDF)

- Implemented in `retrieval/search.py`.
- Features:
  - `lowercase=True`
  - `stop_words='english'`
  - `n-grams (1,2)` to capture unigrams and bigrams
- Computes **cosine similarity** between query and documents.


## 3️⃣ Evaluation Metrics

- Implemented in `evaluation/metrics.py`
- Metrics:
  - **Recall@k** — fraction of relevant documents in top-k results
  - **Average Precision (AP)** — precision weighted by ranking
  - **Mean Average Precision (MAP)** — average AP over all queries
    
---

## 4️⃣ Visualization

- Implemented in `retrieval/visualize.py`
- Creates **bar charts**:
  - Each bar shows **TF-IDF weight** of a query term in a document
  - Title includes document ID and cosine similarity score
- Helps visually explain document ranking

---

## 5️⃣ How to Run

1. Install dependencies:

```
pip install scikit-learn matplotlib
```
2. Run search demo:
```
python -m retrieval.search
```
3. Run evaluation metrics:
```
python -m evaluation.metrics
```
4. Visualize query-document overlap:
```
python -m retrieval.visualize
```