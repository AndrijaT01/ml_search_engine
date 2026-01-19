import argparse

import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

from retrieval.search import SearchEngine, load_documents


def visualize_query(query: str, engine: SearchEngine, top_k: int = 3):
    """
    Shows a simple bar chart of TF-IDF weights for overlapping query terms in top documents.
    """
    q_vec = engine.vectorizer.transform([query])
    feature_names = engine.vectorizer.get_feature_names_out()

    # Terms in query with TF-IDF weight
    query_terms = {feature_names[i]: q_vec[0, i] for i in q_vec.nonzero()[1]}

    results = engine.search(query, top_k=top_k)

    for doc_id, doc_text, score in results:
        doc_vec = engine.vectorizer.transform([doc_text]).toarray()[0]
        overlaps = {}
        for term in query_terms:
            term_idx = engine.vectorizer.vocabulary_.get(term)
            if term_idx is not None and doc_vec[term_idx] > 0:
                overlaps[term] = doc_vec[term_idx]

        if overlaps:
            terms = list(overlaps.keys())
            weights = [overlaps[t] for t in terms]

            plt.figure(figsize=(6, 4))
            plt.barh(terms, weights, color='skyblue')
            plt.xlabel('TF-IDF weight in document')
            plt.title(f'Document: {doc_id} | Query: "{query}" | Score: {score:.3f}')
            plt.gca().invert_yaxis()
            plt.show()
if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent / "data" / "documents.txt"

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_PATH), help="Path to documents file")

    args = parser.parse_args()
    DATA_PATH = Path(args.data)

    doc_ids, documents = load_documents(DATA_PATH)
    engine = SearchEngine(documents, doc_ids)

    query = "sad song"
    visualize_query(query, engine, top_k=3)
