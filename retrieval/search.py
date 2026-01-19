import argparse
from pathlib import Path
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# Data loading
# --------------------------------------------------
# Responsible only for reading and parsing raw data.
# Keeps I/O separate from ML logic for better testability
# and easier future data format changes.
def load_documents(path: Path) -> Tuple[List[str], List[str]]:
    """
    Loads documents from a TSV file.
    Expected format:
        doc_id<TAB>document_text
    """
    doc_ids = []
    documents = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 2:
                continue

            doc_ids.append(parts[0])
            documents.append(parts[1])

    return doc_ids, documents


# --------------------------------------------------
# Search Engine
# --------------------------------------------------
# Encapsulates the full retrieval pipeline:
# vectorization + similarity computation.
# This abstraction allows easy replacement of TF-IDF
# with other models (BM25, embeddings, hybrid search).
class SearchEngine:
    def __init__(self, documents: List[str], doc_ids: List[str]):
        self.documents = documents
        self.doc_ids = doc_ids

        # Initialize and fit TF-IDF on the full document corpus.
        # This is done once to avoid recomputation per query.
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            ngram_range=(1, 2)  # capture unigrams + bigrams
        )
        self.doc_vectors = self.vectorizer.fit_transform(documents)

    def search(self, query: str, top_k: int = 5):
        """
        Transforms the query into the same vector space
        and returns the top-k most similar documents.
        """
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.doc_vectors)[0]

        top_indices = scores.argsort()[-top_k:][::-1]

        results = [
            (self.doc_ids[i], self.documents[i], scores[i])
            for i in top_indices
        ]

        return results


# --------------------------------------------------
# Entry point / local testing
# --------------------------------------------------
# Used for manual testing and demonstration.
# Has no impact on evaluation or model behavior.
def main():

    BASE_DIR = Path(__file__).resolve().parent
    DATA_PATH = BASE_DIR.parent / "data" / "documents.txt"

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_PATH), help="Path to documents file")
    parser.add_argument(
        "--query",
        type=str,
        default="sad songs make better",  # default query
        help="Query string to search (overwrites default)"
    )

    args = parser.parse_args()
    DATA_PATH = Path(args.data)

    doc_ids, documents = load_documents(DATA_PATH)

    engine = SearchEngine(documents, doc_ids)

    query = args.query
    results = engine.search(query)

    for doc_id, text, score in results:
        print(f"{doc_id}: {score:.3f}")
        print(text)
        print("-" * 40)


if __name__ == "__main__":
    main()
