import argparse
from pathlib import Path
from typing import Dict, List

from retrieval.search import SearchEngine
from retrieval.search import load_documents





# --------------------------------------------------
# Query loading
# --------------------------------------------------
# Loads queries and their relevant documents.
# Format:
#   query_id<TAB>query_text<TAB>doc1,doc2,doc3
def load_queries(path: Path) -> Dict[str, Dict]:
    queries = {}

    with open(path, encoding="utf-8") as f:
        for line in f:

            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            if len(parts) != 3:
                print(f"Skipping malformed line: {line.strip()}")
                continue

            qid = parts[0]
            query_text = parts[1]

            relevant_docs = parts[2].replace(",", " ").split()

            queries[qid] = {
                "text": query_text,
                "relevant_docs": relevant_docs
            }
    # if not queries:
    #     print("No valid queries loaded! Check your query file format (must be TAB-separated with 3 columns).")

    return queries


# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------
def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    retrieved_k = retrieved[:k]
    hits = sum(1 for doc in retrieved_k if doc in relevant)
    return hits / len(relevant) if relevant else 0.0


def average_precision(retrieved: List[str], relevant: List[str]) -> float:
    score = 0.0
    hits = 0

    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            hits += 1
            score += hits / (i + 1)

    return score / len(relevant) if relevant else 0.0


# --------------------------------------------------
# Evaluation loop
# --------------------------------------------------
def evaluate(engine: SearchEngine, queries: Dict, TOP_K = 3):
    recall_scores = []
    ap_scores = []

    for qid, qdata in queries.items():
        results = engine.search(qdata["text"], top_k=TOP_K)
        retrieved_ids = [doc_id for doc_id, _, _ in results]

        recall = recall_at_k(retrieved_ids, qdata["relevant_docs"], TOP_K)
        ap = average_precision(retrieved_ids, qdata["relevant_docs"])

        recall_scores.append(recall)
        ap_scores.append(ap)

        print(f'Query: "{qid}"')
        print(f"Recall@{TOP_K}: {recall:.2f}")
        print(f"AP: {ap:.2f}")
        print("-" * 40)

    print(f"AVERAGE Recall@{TOP_K}: {sum(recall_scores) / len(recall_scores):.2f}")
    print(f"MAP: {sum(ap_scores) / len(ap_scores):.2f}")


# --------------------------------------------------
# Entry point
# --------------------------------------------------
def main():
    # --------------------------------------------------
    # Paths (apsolutne)
    # --------------------------------------------------
    BASE_DIR = Path(__file__).resolve().parent.parent
    DEFAULT_DOC_PATH = BASE_DIR / "data" / "documents.txt"
    DEFAULT_QUERY_PATH = BASE_DIR / "data" / "query.txt"

    # --------------------------------------------------
    # Argparse
    # --------------------------------------------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DOC_PATH), help="Path to documents file")
    parser.add_argument("--queries", default=str(DEFAULT_QUERY_PATH), help="Path to queries file")
    args = parser.parse_args()

    DOC_PATH = Path(args.data)
    QUERY_PATH = Path(args.queries)

    # --------------------------------------------------
    # Load documents and queries
    # --------------------------------------------------
    doc_ids, documents = load_documents(DOC_PATH)
    engine = SearchEngine(documents, doc_ids)
    queries = load_queries(QUERY_PATH)

    if not queries:
        print("No queries to evaluate. Exiting.")
        exit(1)
    # --------------------------------------------------
    # Evaluate
    # --------------------------------------------------
    evaluate(engine, queries)


if __name__ == "__main__":
    main()
