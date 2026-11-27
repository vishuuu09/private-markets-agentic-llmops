
import json
from pathlib import Path

from app.core.config import settings
from app.services.document_loader import load_documents
from app.services.retriever import TfidfRetriever
from app.services.semantic_retriever import SemanticRetriever
from app.services.chunk_semantic_retriever import ChunkSemanticRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_FILE = (
    PROJECT_ROOT / "data" / "evaluation" / "retrieval_queries.json"
)

TOP_K = 3


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    """Calculate the proportion of top-k results that are relevant."""
    if k <= 0:
        return 0.0

    relevant = set(relevant_ids)
    retrieved = retrieved_ids[:k]

    return sum(doc_id in relevant for doc_id in retrieved) / k


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int,
) -> float:
    """Calculate the proportion of relevant documents found in top-k."""
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = retrieved_ids[:k]
    relevant_retrieved = sum(
        doc_id in relevant for doc_id in retrieved
    )

    return relevant_retrieved / len(relevant)


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: list[str],
) -> float:
    """Return the reciprocal rank of the first relevant result."""
    relevant = set(relevant_ids)

    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def evaluate_retriever(
    retriever,
    benchmark: list[dict],
    method_name: str,
) -> dict:
    """Evaluate one retriever against the labelled benchmark."""
    query_results = []

    for item in benchmark:
        results = retriever.search(
            item["query"],
            top_k=TOP_K,
        )

        retrieved_ids = [
            result["doc_id"] for result in results
        ]
        relevant_ids = item["relevant_doc_ids"]

        query_results.append({
            "query_id": item["query_id"],
            "query": item["query"],
            "retrieved_doc_ids": retrieved_ids,
            "relevant_doc_ids": relevant_ids,
            "precision_at_3": precision_at_k(
                retrieved_ids, relevant_ids, TOP_K
            ),
            "recall_at_3": recall_at_k(
                retrieved_ids, relevant_ids, TOP_K
            ),
            "reciprocal_rank": reciprocal_rank(
                retrieved_ids, relevant_ids
            ),
        })

    count = len(query_results)

    if count == 0:
        return {
            "method": method_name,
            "query_results": [],
        }

    return {
        "method": method_name,
        "precision_at_3": sum(
            row["precision_at_3"] for row in query_results
        ) / count,
        "recall_at_3": sum(
            row["recall_at_3"] for row in query_results
        ) / count,
        "mrr": sum(
            row["reciprocal_rank"] for row in query_results
        ) / count,
        "query_results": query_results,
    }


def main():
    if not EVALUATION_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {EVALUATION_FILE}"
        )

    benchmark = json.loads(
        EVALUATION_FILE.read_text(encoding="utf-8")
    )

    if not isinstance(benchmark, list) or not benchmark:
        raise ValueError(
            "Evaluation dataset must be a non-empty JSON list."
        )

    documents = load_documents(settings.data_dir)

    if not documents:
        raise RuntimeError("No documents found for evaluation.")

    print("Loading retrievers...")

    tfidf_retriever = TfidfRetriever(documents)
    semantic_retriever = SemanticRetriever(documents)
    chunk_retriever = ChunkSemanticRetriever(documents)

    evaluations = [
        evaluate_retriever(
            tfidf_retriever,
            benchmark,
            "TF-IDF",
        ),
        evaluate_retriever(
            semantic_retriever,
            benchmark,
            "Semantic",
        ),
        evaluate_retriever(
            chunk_retriever,
            benchmark,
            "Chunk Semantic",
        ),
    ]

    print("\nRETRIEVAL EVALUATION")
    print("=" * 75)
    print(f"Benchmark queries: {len(benchmark)}")
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunk_retriever.chunks)}")
    print(f"Top K: {TOP_K}")

    print("\nAGGREGATE METRICS")
    print("-" * 75)
    print(
        f"{'Method':<20}"
        f"{'Precision@3':<18}"
        f"{'Recall@3':<15}"
        f"{'MRR':<10}"
    )

    for result in evaluations:
        print(
            f"{result['method']:<20}"
            f"{result['precision_at_3']:<18.3f}"
            f"{result['recall_at_3']:<15.3f}"
            f"{result['mrr']:<10.3f}"
        )

    print("\nPER-QUERY RESULTS")
    print("-" * 75)

    for result in evaluations:
        print(f"\n{result['method']}")

        for row in result["query_results"]:
            print(
                f"{row['query_id']} | "
                f"P@3={row['precision_at_3']:.3f} | "
                f"R@3={row['recall_at_3']:.3f} | "
                f"RR={row['reciprocal_rank']:.3f} | "
                f"Retrieved={row['retrieved_doc_ids']}"
            )


if __name__ == "__main__":
    main()
