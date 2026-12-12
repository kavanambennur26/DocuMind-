from src.retrieval.vector_store import DocumentVectorStore
from src.retrieval.hybrid_search import HybridRetriever
from src.evaluation.rag_evaluator import RAGEvaluator

SOURCE = "4a15c60d3f4af554_mini project.pdf"

TEST_CASES = [
    {
        "question": "What is phishing and how does the proposed project detect it?",
        "relevant_chunk_ids": {
            f"{SOURCE}_1_0",
            f"{SOURCE}_1_2",
        },
    },
    {
        "question": "Why is an automated phishing detection system needed?",
        "relevant_chunk_ids": {f"{SOURCE}_1_1"},
    },
    {
        "question": "What are the main objectives of the phishing detection project?",
        "relevant_chunk_ids": {
            f"{SOURCE}_1_1",
            f"{SOURCE}_1_2",
        },
    },
    {
        "question": "Which URL features are extracted to identify phishing websites?",
        "relevant_chunk_ids": {f"{SOURCE}_2_0"},
    },
    {
        "question": "What are the steps involved in the project's machine learning methodology?",
        "relevant_chunk_ids": {f"{SOURCE}_2_1"},
    },
    {
        "question": "Which programming language, libraries, and interface technologies are used?",
        "relevant_chunk_ids": {f"{SOURCE}_2_2"},
    },
    {
        "question": "What are the main modules of the phishing detection system?",
        "relevant_chunk_ids": {
            f"{SOURCE}_3_0",
            f"{SOURCE}_3_1",
        },
    },
    {
        "question": "What is the expected outcome of the proposed system?",
        "relevant_chunk_ids": {f"{SOURCE}_3_1"},
    },
    {
        "question": "Where can the phishing detection system be applied?",
        "relevant_chunk_ids": {f"{SOURCE}_4_0"},
    },
    {
        "question": "What future enhancements are proposed for the project?",
        "relevant_chunk_ids": {f"{SOURCE}_5_0"},
    },
]


def main():
    vector_store = DocumentVectorStore()

    if vector_store.count == 0:
        raise RuntimeError("No indexed documents found.")

    retriever = HybridRetriever(vector_store)
    evaluator = RAGEvaluator(retriever)

    print("DocuMind Retrieval Evaluation")
    print("=" * 55)
    print("Indexed chunks:", vector_store.count)
    print("Evaluation questions:", len(TEST_CASES))
    print("Top K: 5")
    print()

    report = evaluator.evaluate_dataset(
        TEST_CASES,
        top_k=5,
    )

    metrics = report["metrics"]

    for index, result in enumerate(
        report["individual_results"],
        start=1,
    ):
        print(f"Question {index}: {result['question']}")
        print(
            f"  Hit: {result['hit_rate']:.0%}"
            f" | Precision: {result['precision']:.2%}"
            f" | Recall: {result['recall']:.2%}"
            f" | MRR: {result['reciprocal_rank']:.2f}"
            f" | Latency: {result['latency_ms']:.2f} ms"
        )

    print("\n" + "=" * 55)
    print("OVERALL METRICS")
    print("=" * 55)

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print(
        "\nHit Rate@5:",
        f"{metrics['hit_rate'] * 100:.2f}%",
    )

    if metrics["hit_rate"] > 0.90:
        print("Preliminary hit-rate target: PASSED")
    else:
        print("Preliminary hit-rate target: NOT MET")

    print(
        "\nNote: This is a small, single-document evaluation."
        "\nIt does not establish general-purpose retrieval accuracy."
    )


if __name__ == "__main__":
    main()
