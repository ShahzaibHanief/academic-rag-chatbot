from retrieval import load_vector_store
from keyword_retrieval import BM25Index


def main():

    # Load existing ChromaDB vector store.
    vector_store = load_vector_store()

    # Build BM25 index.
    bm25_index = BM25Index.from_vector_store(vector_store)

    test_questions = [
        "inter walon ki fee kitni hai?",
        "do bachon ki fee mein kitni kami hogi?",
        "computer subject hai?",
        "admission March mein open hotay hain?"
    ]

    for question in test_questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        results = bm25_index.search(
            query=question,
            top_k=5
        )

        if not results:
            print("No keyword matches found.")
            continue

        for rank, result in enumerate(results, start=1):

            print(f"\nResult {rank}")
            print("BM25 Score:", result["bm25_score"])
            print("Chunk ID:", result["chunk_id"])
            print("Content:", result["content"])


if __name__ == "__main__":
    main()