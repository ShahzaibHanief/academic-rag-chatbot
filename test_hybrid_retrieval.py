from retrieval import load_vector_store, retrieve_chunks
from keyword_retrieval import BM25Index
from hybrid_retrieval import reciprocal_rank_fusion


def main():

    vector_store = load_vector_store()

    # Build BM25 index once.
    bm25_index = BM25Index.from_vector_store(vector_store)

    questions = [
        "computer subject hai?",
        "admission March mein open hotay hain?",
        "inter walon ki fee kitni hai?",
        "do bachon ki fee mein kitni kami hogi?"
    ]

    for question in questions:

        print("\n" + "=" * 65)
        print("QUESTION:", question)
        print("=" * 65)

        # Semantic retrieval
        semantic_results = retrieve_chunks(
            vector_store=vector_store,
            query=question,
            top_k=5
        )

        # Keyword retrieval
        keyword_results = bm25_index.search(
            query=question,
            top_k=5
        )

        # Combine both rankings
        hybrid_results = reciprocal_rank_fusion(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
            top_k=5
        )

        for rank, result in enumerate(hybrid_results, start=1):

            print(f"\nResult {rank}")
            print("RRF Score:", round(result["rrf_score"], 5))
            print("Sources:", result["sources"])
            print("Chunk ID:", result["chunk_id"])
            print("Content:", result["content"])


if __name__ == "__main__":
    main()