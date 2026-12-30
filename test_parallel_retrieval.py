import asyncio

from retrieval import load_vector_store
from keyword_retrieval import BM25Index
from parallel_retrieval import parallel_hybrid_search


async def main():

    vector_store = load_vector_store()

    # Build index once, not on every query.
    bm25_index = BM25Index.from_vector_store(vector_store)

    questions = [
        "computer subject hai?",
        "inter walon ki fee kitni hai?",
        "do bachon ki fee mein kitni kami hogi?"
    ]

    for question in questions:

        print("\n" + "=" * 60)
        print("QUESTION:", question)
        print("=" * 60)

        output = await parallel_hybrid_search(
            vector_store=vector_store,
            bm25_index=bm25_index,
            question=question,
            top_k=5
        )

        print("Retrieval time:", output["retrieval_time"], "seconds")

        for rank, result in enumerate(output["results"], start=1):

            print(f"\nResult {rank}")
            print("RRF:", round(result["rrf_score"], 5))
            print("Sources:", result["sources"])
            print("Content:", result["content"])


if __name__ == "__main__":
    asyncio.run(main())