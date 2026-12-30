import asyncio
import time

from retrieval import retrieve_chunks
from hybrid_retrieval import reciprocal_rank_fusion


async def parallel_hybrid_search(
    vector_store,
    bm25_index,
    question: str,
    top_k: int = 5
):

    start_time = time.perf_counter()

    # Run both blocking retrieval functions concurrently.
    semantic_task = asyncio.to_thread(
        retrieve_chunks,
        vector_store=vector_store,
        query=question,
        top_k=top_k
    )

    keyword_task = asyncio.to_thread(
        bm25_index.search,
        query=question,
        top_k=top_k
    )

    semantic_results, keyword_results = await asyncio.gather(
        semantic_task,
        keyword_task
    )

    # Combine both result lists.
    hybrid_results = reciprocal_rank_fusion(
        semantic_results=semantic_results,
        keyword_results=keyword_results,
        top_k=top_k
    )

    elapsed = time.perf_counter() - start_time

    return {
        "results": hybrid_results,
        "semantic_count": len(semantic_results),
        "keyword_count": len(keyword_results),
        "retrieval_time": round(elapsed, 4)
    }