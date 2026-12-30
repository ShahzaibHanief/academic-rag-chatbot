def reciprocal_rank_fusion(
    semantic_results: list[dict],
    keyword_results: list[dict],
    top_k: int = 5,
    rrf_k: int = 60
) -> list[dict]:

    fused_results = {}

    retrieval_lists = [
        ("semantic", semantic_results),
        ("keyword", keyword_results)
    ]

    for source, results in retrieval_lists:

        for rank, result in enumerate(results, start=1):

            content = result.get("content") or result.get("text")

            if not content:
                continue

            # Normalize content to identify the same chunk.
            key = " ".join(content.lower().split())

            if key not in fused_results:

                fused_results[key] = {
                    "chunk_id": result.get("chunk_id"),
                    "content": content,
                    "metadata": result.get("metadata", {}),
                    "rrf_score": 0.0,
                    "sources": []
                }

            item = fused_results[key]

            # Add this retrieval system's contribution.
            item["rrf_score"] += 1 / (rrf_k + rank)

            if source not in item["sources"]:
                item["sources"].append(source)

            # Preserve chunk ID if one source provides it.
            if not item["chunk_id"] and result.get("chunk_id"):
                item["chunk_id"] = result["chunk_id"]

            if source == "semantic":
                item["distance"] = result.get("distance")

            elif source == "keyword":
                item["bm25_score"] = result.get("bm25_score")

    ranked_results = sorted(
        fused_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]