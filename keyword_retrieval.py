import re
from rank_bm25 import BM25Okapi




QUERY_SYNONYMS = {
    "inter": [
        "intermediate",
        "fsc",
        "class 11",
        "class 12"
    ],

    "bachon": [
        "bhai",
        "behan",
        "second child"
    ],

    "kami": [
        "discount",
        "chhoot",
        "reduction"
    ],

    "fee": [
        "fees",
        "mahana",
        "monthly"
    ],

    "computer": [
        "computer science"
    ]
}

def tokenize(text: str) -> list[str]:
    """
    Convert text into lowercase tokens.
    Supports English, numbers and Urdu/Roman Urdu words.
    """
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


class BM25Index:

    def __init__(self, documents: list[dict]):

        if not documents:
            raise ValueError("No documents found for BM25 indexing.")

        self.documents = documents

        # Tokenize all document chunks once.
        tokenized_corpus = [
            tokenize(doc["content"])
            for doc in documents
        ]

        # Build BM25 index.
        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"BM25 index created: {len(documents)} chunks")

    @classmethod
    def from_vector_store(cls, vector_store):

        # Read existing chunks from ChromaDB.
        data = vector_store._collection.get(
            include=["documents", "metadatas"]
        )

        documents = []

        for i, content in enumerate(data["documents"]):

            documents.append({
                "chunk_id": data["ids"][i],
                "content": content,
                "metadata": data["metadatas"][i] or {}
            })

        return cls(documents)

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        # Expand query with known synonyms.
        expanded_tokens = list(query_tokens)

        for token in query_tokens:

            synonyms = QUERY_SYNONYMS.get(token, [])

            for synonym in synonyms:
                expanded_tokens.extend(tokenize(synonym))

        # Remove duplicate tokens while preserving order.
        expanded_tokens = list(dict.fromkeys(expanded_tokens))

        # Calculate BM25 scores.
        scores = self.bm25.get_scores(expanded_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index])

            if score <= 0:
                continue

            document = self.documents[index]

            results.append({
                "chunk_id": document["chunk_id"],
                "content": document["content"],
                "metadata": document["metadata"],
                "bm25_score": score
            })

            if len(results) >= top_k:
                break

        return results