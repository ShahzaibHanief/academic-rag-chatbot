
import time
import hashlib
import threading
import numpy as np


class InMemoryResponseCache:

    def __init__(
        self,
        embedding_model,
        ttl=3600,
        similarity_threshold=0.93
    ):

        self.embedding_model = embedding_model
        self.ttl = ttl
        self.similarity_threshold = similarity_threshold

        self.exact_cache = {}
        self.semantic_cache = {}

        self.lock = threading.Lock()

        self.hits = 0
        self.misses = 0

    # ---------------------------------
    # Normalize question
    # ---------------------------------

    @staticmethod
    def normalize(question):

        return " ".join(question.lower().strip().split())

    # ---------------------------------
    # Generate cache key
    # ---------------------------------

    @staticmethod
    def make_key(question, namespace="default"):

        text = f"{namespace}:{InMemoryResponseCache.normalize(question)}"

        return hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

    # ---------------------------------
    # Remove expired entries
    # ---------------------------------

    def cleanup(self):

        current_time = time.time()

        with self.lock:

            self.exact_cache = {
                key: value
                for key, value in self.exact_cache.items()
                if current_time - value["created_at"] < self.ttl
            }

            self.semantic_cache = {
                key: value
                for key, value in self.semantic_cache.items()
                if current_time - value["created_at"] < self.ttl
            }

    # ---------------------------------
    # Exact cache lookup
    # ---------------------------------

    def get_exact(self, question, namespace="default"):

        key = self.make_key(question, namespace)

        with self.lock:

            item = self.exact_cache.get(key)

            if item is None:
                return None

            if time.time() - item["created_at"] >= self.ttl:

                del self.exact_cache[key]
                return None

            self.hits += 1

            return item["response"].copy()

    # ---------------------------------
    # Semantic cache lookup
    # ---------------------------------

    def get_semantic(self, question, namespace="default"):

        query_vector = self.embedding_model.embed_query(
            question
        )

        query_vector = np.array(query_vector, dtype=np.float32)

        query_norm = np.linalg.norm(query_vector)

        if query_norm == 0:
            return None

        best_score = -1
        best_response = None

        with self.lock:

            current_time = time.time()

            for item in self.semantic_cache.values():

                if item["namespace"] != namespace:
                    continue

                if current_time - item["created_at"] >= self.ttl:
                    continue

                stored_vector = item["embedding"]

                stored_norm = np.linalg.norm(stored_vector)

                if stored_norm == 0:
                    continue

                similarity = float(
                    np.dot(query_vector, stored_vector)
                    / (query_norm * stored_norm)
                )

                if similarity > best_score:

                    best_score = similarity
                    best_response = item["response"]

            if best_score >= self.similarity_threshold:

                self.hits += 1

                return best_response.copy()

        return None

    # ---------------------------------
    # Save response
    # ---------------------------------

    def set(self, question, response, namespace="default"):

        if response.get("status") != "success":
            return

        normalized = self.normalize(question)

        if not normalized:
            return

        key = self.make_key(question, namespace)

        # Generate local embedding
        vector = self.embedding_model.embed_query(
            question
        )

        vector = np.array(vector, dtype=np.float32)

        item = {
            "response": response.copy(),
            "embedding": vector,
            "namespace": namespace,
            "created_at": time.time()
        }

        with self.lock:

            self.exact_cache[key] = item
            self.semantic_cache[key] = item

    # ---------------------------------
    # Cache statistics
    # ---------------------------------

    def stats(self):

        total = self.hits + self.misses

        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(
                self.hits / total * 100, 2
            ) if total else 0,
            "exact_entries": len(self.exact_cache),
            "semantic_entries": len(self.semantic_cache)
        }
