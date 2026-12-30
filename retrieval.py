from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Load model once
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


# Connect database once
vector_store = Chroma(
    collection_name="academic_knowledge",
    embedding_function=embedding_model,
    persist_directory="./chroma_db"
)


def load_vector_store():

    print("Vector database ready!")

    return vector_store
# def load_vector_store():

#     # Load the same embedding model used during ingestion
#     embedding_model = HuggingFaceEmbeddings(
#         model_name="sentence-transformers/all-MiniLM-L6-v2",
#         model_kwargs={"device": "cpu"},
#         encode_kwargs={"normalize_embeddings": True}
#     )

#     # Connect to existing ChromaDB
#     vector_store = Chroma(
#         collection_name="academic_knowledge",
#         embedding_function=embedding_model,
#         persist_directory="./chroma_db"
#     )

#     print("Vector database connected successfully!")

#     return vector_store

def retrieve_chunks(vector_store, query, top_k=3):

    if not query or not query.strip():
        raise ValueError("Query cannot be empty!")

    # Search similar chunks
    results = vector_store.similarity_search_with_score(
        query=query,
        k=top_k
    )

    retrieved_chunks = []

    for document, score in results:

        retrieved_chunks.append({
            "content": document.page_content,
            "metadata": document.metadata,
            "distance": score
        })

    return retrieved_chunks


def filter_relevant_chunks(results, max_distance=0.50):

    relevant_chunks = []

    for result in results:

        if result["distance"] <= max_distance:
            relevant_chunks.append(result)

    return relevant_chunks

if __name__ == "__main__":

    vector_store = load_vector_store()

    print("Vector store loaded successfully!")

    # query = "Class 9 ki monthly fees kitni hai?"
    query = "Academy mein fsc ka result"
    
    

    results = retrieve_chunks(
        vector_store=vector_store,
        query=query,
        top_k=3
    )

    filter_results = filter_relevant_chunks(results)

    for index, result in enumerate(filter_results, start=1):

        print(f"\nDocument {index}")
        print("-" * 50)

        print("Content:", result["content"])
        print("Metadata:", result["metadata"])
        print("Distance:", result["distance"])