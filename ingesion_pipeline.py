
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import re
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter
)


### -------- Load DATA ---------
def load_document(file_path="docs/academic.md"):
    """
    Load a Markdown document using LangChain TextLoader.

    Args:
        file_path: Path of the Markdown file.

    Returns:
        List of LangChain Document objects.
    """

    path = Path(file_path)

    # Check whether the file exists
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    # Check whether the provided path is a file
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    # Load Markdown content
    loader = TextLoader(
        str(path),
        encoding="utf-8"
    )

    documents = loader.load()

    return documents




### -------- Clean Load DATA ---------
def clean_documents(documents: list[Document]) -> list[Document]:
    """
    Clean loaded documents while preserving their metadata
    and Markdown structure.
    """

    cleaned_documents = []

    for doc in documents:

        text = doc.page_content

        # Normalize Windows and old Mac line endings
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")

        # Remove trailing whitespace from each line
        lines = [line.rstrip() for line in text.split("\n")]
        text = "\n".join(lines)

        # Replace 3 or more consecutive newlines with 2
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove whitespace from beginning and end
        text = text.strip()

        # Create a new Document and preserve metadata
        cleaned_doc = Document(
            page_content=text,
            metadata=doc.metadata.copy()
        )

        cleaned_documents.append(cleaned_doc)

    return cleaned_documents

### -------- Create Chunks ---------

def chunk_documents(
    documents: list[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 100
) -> list[Document]:

    """
    Split documents using Markdown headings
    and recursive character splitting.
    """

    # Step 1: Define Markdown heading levels
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3")
    ]

    # Step 2: Initialize Markdown splitter
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )

    header_documents = []

    # Step 3: Split each document by Markdown headings
    for doc in documents:

        splits = markdown_splitter.split_text(
            doc.page_content
        )

        # Preserve original document metadata
        for split in splits:

            new_doc = Document(
                page_content=split.page_content,
                metadata={
                    **doc.metadata,
                    **split.metadata
                }
            )

            header_documents.append(new_doc)

    # Step 4: Initialize recursive splitter
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Step 5: Apply character-based splitting
    final_chunks = recursive_splitter.split_documents(
        header_documents
    )

    # Step 6: Remove empty chunks
    final_chunks = [
        chunk for chunk in final_chunks
        if chunk.page_content.strip()
    ]

    return final_chunks

### ---- Validation chunks -----------
def validate_chunks(chunks):
    """
    Validate chunks before generating embeddings.
    """

    if not chunks:
        raise ValueError("No chunks were generated!")

    errors = []

    for index, chunk in enumerate(chunks):

        # 1. Check empty content
        if not chunk.page_content.strip():
            errors.append(f"Chunk {index}: Empty content")

        # 2. Check source metadata
        if not chunk.metadata.get("source"):
            errors.append(f"Chunk {index}: Missing source metadata")

        # 3. Check section metadata
        if not chunk.metadata.get("Header 2"):
            errors.append(f"Chunk {index}: Missing Header 2 metadata")

        # 4. Check question/header metadata
        if not chunk.metadata.get("Header 3"):
            errors.append(f"Chunk {index}: Missing Header 3 metadata")

    if errors:
        error_message = "\n".join(errors)
        raise ValueError(f"Chunk validation failed:\n{error_message}")

    print(f"Chunk validation successful!")
    print(f"Total valid chunks: {len(chunks)}")

    return True


#### ---- Generate Embeddings -----
def generate_embeddings(chunks):

    if not chunks:
        raise ValueError("No chunks available for embedding!")

    # Load embedding model
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    # Generate embeddings
    texts = [chunk.page_content for chunk in chunks]

    embeddings = embedding_model.embed_documents(texts)

    # Validate embeddings
    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count!")

    for index, embedding in enumerate(embeddings):

        if not embedding:
            raise ValueError(f"Empty embedding at index {index}")

        if len(embedding) != 384:
            raise ValueError(
                f"Unexpected embedding dimension at index {index}"
            )

    print("Embedding generation successful!")
    print(f"Total chunks: {len(chunks)}")
    print(f"Total embeddings: {len(embeddings)}")
    print(f"Embedding dimensions: {len(embeddings[0])}")

    return embeddings

### store embeddings in vector store
def store_in_vector_db(chunks):

    if not chunks:
        raise ValueError("No chunks available!")

    # Load embedding model
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Create ChromaDB vector store
    vector_store = Chroma(
        collection_name="academic_knowledge",
        embedding_function=embedding_model,
        persist_directory="./chroma_db"
    )

    # Generate unique IDs
    ids = [
        f"academic_chunk_{i}"
        for i in range(len(chunks))
    ]

    # Generate embeddings and store everything
    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print("Vector storage successful!")
    print(f"Stored chunks: {len(chunks)}")
    print("Collection: academic_knowledge")
    print("Database: ./chroma_db")

    return vector_store

def main():
    documents = load_document()
    cleaned_docs =clean_documents(documents)
    chunks = chunk_documents(cleaned_docs)
    validate_ch = validate_chunks(chunks)
    embeddings = generate_embeddings(chunks)
    vector_db = store_in_vector_db(chunks)
    


if __name__ == "__main__":
    main()
