
import asyncio

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from retrieval import (
    load_vector_store,
    retrieve_chunks,
    filter_relevant_chunks
)

from generation import generate_answer_async
from langchain_huggingface import HuggingFaceEmbeddings
from cache import InMemoryResponseCache


# ---------------------------------
# 1. Embedding model
# ---------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ---------------------------------
# 2. Initialize response cache
# ---------------------------------

response_cache = InMemoryResponseCache(
    embedding_model=embedding_model,
    ttl=3600,
    similarity_threshold=0.93
)

CACHE_NAMESPACE = "bright_future_academy_v1"


# ---------------------------------
# 3. FastAPI application
# ---------------------------------

app = FastAPI(
    title="Bright Future Academy RAG",
    description="Academic AI Assistant",
    version="1.0.0"
)


# ---------------------------------
# 4. Frontend configuration
# ---------------------------------

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

templates = Jinja2Templates(directory="templates")


# ---------------------------------
# 5. Request validation
# ---------------------------------

class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=1000
    )


# ---------------------------------
# 6. Load vector database once
# ---------------------------------

vector_store = load_vector_store()


# ---------------------------------
# 7. Frontend route
# ---------------------------------

@app.get("/", response_class=HTMLResponse)
def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )


# ---------------------------------
# 8. Async Chat API
# ---------------------------------

@app.post("/chat")
async def chat(request: ChatRequest):

    try:

        question = request.question.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty."
            )

        # ---------------------------------
        # Step 1: Exact cache lookup
        # ---------------------------------

        cached_response = response_cache.get_exact(
            question=question,
            namespace=CACHE_NAMESPACE
        )

        if cached_response:

            print("CACHE HIT: EXACT")

            return {
                "question": question,
                "answer": cached_response["answer"],
                "status": "success",
                "cache": "exact_hit"
            }

        # ---------------------------------
        # Step 2: Semantic cache lookup
        # ---------------------------------

        cached_response = await asyncio.to_thread(
            response_cache.get_semantic,
            question,
            CACHE_NAMESPACE
        )

        if cached_response:

            print("CACHE HIT: SEMANTIC")

            return {
                "question": question,
                "answer": cached_response["answer"],
                "status": "success",
                "cache": "semantic_hit"
            }

        print("CACHE MISS")

        # ---------------------------------
        # Step 3: Hybrid/semantic retrieval
        # ---------------------------------

        results = await asyncio.to_thread(
            retrieve_chunks,
            vector_store=vector_store,
            query=question,
            top_k=4
        )

        # Debug retrieval results
        print("\n" + "=" * 50)
        print("USER QUESTION:", question)
        print("=" * 50)

        for index, result in enumerate(results, start=1):

            print(f"\nResult {index}")
            print("Distance:", result["distance"])
            print("Content:", result["content"][:200])

        print("=" * 50)

        # ---------------------------------
        # Step 4: Relevance filtering
        # ---------------------------------

        relevant_chunks = filter_relevant_chunks(
            results,
            max_distance=1.35
        )

        # ---------------------------------
        # Step 5: Async LLM generation
        # ---------------------------------

        response = await generate_answer_async(
            question=question,
            retrieved_chunks=relevant_chunks
        )

        # ---------------------------------
        # Step 6: Save successful response
        # ---------------------------------

        if response["status"] == "success":

            await asyncio.to_thread(
                response_cache.set,
                question,
                response,
                CACHE_NAMESPACE
            )

        return {
            "question": question,
            "answer": response["answer"],
            "status": response["status"],
            "cache": "miss"
        }

    except HTTPException:
        raise

    except Exception as error:

        print("Chat API error:", repr(error))

        raise HTTPException(
            status_code=500,
            detail="Something went wrong while generating the answer."
        )
