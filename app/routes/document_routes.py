from fastapi import APIRouter, UploadFile, File, Form, HTTPException
import tempfile
import os
import traceback

from app.database.database import (
    save_chunks_to_pinecone,
    search_documents
)

from app.chunk import create_chunk
from app.schemas.document_schema import SearchRequest
from app.client import get_general_info
from app.agents import agent
from app.agents import run_agent

router = APIRouter(
    prefix="/api/documents",
    tags=["Documents"]
)


# UPLOAD DOCUMENT
@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    index_name: str = Form("sonu"),
    namespace: str = Form("sonu")
):

    temp_path = None

    try:
        # Validate file extension
        if not file.filename or not file.filename.lower().endswith(".txt"):
            raise HTTPException(
                status_code=400,
                detail="Only .txt files are supported."
            )

        # Read uploaded file
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        # Create temporary file
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".txt",
            delete=False
        ) as temp_file:

            temp_file.write(content)
            temp_path = temp_file.name
        print("STEP 1: File uploaded successfully")

        # Create chunks
        chunks = create_chunk(temp_path)
        print("STEP 2: Chunks generated:", len(chunks))
        if not chunks:
            raise HTTPException(
                status_code=400,
                detail="No chunks were generated."
            )
        print("STEP 3: Sending chunks to Pinecone")
        # Save chunks and embeddings to Pinecone
        message = save_chunks_to_pinecone(
            chunks=chunks,
            index_name=index_name,
            namespace=namespace
        )
        print("STEP 4: Successfully saved to Pinecone")
        return {
            "success": True,
            "filename": file.filename,
            "total_chunks": len(chunks),
            "message": message
        }

    except HTTPException:
        raise

    except Exception as e:
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        # Remove temporary file
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# SEARCH DOCUMENTS
@router.post("/search")
def search_document(request: SearchRequest):

    try:

        results = search_documents(
            query=request.query,
            index_name=request.index_name,
            namespace=request.namespace,
            top_k=request.top_k
        )

        return {
            "success": True,
            "query": request.query,
            "total_results": len(results),
            "data": results
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@router.post("/ask")
def ask_question(request: SearchRequest):
    try:
        # Retrieve relevant chunks from Pinecone
        results = search_documents(
            query=request.query,
            index_name=request.index_name,
            namespace=request.namespace,
            top_k=request.top_k
        )

        # Check whether relevant information exists
        if not results:
            return {
                "success": True,
                "question": request.query,
                "answer": "I don't know.",
                "sources": []
            }

        # Extract context from retrieved chunks
        context = "\n\n".join(
            [
                f"Question: {item['question']}\nAnswer: {item['answer']}"
                for item in results
            ]
        )

        # Generate answer using Gemini
        answer = get_general_info(
            query=request.query,
            context=context
        )

        # Return response
        return {
            "success": True,
            "question": request.query,
            "answer": answer,
            "sources": [
                {
                    "id": item["id"],
                    "score": item["score"],
                    "question": item["question"]
                }
                for item in results
            ]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/ask-agent")
def ask_agent(request: SearchRequest):

    try:

        # Unique conversation ID for each chat
        thread_id = request.thread_id

        # LangGraph configuration
        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        # Run the LangChain agent
        response = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": request.query
                    }
                ]
            },
            config=config
        )

        # Get the final AI response
        answer = response["messages"][-1].content

        return {
            "success": True,
            "question": request.query,
            "answer": answer,
            "thread_id": thread_id
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@router.post("/ask-langgraph")
def ask_langgraph(request: SearchRequest):

    try:

        answer = run_agent(
            query=request.query,
            thread_id=request.thread_id
        )

        return {
            "success": True,
            "question": request.query,
            "answer": answer,
            "thread_id": request.thread_id
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )