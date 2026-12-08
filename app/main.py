from fastapi import FastAPI

from app.routes.index_routes import router as index_router
from app.routes.document_routes import router as document_router

app=FastAPI()

app.include_router(index_router)
app.include_router(document_router)


@app.get("/")
def root():
    return {
        "success": True,
        "message": "Pinecone API is running"
    }

