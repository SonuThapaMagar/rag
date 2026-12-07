# from fastapi import FastAPI
# from app.routes.index_routes import router as index_router
from app.chunk import create_chunk

# app=FastAPI()

# app.include_router(index_router)

chunk = create_chunk("./data.txt")
print(chunk)
print(chunk[0]["text"])

# @app.get("/")
# def root():
#     return {
#         "success": True,
#         "message": "Pinecone API is running"
#     }