from fastapi import APIRouter,HTTPException, status
from app.database.database import (
    create_index,
    get_index_name,
    delete_index as delete_pinecone_index
)
from app.schemas.index_schema import CreateIndexRequest

router=APIRouter(
    prefix="/api/indexes",
    tags=["Indexes"]
)

@router.post("/")
def create_new_index(request: CreateIndexRequest):

    try:
        message = create_index(
            name=request.name,
            dimension=request.dimension,
            metric=request.metric
        )

        if "already exists" in message:
            raise HTTPException(
                status_code=409,
                detail=message
            )

        return {
            "success": True,
            "message": message
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@router.get("/",status_code=status.HTTP_200_OK)
def get_indexes():
    try:
        indexes = get_index_name()
        return {
            "success": True,
            "count": len(indexes) if indexes else 0,
            "data": indexes
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{name}", status_code=status.HTTP_200_OK)
def delete_index(name: str):

    try:
        message = delete_pinecone_index(name)

        return {
            "success": True,
            "message": message
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    