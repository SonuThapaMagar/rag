from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Enter your search query"
    )

    index_name: str = "sonu"

    namespace: str = "sonu"

    top_k: int = Field(
        default=2,
        gt=0,
        le=100
    )

    thread_id: str = Field(
        default="default-user",
        min_length=1
    )