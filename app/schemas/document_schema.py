from pydantic import BaseModel, Field

class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Enter your search query"
    )

    index_name: str = "test"

    namespace: str = "nepal"

    top_k: int = Field(
        default=2,
        gt=0,
        le=100
    )