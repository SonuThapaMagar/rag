from pydantic import BaseModel, Field
from typing import Literal


class CreateIndexRequest(BaseModel):
    name:str=Field(
        ...,
        min_length=1,
        max_length=45
    )
    dimension:int=Field(
        ...,
        gt=0
    )
    metric:Literal["cosine","euclidean","dotproduct"]="cosine"