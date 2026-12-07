from pinecone import Pinecone, DenseVectorQuery
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("PINECONE_API")
embedding_model = os.getenv("EMBED_MODEL")
embedding_dimension = int(os.getenv("EMBED_DIM"))

#initialization of clinet
pc=Pinecone(api_key=api_key)


def create_index(name, dimension,metric):
    if pc.has_index(name):
        return f"Index '{name}' already exists."

    pc.create_index(
      name=name,
      dimension=dimension,
      metric=metric,
      spec={"serverless": {"cloud": "aws", "region": "us-east-1"}},
    )
    return f"Index '{name}' created successfully."

#list all indexes
def get_index_name():
    indexes=pc.list_indexes()
    if indexes:
        return [index.name for index in indexes]

    return None

#delete index
def delete_index(name):
    pc.delete_index(name)
    return f"Index '{name}' deleted successfully."