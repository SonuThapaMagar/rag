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

#embed texts
def embed_texts(texts,input_type="passage"):
    vectors=[]
    for i in range(0,len(texts),96):
        batch=texts[i:i+96]
        response=pc.inference.embed(
            model=embedding_model,
            inputs=batch, 
            parameters={"input_type":input_type,
                        "truncate":"END"},
        )
        vectors.extend([item["values"] for item in response])
    return vectors

#save chunks to pinecone
def save_chunks_to_pinecone(chunks,index_name, namespace="nepal", batch_size=96):
    index=pc.Index(index_name)
    total=0
    
    for i in range(0, len(chunks), batch_size):
        batch=chunks[i:i+batch_size]
        vector=embed_texts([c["text"] for c in batch], input_type="passage")
        records=[
            {
                "id": f"chunks-{c['id']}",
                "values":vec,
                "metadata":{
                    "question":c["question"],
                    "answer":c["answer"],
                    # "text":c["text"],
                },
            }
            for c, vec in zip(batch, vector)
        ]
        index.upsert(vectors=records, namespace=namespace)
        total+=len(records)
    return f"Saved {total} chunks to index '{index_name}(namespace '{namespace}')"

#search documents
def search_documents(query, index_name="test", namespace="nepal", top_k=2):
    index=pc.Index(index_name)
    query_vector=embed_texts([query], input_type="query")[0]
    response=index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
    )

    results=[]
    for m in response.matches:
        meta=m.metadata or {}
        results.append({
            "id":m.id,
            "score":m.score,
            "question":meta.get("question"),
            "answer":meta.get("answer"),
            "text":meta.get("text"),
        })
    return results
