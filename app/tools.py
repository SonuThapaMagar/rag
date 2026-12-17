from langchain_core.tools import tool
from app.database.database import search_documents

def format(results):
    texts=[r["text"] for r in results if r.get("text")]
    return "\n\n".join(texts) if texts else "No relevant documents found."

@tool("nepal_tool",description=(
    "Search the Nepal knowledge base: travel, trekking, culture, history, geography, and more. "
    "geography, food, history and anything specifically related to Nepal. "
    "Do not use this for question about artificial intelligence, programming, or anything unrelated to Nepal. "
))
def search_nepal_knowledge_base(query: str) -> str:
    return format(search_documents(query,index_name="nepal-rag",namespace="nepal",top_k=5))

@tool("personal_tool",description=(
    "Search the personal knowledge base: name, skills,experience,education. "
    "Do not use this for question about Nepal, travel, trekking, culture, history, geography, or anything unrelated to AI. "
))
def search_personal_knowledge_base(query: str) -> str:
    return format(search_documents(query,index_name="sonu",namespace="sonu",top_k=5))

tools=[search_nepal_knowledge_base, search_personal_knowledge_base]