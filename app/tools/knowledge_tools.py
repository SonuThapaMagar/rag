from langchain.tools import tool

from app.database.database import search_documents


def format_results(results):
    """
    Convert retrieved Pinecone documents
    into readable text for the LLM.
    """

    if not results:
        return "No relevant information found."

    texts = []

    for result in results:
        texts.append(
            f"""
Question: {result.get("question", "")}

Answer: {result.get("answer", "")}
"""
        )

    return "\n\n".join(texts)


@tool
def search_nepal_knowledge(query: str) -> str:
    """
    Search the Nepal knowledge base.

    Use this tool for questions about Nepal,
    including geography, history, culture,
    tourism, trekking, and food.
    """

    results = search_documents(
        query=query,
        index_name="nepal",
        namespace="nepal",
        top_k=5
    )

    return format_results(results)


@tool
def search_personal_knowledge(query: str) -> str:
    """
    Search Sonu's personal knowledge base.

    Use this tool for questions about his
    education, skills, projects, experience,
    career, and personal portfolio.
    """

    results = search_documents(
        query=query,
        index_name="sonu",
        namespace="sonu",
        top_k=5
    )

    return format_results(results)