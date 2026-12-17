from langchain_core.tools import tool

from rag.vector_store import retrieve_knowledge


@tool
def search_knowledge_base(query: str) -> dict:
    """Search company policies, business strategies
    and governance documents for relevant evidence."""

    try:

        results = retrieve_knowledge(
            query=query,
            k=3
        )

        return {
            "query": query,
            "documents_found": len(results),
            "results": results
        }

    except Exception as error:

        return {
            "error": str(error)
        }
