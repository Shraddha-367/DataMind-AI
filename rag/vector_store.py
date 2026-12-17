from pathlib import Path
from functools import lru_cache

from langchain_core.documents import Document

from langchain_core.vectorstores import (
    InMemoryVectorStore
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from core.embeddings import get_embeddings


# ==========================================
# KNOWLEDGE BASE PATH
# ==========================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge_base"


# ==========================================
# STEP 1: LOAD DOCUMENTS
# ==========================================

def load_documents():

    documents = []

    if not KNOWLEDGE_DIR.exists():
        raise FileNotFoundError(
            "Knowledge base folder does not exist."
        )

    for path in sorted(KNOWLEDGE_DIR.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".txt", ".md"
        }:
            continue

        text = path.read_text(
            encoding="utf-8"
        ).strip()

        if not text:
            continue

        document = Document(
            page_content=text,

            metadata={
                "source": path.name
            }
        )

        documents.append(document)

    if not documents:

        raise ValueError(
            "No knowledge base documents found."
        )

    return documents


# ==========================================
# STEP 2: SPLIT DOCUMENTS
# ==========================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    chunks = splitter.split_documents(
        documents
    )

    for index, chunk in enumerate(chunks):

        chunk.metadata["chunk_id"] = (
            f"chunk_{index + 1}"
        )

    return chunks


# ==========================================
# STEP 3: CREATE VECTOR STORE
# ==========================================

@lru_cache(maxsize=1)
def get_vector_store():

    print("[RAG] Loading knowledge documents...")

    documents = load_documents()

    print(
        "[RAG] Documents loaded:",
        len(documents)
    )

    chunks = split_documents(documents)

    print(
        "[RAG] Chunks generated:",
        len(chunks)
    )

    embeddings = get_embeddings()

    store = InMemoryVectorStore(
        embedding=embeddings
    )

    store.add_documents(
        documents=chunks
    )

    print("[RAG] Vector index ready.")

    return store


# ==========================================
# STEP 4: SEMANTIC KNOWLEDGE RETRIEVAL
# ==========================================

def retrieve_knowledge(query: str, k: int = 3):

    if not query.strip():

        raise ValueError(
            "Search query cannot be empty."
        )

    k = max(1, min(k, 5))

    store = get_vector_store()

    matches = store.similarity_search_with_score(
        query=query,
        k=k
    )

    results = []

    for document, score in matches:

        results.append({

            "source": document.metadata.get(
                "source"
            ),

            "chunk_id": document.metadata.get(
                "chunk_id"
            ),

            "similarity_score": round(
                float(score), 4
            ),

            "content": document.page_content

        })

    return results
