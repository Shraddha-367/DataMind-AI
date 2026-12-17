import os

from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings
)

load_dotenv(override=True)


def get_embeddings():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing."
        )

    return GoogleGenerativeAIEmbeddings(
        model=os.getenv(
            "GEMINI_EMBEDDING_MODEL",
            "gemini-embedding-001"
        ),
        google_api_key=api_key,
        vertexai=False
    )
