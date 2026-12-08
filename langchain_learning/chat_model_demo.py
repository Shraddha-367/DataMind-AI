import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv(override=True)

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL"),
    api_key=os.getenv("GEMINI_API_KEY"),
    vertexai=False,
    max_retries=2
)

question = input("Ask DataMind AI: ")

response = llm.invoke(question)

print("\n--- ANSWER ---")
print(response.content)

print("\n--- RESPONSE TYPE ---")
print(type(response))

print("\n--- TOKEN USAGE ---")
print(response.usage_metadata)

print("\n--- RESPONSE METADATA ---")
print(response.response_metadata)

print("\n--- TOOL CALLS ---")
print(response.tool_calls)
