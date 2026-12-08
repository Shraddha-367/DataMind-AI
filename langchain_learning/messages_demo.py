import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

load_dotenv(override=True)

llm = ChatGoogleGenerativeAI(
    model=os.getenv("GEMINI_MODEL"),
    api_key=os.getenv("GEMINI_API_KEY"),
    vertexai=False
)

messages = [
    SystemMessage(
        content="You are DataMind AI, an intelligent business analyst."
    )
]

while True:

    question = input("\nYou: ")

    if question.strip().lower() == "exit":
        break

    if not question.strip():
        continue

    messages.append(
        HumanMessage(content=question)
    )

    response = llm.invoke(messages)

    messages.append(response)

    print("\nDataMind AI:", response.content)

print("\n--- CONVERSATION HISTORY ---")

for message in messages:
    print(type(message).__name__)
    print(message.content)
    print("-" * 40)
