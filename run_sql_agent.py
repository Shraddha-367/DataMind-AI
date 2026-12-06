import os
from dotenv import load_dotenv
from google import genai

from agents.sql_agent import create_sql_agent

load_dotenv(override=True)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model_name = os.getenv("GEMINI_MODEL")

sql_agent = create_sql_agent(
    client=client,
    model=model_name
)

print("Welcome to DataMind AI!")
print("Intelligent SQL Agent")
print("Ask questions about your business database.")
print("Type 'exit' to stop.")

while True:

    question = input("\nAsk SQL Agent: ")

    if question.strip().lower() == "exit":
        break

    if not question.strip():
        continue

    answer = sql_agent.run(question)

    print("\nFINAL ANSWER:", answer)
