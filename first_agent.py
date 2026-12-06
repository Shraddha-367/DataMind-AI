import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools.business_tools import (
    calculate_revenue,
    calculate_profit,
    calculate_profit_margin
)

load_dotenv(override=True)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model_name = os.getenv("GEMINI_MODEL")

system_prompt = """
You are DataMind AI, an intelligent business analyst.

Use the available tools for business calculations.
Never invent revenue, cost or other business data.
Ask the user when required information is missing.
Explain calculation results clearly.
"""

chat = client.chats.create(
    model=model_name,
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[
            calculate_revenue,
            calculate_profit,
            calculate_profit_margin
        ]
    )
)

print("Welcome to DataMind AI Agent!")
print("Type 'exit' to stop.")

while True:

    question = input("\nAsk DataMind AI: ")

    if question.strip().lower() == "exit":
        break

    response = chat.send_message(question)

    print("\nDataMind AI:", response.text)
