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

question = input("Ask DataMind AI: ")

response = client.models.generate_content(
    model=model_name,
    contents=question,
    config=types.GenerateContentConfig(
        system_instruction="Use tools for business calculations.",
        tools=[
            calculate_revenue,
            calculate_profit,
            calculate_profit_margin
        ],
        automatic_function_calling=
            types.AutomaticFunctionCallingConfig(
                disable=True
            )
    )
)

print("\n--- FUNCTION CALLS ---")
print(response.function_calls)
