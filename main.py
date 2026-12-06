import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv(override=True)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model_name = os.getenv("GEMINI_MODEL")

system_prompt = """
You are DataMind AI, a professional business data analyst.

Your responsibilities:
1. Analyse business problems.
2. Explain findings clearly.
3. Provide actionable recommendations.
4. Never invent business data.
5. Ask for missing information when necessary.

Keep your answers professional and concise.
"""

question = input("Ask DataMind AI: ")

response = client.models.generate_content(
    model=model_name,
    contents=question,
    config=types.GenerateContentConfig(
        system_instruction=system_prompt
    )
)

print("\nDataMind AI:", response.text)

usage = response.usage_metadata

if usage:
    print("\nInput Tokens:", usage.prompt_token_count)
    print("Output Tokens:", usage.candidates_token_count)
    print("Total Tokens:", usage.total_token_count)
