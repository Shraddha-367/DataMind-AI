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
You are DataMind AI, a professional business analyst.
Remember the information provided in this conversation.
Never invent business data.
Keep your answers concise.
"""

chat = client.chats.create(
    model=model_name,
    config=types.GenerateContentConfig(
        system_instruction=system_prompt
    )
)

print("Welcome to DataMind AI!")
print("Type 'exit' to stop.")

while True:

    question = input("\nAsk DataMind AI: ")

    if question.strip().lower() == "exit":
        break

    response = chat.send_message(question)

    print("\nDataMind AI:", response.text)

    usage = response.usage_metadata

    if usage:
        print("Input tokens:", usage.prompt_token_count)
        print("Output tokens:", usage.candidates_token_count)
        print("Total tokens:", usage.total_token_count)
