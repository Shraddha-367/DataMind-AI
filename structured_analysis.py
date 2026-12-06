import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv(override=True)

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model_name = os.getenv("GEMINI_MODEL")


# Define expected output structure
class BusinessAnalysis(BaseModel):
    problem: str
    findings: list[str]
    recommendations: list[str]
    requires_more_data: bool


system_prompt = """
You are DataMind AI, a professional business analyst.

Analyse only the information provided by the user.
Do not invent facts or business statistics.
Identify missing information when necessary.
"""


question = input("Enter business problem: ")

response = client.models.generate_content(
    model=model_name,
    contents=question,
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        response_schema=BusinessAnalysis
    )
)

# Convert and validate JSON response
result = BusinessAnalysis.model_validate_json(
    response.text
)

print("\nProblem:", result.problem)

print("\nFindings:")
for finding in result.findings:
    print("-", finding)

print("\nRecommendations:")
for recommendation in result.recommendations:
    print("-", recommendation)

print("\nMore data required:",
      result.requires_more_data)

print("\nRaw structured output:")
print(result.model_dump_json(indent=2))
