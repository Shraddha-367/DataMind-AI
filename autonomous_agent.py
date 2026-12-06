# Agar agent_engine.py hamare system ka engine hai, toh autonomous_agent.py us engine ko
#  configure aur use karne wali application hai.
import os
from dotenv import load_dotenv
from google import genai

from core.agent_engine import AgentEngine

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

instructions = """
You are DataMind AI, an intelligent business analyst.

Rules:
1. Use available tools for business calculations.
2. Never invent business data.
3. Ask for missing information.
4. Use tool results as evidence.
5. Stop calling tools when the task is complete.
6. Explain final results clearly.
"""

agent = AgentEngine(
    client=client,
    model=model_name,
    tools=[
        calculate_revenue,
        calculate_profit,
        calculate_profit_margin
    ],
    instructions=instructions,
    max_steps=10
)

print("Welcome to DataMind AI!")
print("Custom Agent Execution Engine")
print("Type 'exit' to stop.")

while True:

    question = input("\nAsk DataMind AI: ")

    if question.strip().lower() == "exit":
        break

    if not question.strip():
        continue

    answer = agent.run(question)

    print("\nFINAL ANSWER:", answer)
