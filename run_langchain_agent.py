from agents.langchain_sql_agent import create_langchain_sql_agent
from langchain_core.messages import HumanMessage
from langgraph.errors import GraphRecursionError

agent = create_langchain_sql_agent()

print("Welcome to DataMind AI!")
print("LangChain Powered SQL Agent")
print("Type 'exit' to stop.")

while True:

    question = input("\nAsk DataMind AI: ")

    if question.strip().lower() == "exit":
        break

    if not question.strip():
        continue

    try:
        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config={"recursion_limit": 20}
        )

        print("\n--- AGENT EXECUTION HISTORY ---")

        for message in result["messages"]:
            message.pretty_print()

        print("\n--- FINAL ANSWER ---")

        print(result["messages"][-1].content)

    except GraphRecursionError:
        print("Agent stopped: execution limit reached.")

    except Exception as error:
        print("Agent error:", error)
