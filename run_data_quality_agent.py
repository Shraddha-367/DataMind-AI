import time

from agents.data_quality_agent import (
    create_data_quality_agent
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.errors import GraphRecursionError


agent = create_data_quality_agent()

print("Welcome to DataMind AI!")
print("Intelligent Data Quality Agent")
print("Type 'exit' to stop.")


while True:

    question = input("\nAsk Data Quality Agent: ")

    if question.strip().lower() == "exit":
        break

    if not question.strip():
        continue

    try:

        start = time.perf_counter()

        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(content=question)
                ]
            },
            config={"recursion_limit": 25}
        )

        total_tokens = 0
        tool_count = 0

        print("\n--- AGENT EXECUTION HISTORY ---")

        for message in result["messages"]:

            if isinstance(message, AIMessage):

                if message.usage_metadata:
                    total_tokens += (
                        message.usage_metadata.get(
                            "total_tokens", 0
                        ) or 0
                    )

                for call in message.tool_calls:

                    print("\n[TOOL SELECTED]", call["name"])
                    print("[ARGUMENTS]", call["args"])

            elif isinstance(message, ToolMessage):

                tool_count += 1

                print("[TOOL EXECUTED]", message.name)
                print("[OBSERVATION]", message.content)

        elapsed = time.perf_counter() - start

        print("\n--- EXECUTION REPORT ---")

        print("Tools executed:", tool_count)
        print("Reported total tokens:", total_tokens)
        print(f"Execution time: {elapsed:.2f}s")

        print("\n--- FINAL DATA QUALITY REPORT ---")

        print(result["messages"][-1].text)

    except GraphRecursionError:

        print("Agent stopped: execution limit reached.")

    except Exception as error:

        print("Agent error:", error)
