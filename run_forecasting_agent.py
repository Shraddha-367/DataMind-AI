import time

from agents.forecasting_agent import (
    create_forecasting_agent
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.errors import GraphRecursionError


agent = create_forecasting_agent()


print("=" * 55)
print("DATAMIND AI - FORECASTING AGENT")
print("Predictive Analytics and Time-Series Forecasting")
print("=" * 55)

print("\nDataset: Synthetic demonstration revenue.")
print("Type 'exit' to stop.")


while True:

    question = input(
        "\nAsk Forecasting Agent: "
    ).strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    try:

        start = time.perf_counter()

        result = agent.invoke(

            {
                "messages": [
                    HumanMessage(
                        content=question
                    )
                ]
            },

            config={
                "recursion_limit": 25
            }
        )

        tokens = 0

        tool_count = 0

        print("\n--- EXECUTION HISTORY ---")

        for message in result["messages"]:

            if isinstance(message, AIMessage):

                if message.usage_metadata:

                    tokens += (
                        message.usage_metadata.get(
                            "total_tokens", 0
                        ) or 0
                    )

                for call in message.tool_calls:

                    print(
                        "\n[TOOL SELECTED]",
                        call["name"]
                    )

                    print(
                        "[ARGUMENTS]",
                        call["args"]
                    )

            elif isinstance(message, ToolMessage):

                tool_count += 1

                print(
                    "\n[TOOL EXECUTED]",
                    message.name
                )

                print(
                    "[OBSERVATION]",
                    message.content
                )

        print("\n--- FINAL FORECASTING REPORT ---")

        print(
            result["messages"][-1].text
        )

        elapsed = time.perf_counter() - start

        print("\n--- EXECUTION REPORT ---")

        print("Tools executed:", tool_count)

        print("Reported chat tokens:", tokens)

        print(
            f"Execution time: {elapsed:.2f}s"
        )

    except GraphRecursionError:

        print("Agent execution limit reached.")

    except Exception as error:

        print("Forecasting Agent error:", error)


print("\nThank you for using DataMind AI!")
