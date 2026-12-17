import json
import time

from agents.visualization_agent import (
    create_visualization_agent
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.errors import GraphRecursionError


agent = create_visualization_agent()


print("=" * 60)

print("DATAMIND AI - VISUALIZATION AGENT")

print("Intelligent Business Chart Generation")

print("=" * 60)

print("\nType 'exit' to stop.")


while True:

    question = input(
        "\nAsk Visualization Agent: "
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
                    HumanMessage(content=question)
                ]
            },
            config={
                "recursion_limit": 25
            }
        )

        charts = []

        tool_count = 0

        total_tokens = 0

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

                if getattr(message, "status", "") == "error":
                    continue

                try:

                    data = json.loads(message.content)

                except (TypeError, ValueError):

                    continue

                if not isinstance(data, dict):
                    continue

                if (
                    data.get("status") == "success"
                    and data.get("file_path")
                ):

                    charts.append(data["file_path"])


        # Final response

        print("\n--- FINAL VISUALIZATION REPORT ---")

        print(result["messages"][-1].text)


        # Generated charts

        print("\n--- GENERATED CHARTS ---")

        if charts:

            for path in charts:

                print("[CHART]", path)

        else:

            print("No successful chart generated.")


        # Execution report

        elapsed = time.perf_counter() - start

        print("\n--- EXECUTION REPORT ---")

        print("Tools executed:", tool_count)

        print("Charts generated:", len(charts))

        print("Reported chat tokens:", total_tokens)

        print(f"Execution time: {elapsed:.2f}s")


    except GraphRecursionError:

        print("Agent execution limit reached.")

    except Exception as error:

        print("Visualization Agent error:", error)


print("\nThank you for using DataMind AI!")
