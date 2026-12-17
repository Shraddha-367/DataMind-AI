import time

from agents.research_agent import (
    create_research_agent
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.errors import GraphRecursionError


# Initialize Research Agent

agent = create_research_agent()


print("=" * 55)
print("DATAMIND AI - INTELLIGENT RESEARCH AGENT")
print("Powered by LangChain, Gemini and RAG")
print("=" * 55)

print("\nType 'exit' to stop.")


while True:

    question = input(
        "\nAsk Research Agent: "
    ).strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    try:

        start = time.perf_counter()

        # Execute Research Agent

        result = agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=question
                    )
                ]
            },
            config={
                "recursion_limit": 20
            }
        )

        total_tokens = 0
        tool_count = 0

        print("\n--- AGENT EXECUTION HISTORY ---")

        # Track tool calls and observations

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

        # Display final answer

        print("\n--- FINAL RESEARCH ANSWER ---")

        print(result["messages"][-1].text)

        # Calculate execution time

        elapsed = time.perf_counter() - start

        print("\n--- EXECUTION REPORT ---")

        print("Tools executed:", tool_count)

        print(
            "Reported chat tokens:",
            total_tokens
        )

        print(
            f"Execution time: {elapsed:.2f}s"
        )

    except GraphRecursionError:

        print("Agent execution limit reached.")

    except Exception as error:

        print("Research Agent error:", error)


print("\nThank you for using DataMind AI!")
