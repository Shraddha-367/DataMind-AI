import time

from workflows.business_graph import (
    build_business_graph
)

from langgraph.errors import GraphRecursionError


app = build_business_graph()


print("=" * 55)
print("              DATAMIND AI")
print("    Intelligent Multi-Agent Intelligence System")
print("         Powered by LangChain and LangGraph")
print("=" * 55)

print("\nType 'exit' to stop.")


while True:

    question = input(
        "\nAsk DataMind AI: "
    ).strip()

    if question.lower() == "exit":
        break

    if not question:
        continue

    try:

        start = time.perf_counter()

        result = app.invoke(
            {
                "question": question,
                "execution_path": []
            },
            config={"recursion_limit": 15}
        )

        elapsed = time.perf_counter() - start

        print("\n" + "=" * 55)

        print("FINAL ANSWER")

        print("=" * 55)

        print(result.get(
            "final_answer",
            "No answer generated."
        ))

        print("\n--- WORKFLOW EXECUTION REPORT ---")

        print(
            "Selected route:",
            result.get("route", "Unknown")
        )

        path = result.get(
            "execution_path", []
        )

        print(
            "Execution path:",
            " -> ".join(path)
        )

        print(
            "Graph nodes executed:",
            len(path)
        )

        if result.get("quality_status"):

            print(
                "Quality status:",
                result["quality_status"]
            )

        if result.get("error"):
            print("Workflow status: FAILED")

        else:
            print("Workflow status: FINISHED")

        print(
            f"Execution time: {elapsed:.2f}s"
        )

    except GraphRecursionError:

        print("Workflow execution limit reached.")

    except Exception as error:

        print("Workflow error:", error)


print("\nThank you for using DataMind AI!")
