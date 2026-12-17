from typing import TypedDict

# Define the structure of the agent's state using TypedDict for type checking and clarity.
# basically isme konsa agent konsa work kr rha uski information store krne k liye TypedDict ka use kiya gya h.
class AgentState(TypedDict, total=False):

    # Original user input
    question: str

    # Supervisor decision
    route: str
    routing_reason: str

    # SQL Agent results
    sql_result: str
    database_evidence: list[dict]

    # Data Quality Agent results
    quality_report: dict
    quality_status: str
    quality_summary: str

    # Analytics Agent results
    analytics_result: str

    # Execution tracking
    execution_path: list[str]

    # Error handling
    error: str

    # Final response
    final_answer: str
