from typing import Literal #literal is used to specify that a variable can only take on a specific set of 
# values. In this case, it is used to define the possible routes that the Supervisor Agent can select.

from pydantic import BaseModel, Field
# pydantic is a data validation and settings management library for Python.
#  It uses Python type annotations to validate data and provide helpful error messages. In this code, it is used to define the structure of the routing decision made by the Supervisor Agent.
from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from core.llm import get_llm


class RoutingDecision(BaseModel):

    route: Literal[
        "sql",
        "quality",
        "analytics",
        "business_analysis",
        "unsupported"
    ] = Field(
        description="The most appropriate workflow."
    )

    reason: str = Field(
        description="Brief justification for the route."
    )


SUPERVISOR_PROMPT = """
You are the Supervisor Agent of DataMind AI.

Your responsibility is to select the appropriate
workflow for the user's business question.

Available routes:

1. sql
   Use for simple database retrieval requests,
   such as total revenue, customer count,
   product information or sales records.

2. quality
   Use for database quality audits, missing
   values, duplicates, invalid values,
   referential integrity and outliers.

3. analytics
   Use when the user has supplied all numerical
   information required for calculations.

4. business_analysis
   Use for database-dependent business analysis,
   revenue comparisons, trends, recommendations
   and financial performance investigations.

   This workflow retrieves database information,
   performs mandatory quality checks and then
   runs analytical operations.

5. unsupported
   Use for unrelated tasks, database modifications,
   forecasting requests or other capabilities
   that are not currently implemented.

Rules:

- Select exactly one route.
- Do not answer the business question yourself.
- Never select analytics if required database
  information has not been supplied.
- Never invent information.
- Never attempt database modification.
- Provide a brief routing justification.
"""


def select_route(question: str) -> RoutingDecision:

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        RoutingDecision
    )

    decision = structured_llm.invoke([
        SystemMessage(content=SUPERVISOR_PROMPT),
        HumanMessage(content=question)
    ])

    return decision
