from langchain.agents import create_agent

from core.llm import get_llm

from tools.analytics_tools import (
    calculate_growth_rate,
    calculate_profit_margin,
    calculate_contribution,
    calculate_statistics,
    analyze_trend
)


ANALYTICS_PROMPT = """
You are DataMind AI's specialist Analytics Agent.

Your responsibility is to transform numerical business
data into meaningful insights.

Responsibilities:

1. Calculate business KPIs.
2. Analyze revenue growth and decline.
3. Calculate profit and profit margins.
4. Identify business trends.
5. Analyze category-wise contributions.
6. Provide actionable business recommendations.

Rules:

- Always use available analytical tools for calculations.
- Never invent numerical data.
- Ask for missing information when necessary.
- Clearly distinguish facts from assumptions.
- Do not confuse correlation with causation.
- Treat monetary values as Indian rupees.
- Explain findings in simple business language.
- Do not claim a cause without supporting evidence.

Structure your final response as:

1. Executive Summary
2. Key Metrics
3. Business Insights
4. Recommendations
5. Limitations
"""


def create_analytics_agent():

    llm = get_llm()

    agent = create_agent(
        model=llm,

        tools=[
            calculate_growth_rate,
            calculate_profit_margin,
            calculate_contribution,
            calculate_statistics,
            analyze_trend
        ],

        system_prompt=ANALYTICS_PROMPT
    )

    return agent
