from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class BusinessState(TypedDict):
    revenue: float
    cost: float
    profit: float
    profit_margin: float


def calculate_profit(state: BusinessState):

    profit = state["revenue"] - state["cost"]

    print("[NODE 1] Profit calculated:", profit)

    return {"profit": profit}


def calculate_margin(state: BusinessState):

    if state["revenue"] <= 0:
        raise ValueError("Revenue must be positive.")

    margin = (
        state["profit"] / state["revenue"]
    ) * 100

    print("[NODE 2] Margin calculated:", margin)

    return {"profit_margin": round(margin, 2)}


# Create graph

builder = StateGraph(BusinessState)


# Register nodes

builder.add_node("profit", calculate_profit)

builder.add_node("margin", calculate_margin)


# Connect nodes

builder.add_edge(START, "profit")

builder.add_edge("profit", "margin")

builder.add_edge("margin", END)


# Compile graph

app = builder.compile()


# Execute workflow

result = app.invoke({
    "revenue": 600000,
    "cost": 400000
})

print("\nFINAL STATE:")
print(result)
