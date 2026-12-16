from langchain_core.tools import tool
import math


@tool
def calculate_growth_rate(
    previous_value: float,
    current_value: float
) -> dict:
    """Calculate absolute change and percentage growth
    between previous and current business values."""

    if previous_value <= 0:
        return {
            "error": "Previous value must be positive."
        }

    change = current_value - previous_value

    growth = (change / previous_value) * 100

    return {
        "previous_value": previous_value,
        "current_value": current_value,
        "absolute_change": round(change, 2),
        "growth_percentage": round(growth, 2),
        "trend": (
            "Increasing" if change > 0
            else "Decreasing" if change < 0
            else "Stable"
        )
    }


@tool
def calculate_profit_margin(
    revenue: float,
    cost: float
) -> dict:
    """Calculate profit and profit margin from revenue and cost."""

    if revenue <= 0 or cost < 0:
        return {"error": "Invalid revenue or cost."}

    profit = revenue - cost

    margin = (profit / revenue) * 100

    return {
        "revenue": revenue,
        "cost": cost,
        "profit": round(profit, 2),
        "profit_margin": round(margin, 2)
    }


@tool
def calculate_contribution(
    individual_value: float,
    total_value: float
) -> dict:
    """Calculate an individual category's percentage
    contribution to a positive total."""

    if total_value <= 0 or not 0 <= individual_value <= total_value:
        return {"error": "Invalid individual value or total."}

    percentage = (individual_value / total_value) * 100

    return {
        "individual_value": individual_value,
        "total_value": total_value,
        "contribution_percentage": round(percentage, 2)
    }


@tool
def calculate_statistics(values: list[float]) -> dict:
    """Calculate total, average, minimum and maximum
    for a list of numerical business values."""

    if not values or not all(math.isfinite(v) for v in values):
        return {"error": "Provide finite numerical values."}

    return {
        "count": len(values),
        "total": round(sum(values), 2),
        "average": round(sum(values) / len(values), 2),
        "minimum": min(values),
        "maximum": max(values)
    }


@tool
def analyze_trend(values: list[float]) -> dict:
    """Identify the direction of an ordered numerical series.
    Values must be provided in chronological order."""

    if len(values) < 2:
        return {"error": "At least two values are required."}

    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    if all(change == 0 for change in changes):
        trend = "Stable"

    elif all(change >= 0 for change in changes):
        trend = "Increasing"

    elif all(change <= 0 for change in changes):
        trend = "Decreasing"

    else:
        trend = "Fluctuating"

    return {
        "values": values,
        "trend": trend,
        "overall_change": round(values[-1] - values[0], 2),
        "periods": len(values)
    }
