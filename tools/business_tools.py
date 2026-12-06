def calculate_revenue(
    price: float,
    quantity: int
) -> float:
    """Calculate revenue from product price and quantity."""

    print("[TOOL EXECUTED] calculate_revenue")

    if price < 0 or quantity < 0:
        raise ValueError("Inputs cannot be negative.")

    return price * quantity


def calculate_profit(
    revenue: float,
    cost: float
) -> float:
    """Calculate profit by subtracting cost from revenue."""

    print("[TOOL EXECUTED] calculate_profit")

    return revenue - cost


def calculate_profit_margin(
    profit: float,
    revenue: float
) -> float:
    """Calculate profit margin as a percentage."""

    print("[TOOL EXECUTED] calculate_profit_margin")

    if revenue <= 0:
        raise ValueError("Revenue must be positive.")

    return (profit / revenue) * 100