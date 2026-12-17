from typing import Literal

from langchain_core.tools import tool

from tools.sql_tools import execute_sql

from tools.data_quality_tools import (
    generate_quality_report
)

from tools.forecasting_tools import (
    load_revenue_history,
    forecast_revenue
)

from visualization.chart_generator import (
    create_bar_chart,
    create_line_chart,
    create_pie_chart,
    create_scatter_plot,
    create_histogram,
    create_forecast_chart
)


# ==========================================
# SUPPORTED BUSINESS REPORTS
# ==========================================

REPORTS = {

    "monthly_revenue": {
        "query": """
            SELECT
                strftime('%Y-%m', sale_date) AS label,
                SUM(quantity * unit_price) AS value
            FROM sales
            GROUP BY strftime('%Y-%m', sale_date)
            ORDER BY label
        """,
        "title": "Monthly Revenue",
        "x_label": "Month",
        "default_chart": "line"
    },

    "product_revenue": {
        "query": """
            SELECT
                p.product_name AS label,
                SUM(s.quantity * s.unit_price) AS value
            FROM sales s
            JOIN products p
                ON s.product_id = p.product_id
            GROUP BY p.product_id, p.product_name
            ORDER BY value DESC
        """,
        "title": "Product-wise Revenue",
        "x_label": "Product",
        "default_chart": "bar"
    },

    "category_revenue": {
        "query": """
            SELECT
                p.category AS label,
                SUM(s.quantity * s.unit_price) AS value
            FROM sales s
            JOIN products p
                ON s.product_id = p.product_id
            GROUP BY p.category
            ORDER BY value DESC
        """,
        "title": "Category-wise Revenue",
        "x_label": "Category",
        "default_chart": "bar"
    },

    "city_revenue": {
        "query": """
            SELECT
                c.city AS label,
                SUM(s.quantity * s.unit_price) AS value
            FROM sales s
            JOIN customers c
                ON s.customer_id = c.customer_id
            GROUP BY c.city
            ORDER BY value DESC
        """,
        "title": "City-wise Revenue",
        "x_label": "City",
        "default_chart": "bar"
    },

    "customer_revenue": {
        "query": """
            SELECT
                c.name || ' (' || c.customer_id || ')' AS label,
                SUM(s.quantity * s.unit_price) AS value
            FROM sales s
            JOIN customers c
                ON s.customer_id = c.customer_id
            GROUP BY c.customer_id, c.name
            ORDER BY value DESC
        """,
        "title": "Customer-wise Revenue",
        "x_label": "Customer",
        "default_chart": "bar"
    }
}


# ==========================================
# DATABASE VALIDATION
# ==========================================

def ensure_quality():

    report = generate_quality_report.invoke({})

    if report["status"] != "PASS":

        raise ValueError(
            "Data quality gate blocked visualization: "
            + report["status"]
        )


def fetch_valid_rows(query):

    result = execute_sql(query)

    if "error" in result:

        raise ValueError(result["error"])

    if result.get("truncated"):

        raise ValueError(
            "Query result is truncated."
        )

    rows = result.get("rows", [])

    if not rows:

        raise ValueError(
            "No records available."
        )

    return rows


# ==========================================
# TOOL 1: BUSINESS VISUALIZATION
# ==========================================

@tool
def visualize_business_data(
    report_name: Literal[
        "monthly_revenue",
        "product_revenue",
        "category_revenue",
        "city_revenue",
        "customer_revenue"
    ],

    chart_type: Literal[
        "auto",
        "bar",
        "line",
        "pie"
    ] = "auto"

) -> dict:
    """Generate a chart from a supported business
    revenue report. Auto chooses the default chart.
    Use pie for proportional contributions."""

    try:

        ensure_quality()

        if report_name not in REPORTS:

            raise ValueError(
                "Unsupported business report."
            )

        report = REPORTS[report_name]

        rows = fetch_valid_rows(
            report["query"]
        )

        labels = [
            str(row["label"])
            for row in rows
        ]

        values = [
            float(row["value"])
            for row in rows
        ]

        if chart_type == "auto":

            chart_type = report["default_chart"]

        if (
            chart_type == "line"
            and report_name != "monthly_revenue"
        ):

            raise ValueError(
                "Line charts require ordered time-series data."
            )

        if chart_type == "bar":

            result = create_bar_chart(
                labels,
                values,
                report["title"],
                report["x_label"],
                "Revenue (INR)"
            )

        elif chart_type == "line":

            result = create_line_chart(
                labels,
                values,
                report["title"],
                report["x_label"],
                "Revenue (INR)"
            )

        elif chart_type == "pie":

            result = create_pie_chart(
                labels,
                values,
                report["title"]
            )

        else:

            raise ValueError(
                "Unsupported chart type."
            )

        result["report_name"] = report_name

        result["source"] = "business.db"

        result["quality_status"] = "PASS"

        result["data"] = rows

        result["total_revenue"] = sum(values)

        return result

    except Exception as error:

        return {"error": str(error)}


# ==========================================
# TOOL 2: REVENUE DISTRIBUTION
# ==========================================

@tool
def visualize_sales_distribution(
    bins: int = 10
) -> dict:
    """Generate a histogram of individual
    sales transaction revenue values."""

    try:

        ensure_quality()

        rows = fetch_valid_rows("""
            SELECT
                quantity * unit_price AS revenue
            FROM sales
        """)

        values = [
            float(row["revenue"])
            for row in rows
        ]

        result = create_histogram(
            values=values,
            title="Sales Revenue Distribution",
            x_label="Transaction Revenue (INR)",
            bins=bins
        )

        result["source"] = "business.db"

        result["quality_status"] = "PASS"

        result["observations"] = len(values)

        result["values"] = values

        return result

    except Exception as error:

        return {"error": str(error)}


# ==========================================
# TOOL 3: SCATTER PLOT
# ==========================================

@tool
def visualize_quantity_revenue_relationship() -> dict:
    """Generate a scatter plot showing the
    relationship between transaction quantity
    and transaction revenue."""

    try:

        ensure_quality()

        rows = fetch_valid_rows("""
            SELECT
                quantity,
                quantity * unit_price AS revenue
            FROM sales
        """)

        quantities = [
            row["quantity"]
            for row in rows
        ]

        revenues = [
            row["revenue"]
            for row in rows
        ]

        result = create_scatter_plot(
            quantities,
            revenues,
            "Quantity vs Revenue",
            "Quantity Sold",
            "Revenue (INR)"
        )

        result["source"] = "business.db"

        result["quality_status"] = "PASS"

        result["data"] = rows

        return result

    except Exception as error:

        return {"error": str(error)}


# ==========================================
# TOOL 4: FORECAST VISUALIZATION
# ==========================================

@tool
def visualize_revenue_forecast(
    periods: int = 3,

    model_name: Literal[
        "auto",
        "naive",
        "moving_average",
        "exponential_smoothing",
        "linear_regression"
    ] = "auto"

) -> dict:
    """Visualize synthetic historical revenue and
    future forecasts for one to six months."""

    try:

        history = load_revenue_history()

        forecast_result = forecast_revenue.invoke({

            "periods": periods,

            "model_name": model_name
        })

        if "error" in forecast_result:

            raise ValueError(
                forecast_result["error"]
            )

        predictions = forecast_result["forecast"]

        result = create_forecast_chart(

            historical_months=[
                row["month"]
                for row in history
            ],

            historical_values=[
                row["revenue"]
                for row in history
            ],

            forecast_months=[
                row["month"]
                for row in predictions
            ],

            forecast_values=[
                row["predicted_revenue"]
                for row in predictions
            ]
        )

        result["source"] = "monthly_revenue.csv"

        result["data_type"] = "synthetic_demo"

        result["model_used"] = (
            forecast_result["model_used"]
        )

        result["forecast"] = predictions

        result["validation_metrics"] = (
            forecast_result["validation_metrics"]
        )

        result["limitations"] = (
            forecast_result["limitations"]
        )

        return result

    except Exception as error:

        return {"error": str(error)}
