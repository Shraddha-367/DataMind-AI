import math

from pathlib import Path
from uuid import uuid4
from threading import Lock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "charts"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHART_LOCK = Lock()


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_values(values):

    if not values:
        raise ValueError("Numerical values are required.")

    if len(values) > 500:
        raise ValueError("Maximum 500 observations allowed.")

    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in values
    ):
        raise ValueError("All values must be finite numbers.")


def validate_labels(labels, values):

    validate_values(values)

    if len(labels) != len(values):
        raise ValueError("Labels and values must have equal length.")

    if not all(
        isinstance(label, str) and label.strip()
        for label in labels
    ):
        raise ValueError("Invalid chart labels.")

    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate labels are not supported.")


# ==========================================
# SAVE CHART
# ==========================================

def save_chart(fig, chart_type):

    filename = f"{chart_type}_{uuid4().hex[:12]}.png"

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight"
    )

    return {
        "chart_type": chart_type,
        "filename": filename,
        "file_path": str(path),
        "status": "success"
    }


# ==========================================
# BAR CHART
# ==========================================

def create_bar_chart(
    labels,
    values,
    title,
    x_label="Category",
    y_label="Value"
):

    validate_labels(labels, values)

    if len(labels) > 30:
        raise ValueError("Maximum 30 categories allowed.")

    with CHART_LOCK:

        fig, ax = plt.subplots(figsize=(10, 6))

        try:

            bars = ax.bar(
                labels,
                values,
                color="#2563eb"
            )

            ax.set_title(title, fontsize=16, fontweight="bold")

            ax.set_xlabel(x_label)

            ax.set_ylabel(y_label)

            ax.axhline(0, linewidth=0.8)

            ax.bar_label(
                bars,
                fmt="%.0f",
                padding=3
            )

            ax.margins(y=0.15)

            ax.tick_params(axis="x", rotation=30)

            ax.yaxis.set_major_formatter(
                StrMethodFormatter("{x:,.0f}")
            )

            ax.grid(axis="y", alpha=0.2)

            fig.tight_layout()

            return save_chart(fig, "bar")

        finally:

            plt.close(fig)


# ==========================================
# LINE CHART
# ==========================================

def create_line_chart(
    labels,
    values,
    title,
    x_label="Time",
    y_label="Value"
):

    validate_labels(labels, values)

    if len(labels) > 60:
        raise ValueError("Maximum 60 points allowed.")

    with CHART_LOCK:

        fig, ax = plt.subplots(figsize=(11, 6))

        try:

            ax.plot(
                labels,
                values,
                marker="o",
                linewidth=2,
                color="#2563eb"
            )

            ax.set_title(title, fontsize=16, fontweight="bold")

            ax.set_xlabel(x_label)

            ax.set_ylabel(y_label)

            ax.tick_params(axis="x", rotation=45)

            ax.yaxis.set_major_formatter(
                StrMethodFormatter("{x:,.0f}")
            )

            ax.grid(alpha=0.3)

            fig.tight_layout()

            return save_chart(fig, "line")

        finally:

            plt.close(fig)


# ==========================================
# PIE CHART
# ==========================================

def create_pie_chart(
    labels,
    values,
    title
):

    validate_labels(labels, values)

    if any(value < 0 for value in values):
        raise ValueError("Pie chart cannot contain negative values.")

    if sum(values) <= 0:
        raise ValueError("Pie chart total must be positive.")

    if len(labels) > 8:
        raise ValueError("Maximum 8 categories allowed.")

    with CHART_LOCK:

        fig, ax = plt.subplots(figsize=(9, 7))

        try:

            ax.pie(
                values,
                labels=labels,
                autopct="%1.1f%%",
                startangle=90
            )

            ax.set_title(title, fontsize=16, fontweight="bold")

            ax.axis("equal")

            fig.tight_layout()

            return save_chart(fig, "pie")

        finally:

            plt.close(fig)


# ==========================================
# SCATTER PLOT
# ==========================================

def create_scatter_plot(
    x_values,
    y_values,
    title,
    x_label="X",
    y_label="Y"
):

    validate_values(x_values)

    validate_values(y_values)

    if len(x_values) != len(y_values):
        raise ValueError("X and Y must have equal length.")

    with CHART_LOCK:

        fig, ax = plt.subplots(figsize=(10, 6))

        try:

            ax.scatter(
                x_values,
                y_values,
                color="#2563eb",
                alpha=0.8,
                s=70
            )

            ax.set_title(title, fontsize=16, fontweight="bold")

            ax.set_xlabel(x_label)

            ax.set_ylabel(y_label)

            ax.grid(alpha=0.2)

            fig.tight_layout()

            return save_chart(fig, "scatter")

        finally:

            plt.close(fig)


# ==========================================
# HISTOGRAM
# ==========================================

def create_histogram(
    values,
    title,
    x_label="Value",
    bins=10
):

    validate_values(values)

    if not 2 <= bins <= 30:
        raise ValueError("Bins must be between 2 and 30.")

    with CHART_LOCK:

        fig, ax = plt.subplots(figsize=(10, 6))

        try:

            ax.hist(
                values,
                bins=bins,
                color="#2563eb",
                edgecolor="black"
            )

            ax.set_title(title, fontsize=16, fontweight="bold")

            ax.set_xlabel(x_label)

            ax.set_ylabel("Frequency")

            ax.grid(axis="y", alpha=0.2)

            fig.tight_layout()

            return save_chart(fig, "histogram")

        finally:

            plt.close(fig)


# ==========================================
# HISTORICAL VS FORECAST CHART
# ==========================================

def create_forecast_chart(
    historical_months,
    historical_values,
    forecast_months,
    forecast_values
):

    validate_labels(
        historical_months,
        historical_values
    )

    validate_labels(
        forecast_months,
        forecast_values
    )

    if historical_months != sorted(historical_months):
        raise ValueError("Historical months must be chronological.")

    if forecast_months != sorted(forecast_months):
        raise ValueError("Forecast months must be chronological.")

    if forecast_months[0] <= historical_months[-1]:
        raise ValueError("Forecast months must follow history.")

    with CHART_LOCK:

        fig, ax = plt.subplots(figsize=(12, 6))

        try:

            ax.plot(
                historical_months,
                historical_values,
                marker="o",
                linewidth=2,
                color="#2563eb",
                label="Historical Revenue"
            )

            ax.plot(
                [historical_months[-1]] + forecast_months,
                [historical_values[-1]] + forecast_values,
                marker="o",
                linestyle="--",
                linewidth=2,
                color="#16a34a",
                label="Predicted Revenue"
            )

            ax.set_title(
                "Historical vs Forecast Revenue (Synthetic Demo)",
                fontsize=16,
                fontweight="bold"
            )

            ax.set_xlabel("Month")

            ax.set_ylabel("Revenue (INR)")

            ax.legend()

            ax.grid(alpha=0.2)

            ax.tick_params(axis="x", rotation=45)

            ax.yaxis.set_major_formatter(
                StrMethodFormatter("{x:,.0f}")
            )

            fig.tight_layout()

            return save_chart(fig, "forecast")

        finally:

            plt.close(fig)
