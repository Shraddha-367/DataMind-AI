import csv
import math

from pathlib import Path
from datetime import datetime

from langchain_core.tools import tool

from forecasting.models import (
    FORECAST_MODELS
)

from forecasting.evaluation import (
    compare_models
)


PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "database"
    / "monthly_revenue.csv"
)


# ==========================================
# MONTH UTILITIES
# ==========================================

def add_months(month, steps):

    date = datetime.strptime(
        month,
        "%Y-%m"
    )

    index = (
        date.year * 12
        + date.month - 1
        + steps
    )

    year, month_index = divmod(
        index,
        12
    )

    return (
        f"{year:04d}-"
        f"{month_index + 1:02d}"
    )


# ==========================================
# LOAD AND VALIDATE HISTORICAL DATA
# ==========================================

def load_revenue_history():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            "monthly_revenue.csv is missing."
        )

    records = []

    with DATA_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            month = row["month"].strip()

            date = datetime.strptime(
                month,
                "%Y-%m"
            )

            if date.strftime("%Y-%m") != month:

                raise ValueError(
                    "Month must use YYYY-MM format."
                )

            revenue = float(
                row["revenue"]
            )

            if (
                not math.isfinite(revenue)
                or revenue < 0
            ):

                raise ValueError(
                    "Invalid revenue value."
                )

            records.append({
                "month": month,
                "revenue": revenue
            })

    records.sort(
        key=lambda row: row["month"]
    )

    if len(records) < 18:

        raise ValueError(
            "At least 18 monthly records "
            "are required."
        )

    # Detect duplicate and missing months

    for i in range(1, len(records)):

        expected = add_months(
            records[i - 1]["month"],
            1
        )

        if records[i]["month"] != expected:

            raise ValueError(
                "Duplicate or missing month detected: "
                + records[i]["month"]
            )

    return records


# ==========================================
# TOOL 1: HISTORICAL REVENUE
# ==========================================

@tool
def get_historical_revenue() -> dict:
    """Retrieve validated monthly revenue history
    from the synthetic forecasting demo dataset."""

    try:

        records = load_revenue_history()

        return {
            "source": "monthly_revenue.csv",
            "data_type": "synthetic_demo",
            "observations": len(records),
            "start_month": records[0]["month"],
            "end_month": records[-1]["month"],
            "records": records
        }

    except Exception as error:

        return {"error": str(error)}


# ==========================================
# TOOL 2: MODEL COMPARISON
# ==========================================

@tool
def compare_forecasting_models(
    horizon: int = 1
) -> dict:
    """Compare forecasting models using
    expanding-window validation and a final holdout.
    Horizon must be between 1 and 6 months."""

    try:

        if not 1 <= horizon <= 6:

            raise ValueError(
                "Horizon must be between 1 and 6."
            )

        records = load_revenue_history()

        values = [
            row["revenue"]
            for row in records
        ]

        result = compare_models(
            values,
            horizon=horizon
        )

        result["source"] = "monthly_revenue.csv"

        result["data_type"] = "synthetic_demo"

        return result

    except Exception as error:

        return {"error": str(error)}


# ==========================================
# TOOL 3: GENERATE REVENUE FORECAST
# ==========================================

@tool
def forecast_revenue(
    periods: int = 3,
    model_name: str = "auto"
) -> dict:
    """Forecast monthly revenue for 1 to 6 months
    using the synthetic historical dataset.

    Available models: auto, naive, moving_average,
    exponential_smoothing, linear_regression.

    Auto selects the model with the lowest
    horizon-matched validation RMSE.
    """

    try:

        if not 1 <= periods <= 6:

            raise ValueError(
                "Forecast periods must be 1 to 6."
            )

        records = load_revenue_history()

        values = [
            row["revenue"]
            for row in records
        ]

        comparison = compare_models(
            values,
            horizon=periods
        )

        selected_model = (
            comparison["best_model"]
            if model_name == "auto"
            else model_name
        )

        if selected_model not in FORECAST_MODELS:

            raise ValueError(
                "Unknown forecasting model."
            )

        model = FORECAST_MODELS[
            selected_model
        ]

        # Refit using all available history

        predictions = model(
            values,
            periods=periods
        )

        last_month = records[-1]["month"]

        forecast = []

        for i, prediction in enumerate(
            predictions,
            start=1
        ):

            forecast.append({

                "month": add_months(
                    last_month,
                    i
                ),

                "predicted_revenue":
                    round(prediction, 2)
            })

        selected_validation = next(

            item for item in
            comparison["model_comparison"]

            if item["model"] == selected_model
        )

        return {

            "source": "monthly_revenue.csv",

            "data_type": "synthetic_demo",

            "currency": "INR",

            "historical_observations":
                len(values),

            "last_observed_month":
                last_month,

            "model_used":
                selected_model,

            "recommended_model":
                comparison["best_model"],

            "validation_metrics":
                selected_validation["metrics"],

            "forecast_horizon": periods,

            "forecast": forecast,

            "model_comparison":
                comparison["model_comparison"],

            "holdout_model":
                comparison["best_model"],

            "three_month_holdout_metrics":
                comparison["holdout_metrics"],

            "limitations": [

                "Historical dataset is synthetic.",

                "Only a small history is available.",

                "Seasonality is not explicitly modeled.",

                "Forecasts are estimates, not guarantees.",

                "Prediction intervals are not implemented.",

                "Holdout metrics cover a three-month forecast."
            ]
        }

    except Exception as error:

        return {"error": str(error)}
