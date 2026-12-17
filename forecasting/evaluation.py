import math

from statistics import mean

from forecasting.models import (
    FORECAST_MODELS
)


# ==========================================
# EVALUATION METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    if not actual:
        raise ValueError(
            "Evaluation observations are missing."
        )

    if len(actual) != len(predicted):
        raise ValueError(
            "Actual and predicted lengths differ."
        )

    errors = [
        a - p
        for a, p in zip(actual, predicted)
    ]

    mae = mean(
        abs(error)
        for error in errors
    )

    mse = mean(
        error ** 2
        for error in errors
    )

    rmse = math.sqrt(mse)

    # Traditional MAPE is undefined
    # if any actual observation is zero.

    if any(a == 0 for a in actual):

        mape = None

    else:

        mape = mean(
            abs((a - p) / a)
            for a, p in zip(actual, predicted)
        ) * 100

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mape": mape
    }


# ==========================================
# EXPANDING WINDOW BACKTESTING
# ==========================================

def backtest_model(
    model_name,
    values,
    minimum_training=6,
    horizon=1
):

    if model_name not in FORECAST_MODELS:
        raise ValueError("Unknown model.")

    if horizon < 1:
        raise ValueError("Invalid horizon.")

    if minimum_training < 3:
        raise ValueError(
            "Training window is too small."
        )

    if len(values) < minimum_training + horizon:
        raise ValueError(
            "Insufficient observations for backtesting."
        )

    model = FORECAST_MODELS[model_name]

    actual_values = []

    predicted_values = []

    origins = 0

    for end in range(
        minimum_training,
        len(values) - horizon + 1
    ):

        training_data = values[:end]

        predictions = model(
            training_data,
            periods=horizon
        )

        actual_values.extend(
            values[end:end + horizon]
        )

        predicted_values.extend(
            predictions
        )

        origins += 1

    metrics = calculate_metrics(
        actual_values,
        predicted_values
    )

    return {
        "model": model_name,
        "metrics": metrics,
        "forecast_origins": origins,
        "horizon": horizon,
        "evaluated_predictions":
            len(actual_values)
    }


# ==========================================
# COMPARE AND SELECT MODELS
# ==========================================

def compare_models(values, horizon=1):

    # Preserve the last three observations
    # as an independent final holdout set.

    holdout_size = 3

    if len(values) < 18:

        raise ValueError(
            "At least 18 monthly observations "
            "are required by this demo."
        )

    selection_data = values[:-holdout_size]

    holdout_data = values[-holdout_size:]

    comparisons = []

    for model_name in FORECAST_MODELS:

        result = backtest_model(
            model_name=model_name,
            values=selection_data,
            minimum_training=6,
            horizon=horizon
        )

        comparisons.append(result)

    # Select using validation RMSE

    comparisons.sort(
        key=lambda item:
            item["metrics"]["rmse"]
    )

    best_model = comparisons[0]["model"]

    # Evaluate selected model on final holdout.
    # Do not use holdout errors to reselect model.

    model = FORECAST_MODELS[best_model]

    holdout_predictions = model(
        selection_data,
        periods=holdout_size
    )

    holdout_metrics = calculate_metrics(
        holdout_data,
        holdout_predictions
    )

    return {
        "best_model": best_model,

        "selection_metric":
            "lowest_validation_rmse",

        "model_comparison": comparisons,

        "selection_observations":
            len(selection_data),

        "holdout_observations":
            holdout_size,

        "holdout_actual": holdout_data,

        "holdout_predictions":
            holdout_predictions,

        "holdout_metrics": holdout_metrics
    }
