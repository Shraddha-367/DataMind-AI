import math

from statistics import mean


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_inputs(values, periods):

    if len(values) < 3:
        raise ValueError(
            "At least three observations are required."
        )

    if not all(
        math.isfinite(value) and value >= 0
        for value in values
    ):
        raise ValueError(
            "Revenue values must be finite and non-negative."
        )

    if not isinstance(periods, int):
        raise ValueError(
            "Forecast periods must be an integer."
        )

    if not 1 <= periods <= 12:
        raise ValueError(
            "Forecast periods must be between 1 and 12."
        )


# ==========================================
# MODEL 1: NAIVE FORECAST
# ==========================================

def naive_forecast(values, periods=1):

    validate_inputs(values, periods)

    return [values[-1]] * periods


# ==========================================
# MODEL 2: MOVING AVERAGE
# ==========================================

def moving_average_forecast(
    values,
    periods=1,
    window=3
):

    validate_inputs(values, periods)

    if not 1 <= window <= len(values):
        raise ValueError("Invalid window size.")

    history = list(values)

    predictions = []

    for _ in range(periods):

        prediction = mean(
            history[-window:]
        )

        predictions.append(prediction)

        # Recursive multi-step forecasting

        history.append(prediction)

    return predictions


# ==========================================
# MODEL 3: EXPONENTIAL SMOOTHING
# ==========================================

def exponential_smoothing_forecast(
    values,
    periods=1,
    alpha=0.3
):

    validate_inputs(values, periods)

    if not 0 < alpha <= 1:
        raise ValueError("Invalid alpha value.")

    level = values[0]

    for value in values[1:]:

        level = (
            alpha * value
            + (1 - alpha) * level
        )

    return [level] * periods


# ==========================================
# MODEL 4: LINEAR REGRESSION
# ==========================================

def linear_regression_forecast(
    values,
    periods=1
):

    validate_inputs(values, periods)

    n = len(values)

    x = list(range(n))

    x_mean = mean(x)

    y_mean = mean(values)

    numerator = sum(
        (xi - x_mean) * (yi - y_mean)
        for xi, yi in zip(x, values)
    )

    denominator = sum(
        (xi - x_mean) ** 2
        for xi in x
    )

    slope = numerator / denominator

    intercept = y_mean - slope * x_mean

    predictions = []

    for step in range(periods):

        future_index = n + step

        prediction = (
            intercept
            + slope * future_index
        )

        # Revenue cannot be negative

        prediction = max(
            0.0,
            prediction
        )

        predictions.append(prediction)

    return predictions


# ==========================================
# MODEL REGISTRY
# ==========================================

FORECAST_MODELS = {

    "naive": naive_forecast,

    "moving_average": moving_average_forecast,

    "exponential_smoothing":
        exponential_smoothing_forecast,

    "linear_regression":
        linear_regression_forecast
}
