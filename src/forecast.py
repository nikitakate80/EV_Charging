"""Daily demand forecasts using chronological recursive evaluation."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def daily_demand(data):
    daily = data.set_index("StartDatetime")["Demand"].resample("D").sum()
    # First and last calendar dates may only be partially recorded.
    return daily.iloc[1:-1].rename("Actual")


def lag_features(history, date):
    values = np.asarray(history, dtype=float)
    return [
        values[-1],
        values[-7],
        values[-14],
        values[-28],
        values[-7:].mean(),
        values[-28:].mean(),
        np.sin(2 * np.pi * date.dayofweek / 7),
        np.cos(2 * np.pi * date.dayofweek / 7),
    ]


def fit_ridge(series):
    x = [lag_features(series.iloc[:i], series.index[i]) for i in range(28, len(series))]
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    return model.fit(x, series.iloc[28:])


def predict_days(series, dates, method, model=None):
    history = list(series)
    predictions = []
    for date in dates:
        value = (
            history[-7]
            if method == "Seasonal naive"
            else model.predict([lag_features(history, date)])[0]
        )
        value = max(0.0, float(value))
        history.append(value)
        predictions.append(value)
    return np.asarray(predictions)


def forecast(data, horizon=30):
    daily = daily_demand(data)
    methods = ["Seasonal naive", "Ridge lag regression"]
    results = []
    holdout = pd.DataFrame(
        {"Date": daily.index[-28:], "Actual": daily.iloc[-28:].values}
    )
    for method in methods:
        record = {"Model": method}
        for split, train, actual in [
            ("Validation", daily.iloc[:-56], daily.iloc[-56:-28]),
            ("Test", daily.iloc[:-28], daily.iloc[-28:]),
        ]:
            model = fit_ridge(train) if method == methods[1] else None
            predicted = predict_days(train, actual.index, method, model)
            record[f"{split} MAE"] = mean_absolute_error(actual, predicted)
            mse = mean_squared_error(actual, predicted)
            record[f"{split} MSE"] = mse
            record[f"{split} RMSE"] = np.sqrt(mse)
            record[f"{split} R2"] = r2_score(actual, predicted)
            if split == "Test":
                holdout[method] = predicted
        results.append(record)
    metrics = pd.DataFrame(results).sort_values("Validation RMSE")
    winner = metrics.iloc[0]["Model"]
    dates = pd.date_range(
        daily.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    model = fit_ridge(daily) if winner == methods[1] else None
    future = pd.DataFrame(
        {"Date": dates, "PredictedDemand": predict_days(daily, dates, winner, model)}
    )
    return metrics, holdout, future, winner
