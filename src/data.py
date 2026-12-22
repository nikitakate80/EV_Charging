"""Clean charging records and construct features available at session start."""

import numpy as np
import pandas as pd

from src.config import CATEGORIES, FEATURES, NUMERIC, RAW

REQUIRED = [
    "UserID",
    "ChargerID",
    "ChargerCompany",
    "Location",
    "ChargerType",
    "StartDay",
    "StartTime",
    "EndDay",
    "EndTime",
    "StartDatetime",
    "EndDatetime",
    "Duration",
    "Demand",
]


def clean_data(path=RAW):
    """Retain valid sessions, preserving legitimate high-demand observations."""
    data = pd.read_csv(
        path, dtype={name: "string" for name in CATEGORIES + ["ChargerID", "UserID"]}
    )
    missing_columns = set(REQUIRED) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    quality = {
        "raw_rows": len(data),
        "raw_missing_values": int(data.isna().sum().sum()),
    }
    data = data.drop_duplicates().copy()
    quality["duplicates_removed"] = quality["raw_rows"] - len(data)
    for col in ["Start", "End"]:
        full = (
            data[f"{col}Day"].astype("string")
            + " "
            + data[f"{col}Time"].astype("string")
        )
        exact = pd.to_datetime(full, format="mixed", errors="coerce")
        fallback = pd.to_datetime(
            data[f"{col}Datetime"], format="mixed", errors="coerce"
        )
        data[f"{col}Datetime"] = exact.fillna(fallback)
    for col in CATEGORIES + ["ChargerID", "UserID"]:
        data[col] = data[col].str.strip().fillna("Unknown").replace("", "Unknown")
    data["Location"] = data["Location"].str.lower()
    for col in ["Duration", "Demand"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    valid = (
        data["StartDatetime"].notna()
        & data["EndDatetime"].notna()
        & np.isfinite(data["Duration"])
        & np.isfinite(data["Demand"])
        & (data["Duration"] >= 0)
        & (data["Demand"] >= 0)
        & (data["EndDatetime"] >= data["StartDatetime"])
    )
    quality["invalid_rows_removed"] = int((~valid).sum())
    data = (
        data.loc[valid]
        .sort_values("StartDatetime", kind="stable")
        .reset_index(drop=True)
    )
    quality["clean_rows"] = len(data)
    q1, q3 = data["Demand"].quantile([0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    quality["demand_iqr_upper"] = float(upper)
    quality["high_demand_outliers_retained"] = int((data["Demand"] > upper).sum())
    quality["zero_duration_retained"] = int((data["Duration"] == 0).sum())
    quality["duration_timestamp_mismatch"] = int(
        (
            (
                (data["EndDatetime"] - data["StartDatetime"]).dt.total_seconds() / 60
                - data["Duration"]
            ).abs()
            > 2
        ).sum()
    )
    return add_time_features(data), quality


def add_time_features(data):
    data = data.copy()
    start = pd.to_datetime(data["StartDatetime"])
    data["Date"] = start.dt.normalize()
    data["Hour"] = start.dt.hour
    data["Day"] = start.dt.day
    data["Month"] = start.dt.month
    data["DayOfWeek"] = start.dt.day_of_week
    data["Weekend"] = (data["DayOfWeek"] >= 5).astype(int)
    data["TimeOfDay"] = pd.cut(
        data["Hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Night", "Morning", "Afternoon", "Evening"],
    )
    data["HourSin"] = np.sin(2 * np.pi * data["Hour"] / 24)
    data["HourCos"] = np.cos(2 * np.pi * data["Hour"] / 24)
    data["MonthSin"] = np.sin(2 * np.pi * (data["Month"] - 1) / 12)
    data["MonthCos"] = np.cos(2 * np.pi * (data["Month"] - 1) / 12)
    return data


def build_history(reference):
    """Cumulative charger statistics indexed by completed session time."""
    history = reference[["ChargerID", "EndDatetime", "Demand", "Duration"]].copy()
    history = history.sort_values(["EndDatetime", "ChargerID"], kind="stable")
    groups = history.groupby("ChargerID", sort=False)
    history["HistoricalSessions"] = groups.cumcount() + 1
    history["HistoricalMeanDemand"] = (
        groups["Demand"].cumsum() / history["HistoricalSessions"]
    )
    history["HistoricalMeanDuration"] = (
        groups["Duration"].cumsum() / history["HistoricalSessions"]
    )
    return history.drop(columns=["Demand", "Duration"])


def add_history(sessions, history):
    """Use the latest strictly earlier completed session for each charger."""
    data = sessions.copy()
    data["_row"] = np.arange(len(data))
    data = data.sort_values("StartDatetime", kind="stable")
    data["ChargerID"] = data["ChargerID"].astype(str)
    history = history.copy()
    history["ChargerID"] = history["ChargerID"].astype(str)
    merged = pd.merge_asof(
        data,
        history.sort_values("EndDatetime", kind="stable"),
        left_on="StartDatetime",
        right_on="EndDatetime",
        by="ChargerID",
        direction="backward",
        allow_exact_matches=False,
        suffixes=("", "_history"),
    )
    return merged.sort_values("_row")[FEATURES].reset_index(drop=True)


def make_features(sessions, history):
    features = add_history(add_time_features(sessions), history)
    features[NUMERIC] = features[NUMERIC].astype(float)
    return features
