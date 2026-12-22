"""Project paths and shared settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "charging_record.csv"
PROCESSED = ROOT / "data" / "processed" / "charging_sessions.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DATASET_URL = (
    "https://drive.google.com/file/d/1PMxUeYp1djE5gxiaPpB2ae3meSQGbhwF/view?usp=sharing"
)
SEED = 42
TARGET = "Demand"
CATEGORIES = ["Location", "ChargerType", "ChargerCompany"]
NUMERIC = [
    "Hour",
    "Day",
    "Month",
    "DayOfWeek",
    "Weekend",
    "HourSin",
    "HourCos",
    "MonthSin",
    "MonthCos",
    "HistoricalSessions",
    "HistoricalMeanDemand",
    "HistoricalMeanDuration",
]
FEATURES = CATEGORIES + NUMERIC
