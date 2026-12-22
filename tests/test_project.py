"""Regression checks for historical features and the trained application."""

import unittest

import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.config import MODELS, ROOT
from src.data import build_history, make_features


class FeatureTests(unittest.TestCase):
    def test_history_excludes_current_and_future_sessions(self):
        history = build_history(
            pd.DataFrame(
                {
                    "ChargerID": ["1", "1", "1"],
                    "EndDatetime": pd.to_datetime(
                        ["2022-01-01 08:00", "2022-01-01 09:00", "2022-01-01 10:00"]
                    ),
                    "Demand": [10.0, 40.0, 99.0],
                    "Duration": [20.0, 50.0, 100.0],
                }
            )
        )
        session = pd.DataFrame(
            {
                "ChargerID": ["1"],
                "Location": ["hotel"],
                "ChargerType": ["0"],
                "ChargerCompany": ["1"],
                "StartDatetime": pd.to_datetime(["2022-01-01 09:00"]),
            }
        )
        result = make_features(session, history).iloc[0]
        self.assertEqual(result.HistoricalSessions, 1)
        self.assertEqual(result.HistoricalMeanDemand, 10)
        self.assertEqual(result.HistoricalMeanDuration, 20)

    def test_single_session_known_and_unknown_charger(self):
        bundle = joblib.load(MODELS / "charging_models.joblib")
        known = bundle["stations"].iloc[[0]].copy()
        known["StartDatetime"] = pd.Timestamp("2022-10-01 18:00")
        unknown = known.assign(ChargerID="__unseen__")
        for session in [known, unknown]:
            features = make_features(session, bundle["history"])
            result = bundle["regression"].predict(features)[0]
            probability = bundle["classification"].predict_proba(features)[0, 1]
            self.assertTrue(np.isfinite(result))
            self.assertTrue(0 <= probability <= 1)


class DashboardTests(unittest.TestCase):
    def test_dashboard_navigation_and_prediction(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 4)
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric), 0)
        app.multiselect[0].set_value(app.multiselect[0].options).run()
        for page in [
            "Session prediction",
            "Model evaluation",
            "Daily forecast",
            "Explainability",
        ]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, f"Page: {page}")
            if page == "Session prediction":
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.metric), 3)
                app.button[-1].click().run(timeout=120)
                self.assertFalse(app.exception)
                explanation_choice = next(
                    radio for radio in app.radio if radio.label == "Explain prediction"
                )
                explanation_choice.set_value("classification").run()
                app.button[-1].click().run(timeout=120)
                self.assertFalse(app.exception)
                next(
                    box for box in app.selectbox if box.label == "Charger ID"
                ).set_value("New / unknown charger").run()
                app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.metric), 3)


if __name__ == "__main__":
    unittest.main()
