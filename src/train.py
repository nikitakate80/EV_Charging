"""Model training, evaluation and persisted outputs for the dashboard."""

import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.config import (
    CATEGORIES,
    FEATURES,
    MODELS,
    NUMERIC,
    PROCESSED,
    RAW,
    REPORTS,
    SEED,
)
from src.data import build_history, clean_data, make_features
from src.eda import create_eda
from src.explain import explain_models
from src.forecast import forecast


def preprocessor():
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    history_count = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value=0)),
            ("scale", StandardScaler()),
        ]
    )
    other_numeric = [col for col in NUMERIC if col != "HistoricalSessions"]
    return ColumnTransformer(
        [
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORIES,
            ),
            ("numeric", numeric, other_numeric),
            ("count", history_count, ["HistoricalSessions"]),
        ]
    ).set_output(transform="pandas")


def models_for(task):
    common = dict(random_state=SEED)
    trees = dict(n_estimators=100, max_depth=12, min_samples_leaf=5, n_jobs=4, **common)
    boosting = dict(
        n_estimators=120, max_depth=5, learning_rate=0.07, n_jobs=4, **common
    )
    light = dict(
        n_estimators=120,
        learning_rate=0.07,
        num_leaves=31,
        n_jobs=4,
        verbosity=-1,
        **common,
    )
    if task == "regression":
        return {
            "Median baseline": DummyRegressor(strategy="median"),
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(
                max_depth=12, min_samples_leaf=15, **common
            ),
            "Random Forest": RandomForestRegressor(**trees),
            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=100, max_depth=3, **common
            ),
            "XGBoost": XGBRegressor(objective="reg:squarederror", **boosting),
            "LightGBM": LGBMRegressor(**light),
        }
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, **common),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=15, **common
        ),
        "Random Forest": RandomForestClassifier(**trees),
        "KNN": KNeighborsClassifier(n_neighbors=21, n_jobs=4),
        "SVM": CalibratedClassifierCV(SVC(C=2, **common), cv=3, ensemble=False),
        "XGBoost": XGBClassifier(eval_metric="logloss", **boosting),
        "LightGBM": LGBMClassifier(**light),
    }


def regression_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return dict(
        MAE=mean_absolute_error(actual, predicted),
        MSE=mse,
        RMSE=np.sqrt(mse),
        R2=r2_score(actual, predicted),
    )


def classification_metrics(actual, predicted, probability):
    return dict(
        Accuracy=accuracy_score(actual, predicted),
        Precision=precision_score(actual, predicted, zero_division=0),
        Recall=recall_score(actual, predicted, zero_division=0),
        F1=f1_score(actual, predicted, zero_division=0),
        ROC_AUC=roc_auc_score(actual, probability),
    )


def compare_models(task, splits, targets, use_oversampling):
    records, fitted = [], {}
    for name, estimator in models_for(task).items():
        x_train, y_train = splits[0], targets[0]
        if name == "SVM" and len(x_train) > 8000:
            x_train, _, y_train, _ = train_test_split(
                x_train, y_train, train_size=8000, stratify=y_train, random_state=SEED
            )
        stages = [("preprocess", preprocessor()), ("model", estimator)]
        if (
            task == "classification"
            and use_oversampling
            and name != "Majority baseline"
        ):
            from imblearn.over_sampling import RandomOverSampler
            from imblearn.pipeline import Pipeline as SamplingPipeline

            stages.insert(1, ("resample", RandomOverSampler(random_state=SEED)))
            pipeline = SamplingPipeline(stages)
        else:
            pipeline = Pipeline(stages)
        started = perf_counter()
        pipeline.fit(x_train, y_train)
        record = {
            "Model": name,
            "Training rows": len(x_train),
            "Fit seconds": perf_counter() - started,
        }
        for label, x, y in zip(["Validation", "Test"], splits[1:], targets[1:]):
            predicted = pipeline.predict(x)
            if task == "regression":
                metrics = regression_metrics(y, np.maximum(predicted, 0))
            else:
                metrics = classification_metrics(
                    y, predicted, pipeline.predict_proba(x)[:, 1]
                )
            record.update(
                {f"{label} {metric}": value for metric, value in metrics.items()}
            )
        records.append(record)
        fitted[name] = pipeline
        print(f"{task:14s} {name:20s} done ({record['Fit seconds']:.1f}s)", flush=True)
    criterion = "Validation RMSE" if task == "regression" else "Validation F1"
    results = pd.DataFrame(records).sort_values(
        criterion, ascending=task == "regression"
    )
    # Baseline measures context; select a trained candidate for deployment.
    winner = results.loc[~results["Model"].str.contains("baseline"), "Model"].iloc[0]
    return results, winner, fitted[winner]


def chronological_splits(data):
    first_cut = data.iloc[int(len(data) * 0.70)]["StartDatetime"].normalize()
    second_cut = data.iloc[int(len(data) * 0.85)]["StartDatetime"].normalize()
    train = data[
        (data["StartDatetime"] < first_cut) & (data["EndDatetime"] < first_cut)
    ]
    validation = data[
        (data["StartDatetime"] >= first_cut) & (data["StartDatetime"] < second_cut)
    ]
    test = data[data["StartDatetime"] >= second_cut]
    return train, validation, test


def main():
    for folder in [MODELS, REPORTS, PROCESSED.parent]:
        folder.mkdir(parents=True, exist_ok=True)
    data, quality = clean_data(RAW)
    train, validation, test = chronological_splits(data)
    training_history = build_history(train)
    feature_splits = [
        make_features(part, training_history) for part in (train, validation, test)
    ]
    engineered = []
    for label, part, features in zip(
        ["train", "validation", "test"], (train, validation, test), feature_splits
    ):
        rows = features.copy()
        rows.insert(0, "StartDatetime", part["StartDatetime"].to_numpy())
        rows.insert(0, "Split", label)
        rows["Demand"] = part["Demand"].to_numpy()
        engineered.append(rows)
    pd.concat(engineered, ignore_index=True).to_csv(
        PROCESSED.parent / "model_features.csv", index=False
    )
    demand = [
        part["Demand"].reset_index(drop=True) for part in (train, validation, test)
    ]
    threshold = float(demand[0].median())
    classes = [(target >= threshold).astype(int) for target in demand]
    minority_share = float(classes[0].value_counts(normalize=True).min())
    oversample = minority_share < 0.35
    data["DemandClass"] = np.where(
        data["Demand"] >= threshold, "High Demand", "Normal Demand"
    )
    data.to_csv(PROCESSED, index=False)
    print(
        f"Cleaned {len(data):,} rows; splits: {[len(part) for part in demand]}; threshold {threshold:.2f}",
        flush=True,
    )
    regression, reg_name, reg = compare_models(
        "regression", feature_splits, demand, False
    )
    classification, cls_name, cls = compare_models(
        "classification", feature_splits, classes, oversample
    )
    regression.to_csv(REPORTS / "regression_metrics.csv", index=False)
    classification.to_csv(REPORTS / "classification_metrics.csv", index=False)
    x_test = feature_splits[2]
    prediction = np.maximum(reg.predict(x_test), 0)
    class_prediction = cls.predict(x_test)
    probability = cls.predict_proba(x_test)[:, 1]
    prediction_frame = pd.DataFrame(
        {
            "StartDatetime": test["StartDatetime"].values,
            "ActualDemand": demand[2],
            "PredictedDemand": prediction,
            "ActualClass": classes[2],
            "PredictedClass": class_prediction,
            "HighDemandProbability": probability,
        }
    )
    prediction_frame.to_csv(REPORTS / "test_predictions.csv", index=False)
    pd.DataFrame(
        confusion_matrix(classes[2], class_prediction, labels=[0, 1]),
        index=["Normal", "High"],
        columns=["Normal", "High"],
    ).to_csv(REPORTS / "confusion_matrix.csv")
    fpr, tpr, _ = roc_curve(classes[2], probability)
    pd.DataFrame({"FPR": fpr, "TPR": tpr}).to_csv(
        REPORTS / "roc_curve.csv", index=False
    )
    forecast_metrics, holdout, future, forecast_name = forecast(data)
    forecast_metrics.to_csv(REPORTS / "forecast_metrics.csv", index=False)
    holdout.to_csv(REPORTS / "forecast_holdout.csv", index=False)
    future.to_csv(REPORTS / "future_forecast.csv", index=False)
    create_eda(data, REPORTS)
    metadata = {
        "quality": quality,
        "threshold": threshold,
        "minority_share": minority_share,
        "oversampling_applied": oversample,
        "regression_model": reg_name,
        "classification_model": cls_name,
        "forecast_model": forecast_name,
        "split_rows": dict(zip(["train", "validation", "test"], map(len, demand))),
        "split_dates": {
            name: [str(part["StartDatetime"].min()), str(part["StartDatetime"].max())]
            for name, part in zip(
                ["train", "validation", "test"], [train, validation, test]
            )
        },
        "excluded_split_boundary_rows": len(data) - sum(map(len, demand)),
        "class_counts": {
            name: {str(key): int(val) for key, val in target.value_counts().items()}
            for name, target in zip(["train", "validation", "test"], classes)
        },
        "date_min": str(data["StartDatetime"].min()),
        "date_max": str(data["StartDatetime"].max()),
        "feature_columns": FEATURES,
    }
    # Persist a deployment history including all observed completed sessions.
    # Evaluation used only the training partition as its historical reference.
    bundle = {
        "regression": reg,
        "classification": cls,
        "history": build_history(data),
        "metadata": metadata,
        "stations": data.groupby("ChargerID", sort=False).tail(1)[
            ["ChargerID"] + CATEGORIES
        ],
        "background": feature_splits[0].sample(n=256, random_state=SEED),
    }
    joblib.dump(bundle, MODELS / "charging_models.joblib", compress=3)
    (REPORTS / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    explain_models(reg, cls, feature_splits[0], x_test, demand[2], classes[2], REPORTS)
    print("Training, forecasts and explanations completed.", flush=True)


if __name__ == "__main__":
    main()
