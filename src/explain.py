"""Global permutation importance, SHAP attribution and local LIME explanations."""

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance

from src.config import SEED


def transformed_prediction(pipeline, task):
    processor = pipeline.named_steps["preprocess"]
    columns = list(processor.get_feature_names_out())
    estimator = pipeline.named_steps["model"]

    def predict(values):
        frame = pd.DataFrame(values, columns=columns)
        if task == "classification":
            return estimator.predict_proba(frame)
        return np.maximum(estimator.predict(frame), 0)

    return columns, predict


def local_explanations(pipeline, task, background, observation, shap_sample=None):
    columns, predict = transformed_prediction(pipeline, task)
    processor = pipeline.named_steps["preprocess"]
    reference = processor.transform(background).to_numpy(dtype=float)
    row = processor.transform(observation).to_numpy(dtype=float)
    rows = (
        row
        if shap_sample is None
        else processor.transform(shap_sample).to_numpy(dtype=float)
    )

    def shap_predict(values):
        result = predict(values)
        return result[:, 1] if task == "classification" else result

    explainer = shap.Explainer(
        shap_predict,
        reference[:24],
        algorithm="permutation",
        feature_names=columns,
        seed=SEED,
    )
    explanation = explainer(rows, max_evals=2 * len(columns) + 1, silent=True)
    local_shap = pd.DataFrame(
        {"Feature": columns, "SHAP contribution": explanation.values[0]}
    )
    local_shap = local_shap.sort_values(
        "SHAP contribution", key=lambda values: values.abs(), ascending=False
    )
    global_shap = pd.DataFrame(
        {
            "Feature": columns,
            "Mean absolute SHAP": np.abs(explanation.values).mean(axis=0),
        }
    ).sort_values("Mean absolute SHAP", ascending=False)
    categorical = [
        index for index, name in enumerate(columns) if name.startswith("category__")
    ]
    lime = LimeTabularExplainer(
        reference,
        feature_names=columns,
        categorical_features=categorical,
        mode=task,
        class_names=["Normal Demand", "High Demand"],
        random_state=SEED,
        discretize_continuous=True,
    )
    result = lime.explain_instance(
        row[0], predict, num_features=10, num_samples=1000, labels=(1,)
    )
    weights = result.as_list(label=1) if task == "classification" else result.as_list()
    local_lime = pd.DataFrame(weights, columns=["Condition", "LIME weight"])
    return local_shap, global_shap, local_lime


def explain_models(reg, cls, training, test, demand, classes, folder):
    background = training.sample(n=min(256, len(training)), random_state=SEED)
    sample = test.sample(n=min(40, len(test)), random_state=SEED)
    for task, pipeline, target, scoring in [
        ("regression", reg, demand, "neg_mean_absolute_error"),
        ("classification", cls, classes, "f1"),
    ]:
        subset = test.sample(n=min(1500, len(test)), random_state=SEED)
        importance = permutation_importance(
            pipeline,
            subset,
            target.iloc[subset.index],
            scoring=scoring,
            n_repeats=3,
            random_state=SEED,
            n_jobs=1,
        )
        pd.DataFrame(
            {
                "Feature": subset.columns,
                "Importance": importance.importances_mean,
                "Std": importance.importances_std,
            }
        ).sort_values("Importance", ascending=False).to_csv(
            folder / f"{task}_importance.csv", index=False
        )
        local, global_values, lime = local_explanations(
            pipeline, task, background, sample.iloc[:1], sample
        )
        local.to_csv(folder / f"{task}_local_shap.csv", index=False)
        global_values.to_csv(folder / f"{task}_global_shap.csv", index=False)
        lime.to_csv(folder / f"{task}_lime.csv", index=False)
        print(f"{task} explainability completed", flush=True)
    sample.iloc[:1].to_csv(folder / "explanation_session.csv", index=False)
