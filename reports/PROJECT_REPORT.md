# EV Charging Demand Prediction and Usage Pattern Analysis

**Student: Nikita Kate**

**Project report**

## 1. Project objective and data

The project examines usage patterns of electric vehicle charging sessions and estimates session demand, high-demand probability and daily aggregate demand. The results can support charging station planning and capacity decisions.

The assigned Charging Record dataset contains 72,856 transactions across 14 location categories, two charger-type codes and two company codes. The observation window runs from September 2021 to September 2022. The physical demand unit and code mappings are unspecified in the source brief.

Dataset source: https://drive.google.com/file/d/1PMxUeYp1djE5gxiaPpB2ae3meSQGbhwF/view?usp=sharing

### Data quality and cleaning

| Check | Count |
| --- | --- |
| Raw records | 72,856 |
| Missing raw values | 0 |
| Exact duplicates removed | 13 |
| Invalid rows removed | 17 |
| Clean records | 72,826 |
| Demand outliers retained (IQR) | 3,439 |
| Zero duration retained | 718 |

Second-resolution timestamps are reconstructed from day/time fields. Valid positive extremes are retained. Zero durations and differences between timestamps and reported duration are documented rather than treated as fabricated corrections.

## 2. Exploratory analysis

Apartment locations account for the highest aggregate recorded demand (263,103.12 source units), followed by public areas (251,958.87). Demand and session volume should both be considered when comparing locations.

![EDA summary](eda_summary.png)

| Location | Sessions | TotalDemand | MeanDemand |
| --- | --- | --- | --- |
| apartment | 14036 | 263103.12 | 18.74 |
| public area | 14076 | 251958.87 | 17.90 |
| resort | 8854 | 153004.54 | 17.28 |
| hotel | 8598 | 126416.10 | 14.70 |
| company | 7557 | 122786.43 | 16.25 |

Hourly and daily demand patterns show variation in usage. The dashboard offers date, location, company and type filters. The correlation table and heatmap in the reports folder describe numerical relationships.

## 3. Features and evaluation design

The input features are charger location, type and company, time of session start, and historical completed-session count, mean demand and mean duration for that charger. Calendar variables include hour, day, month, weekday, weekend and cyclic hour/month encodings.

Chronological splitting is based on the session start. Training sessions must also end before validation begins. Historical features for validation and test use the frozen training reference and exclude current or later sessions. Numeric missing history is imputed using statistics learned only from training. Categories are one-hot encoded. Actual duration, current demand, end time and user ID are excluded from session-start inputs.

| Split | Rows | Start dates |
| --- | --- | --- |
| Train | 50,835 | 2021-09-30 to 2022-07-01 |
| Validation | 10,929 | 2022-07-02 to 2022-08-12 |
| Test | 11,027 | 2022-08-13 to 2022-09-30 |

35 sessions crossing the first boundary are excluded from supervised splits. The training median is 14.20, defining High Demand at or above that threshold. The minority class makes up 49.97% of training observations, so oversampling is unnecessary. Random oversampling is implemented for a minority share below 35%.

The deployed models are selected using validation RMSE or F1. All reported test results refer to the later held-out partition. The SVM uses a stratified training sample of 8,000 sessions and calibrated probabilities.

## 4. Regression results

Random Forest achieved the lowest validation RMSE (12.247). On the test set, MAE is 9.357, MSE is 161.431, RMSE is 12.706, and R2 is 0.150.

| Model | Validation RMSE | Test MAE | Test MSE | Test RMSE | Test R2 |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 12.247 | 9.357 | 161.431 | 12.706 | 0.150 |
| Gradient Boosting | 12.349 | 9.346 | 158.072 | 12.573 | 0.167 |
| LightGBM | 12.351 | 9.285 | 157.538 | 12.551 | 0.170 |
| XGBoost | 12.385 | 10.086 | 169.301 | 13.012 | 0.108 |
| Linear Regression | 12.504 | 9.487 | 161.291 | 12.700 | 0.151 |
| Decision Tree | 12.865 | 9.737 | 175.952 | 13.265 | 0.073 |
| Median baseline | 14.467 | 10.455 | 201.776 | 14.205 | -0.063 |

MAE measures typical absolute prediction error. RMSE is sensitive to larger errors. R2 indicates that substantial variability remains unexplained with the available session-start information. The selected model outperforms the median baseline on the test set, and test metrics must be interpreted as estimates rather than guarantees.

## 5. Classification results

Random Forest has the highest validation F1 (0.700). Test accuracy is 66.80%, precision 0.644, recall 0.711, F1 0.676 and ROC-AUC 0.731.

| Model | Validation F1 | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 0.700 | 0.668 | 0.644 | 0.711 | 0.676 | 0.731 |
| LightGBM | 0.688 | 0.662 | 0.639 | 0.705 | 0.670 | 0.725 |
| XGBoost | 0.687 | 0.656 | 0.620 | 0.760 | 0.683 | 0.723 |
| SVM | 0.687 | 0.656 | 0.645 | 0.650 | 0.648 | 0.706 |
| KNN | 0.675 | 0.642 | 0.629 | 0.644 | 0.637 | 0.690 |
| Logistic Regression | 0.674 | 0.653 | 0.637 | 0.669 | 0.653 | 0.712 |
| Decision Tree | 0.663 | 0.642 | 0.633 | 0.630 | 0.631 | 0.694 |
| Majority baseline | 0.663 | 0.487 | 0.487 | 1.000 | 0.655 | 0.500 |

### Confusion matrix (selected model)

| Actual / Predicted | Normal | High |
| --- | --- | --- |
| Normal | 3549 | 2111 |
| High | 1550 | 3817 |

The classifier can identify many high-demand sessions, but false positives and missed high-demand sessions remain. The ROC and confusion matrix are available in the dashboard.

## 6. Daily time-series forecasting

Daily demand is the sum of demand for sessions beginning on each date. The first and last potentially incomplete days are removed. A seasonal naive baseline repeats the value from the same weekday one week earlier; Ridge lag regression uses 1, 7, 14 and 28-day lags, rolling means and weekday cycles.

| Model | Validation RMSE | Test MAE | Test MSE | Test RMSE | Test R2 |
| --- | --- | --- | --- | --- | --- |
| Ridge lag regression | 527.799 | 798.958 | 1111305.398 | 1054.185 | -1.051 |
| Seasonal naive | 822.752 | 667.678 | 1013150.430 | 1006.554 | -0.869 |

Ridge lag regression has the lowest validation RMSE (527.80). Its test RMSE is 1054.18 and test R2 is -1.051. The seasonal naive method has a lower test RMSE. The weak out-of-period forecast indicates temporal changes and limits the reliability of planning projections.

The selected method generates a 30-day recursive projection following the last complete historical date, saved in future_forecast.csv. The forecast refers to the historical dataset window.

## 7. Explainability and application

Historical mean charger demand is the leading permutation and SHAP factor for both models. Time of day and historical duration also matter. The classification model uses charger type among its important predictors. Permutation importance measures held-out performance change, SHAP attributes predictions to encoded features, and LIME approximates local behavior.

### Regression permutation importance

| Feature | Importance |
| --- | --- |
| HistoricalMeanDemand | 2.217 |
| HourCos | 0.450 |
| HistoricalMeanDuration | 0.255 |
| ChargerCompany | 0.145 |
| Location | 0.138 |

### Classification permutation importance

| Feature | Importance |
| --- | --- |
| HistoricalMeanDemand | 0.098 |
| ChargerType | 0.046 |
| HourCos | 0.019 |
| HistoricalMeanDuration | 0.017 |
| Hour | 0.015 |

The Streamlit dashboard provides filtered usage analysis, known/new charger predictions, performance comparison, daily forecasting and global/local model explanations. It can calculate SHAP and LIME for a submitted session.

### Conclusion

The models provide useful estimates from the supplied data, with meaningful uncertainty. Additional battery state, charger power, planned charging time, station capacity and newer observations could improve forecasting and operational decisions. See the README and development guide for reproduction and execution.