# Complete development and execution guide

**EV Charging Demand Prediction and Usage Pattern Analysis**  
Student: **Nikita Kate**

## 1. Understand the project

The aim is to use the Charging Record CSV to answer three different questions. How do EV charging usage patterns vary by location, charger and time? How much demand can be expected from a session before it begins? How much aggregate demand may be recorded on future days? The dashboard exposes those answers and the model evaluation.

The source CSV has 13 columns. `UserID` and `ChargerID` identify transactions and chargers. `ChargerCompany`, `ChargerType` and `Location` describe the charger. Start and end date/time fields describe the session. `Duration` is the reported duration, and `Demand` is the target. The supplied dataset does not define the physical unit or map code 0/1 to charger technologies and brand names, so original values are preserved.

## 2. Obtain the specified dataset

The assigned PDF includes the [Google Drive download](https://drive.google.com/file/d/1PMxUeYp1djE5gxiaPpB2ae3meSQGbhwF/view?usp=sharing). The downloaded file is retained at `data/raw/charging_record.csv`. To fetch it again manually, open the link, download the CSV, and save it under that filename. Its first row must contain all the expected columns. The raw dataset has 72,856 transactions.

## 3. Set up Python

1. Install Python 3.14 (64-bit), or compatible Python 3.12+.
2. Open the project folder in VS Code or PowerShell.
3. Run `python -m venv .venv` to create the isolated environment.
4. Run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
5. Select `.venv\Scripts\python.exe` as the VS Code Python interpreter.

The important packages are pandas and NumPy for data, scikit-learn, XGBoost and LightGBM for learning, imbalanced-learn for sampling, matplotlib and Plotly for charts, SHAP and LIME for explanations, joblib for model serialization, and Streamlit for the interface.

## 4. Data understanding and cleaning

`src/data.py` loads the original data without overwriting it. It validates required fields, counts missing values, drops exact duplicates, coerces numeric columns, parses the second-resolution start and end timestamps from day/time fields with datetime columns as a fallback, normalizes categorical text, and removes invalid time sequences and negative duration or demand. Unknown category values are represented by `Unknown`. The data is sorted chronologically. Legitimate positive long-duration and high-demand records are retained because extreme usage is useful to this problem. IQR indicates potential demand outliers for inspection. Zero reported durations are retained as a documented data-quality characteristic. Timestamp discrepancies are measured rather than silently changing a reported value.

## 5. Exploratory analysis

`src/eda.py` creates the demand histogram, location demand ranking, hourly mean demand, daily trend and 7-day rolling average, and correlation heatmap. The dashboard also allows breakdown by company, charger type, weekend/weekday and date, with interactive filtering. Counts and total demand measure usage volume. Mean session demand gives a per-session comparison. The notebook provides a reproducible exploratory sequence.

## 6. Feature engineering and leakage prevention

At the start of a charging session, charger metadata and start time are known. Create hour, day, month, day of week, weekend flag, sine/cosine hour and month, and time-of-day (EDA). For each charger, build cumulative historical completed-session count, mean historical demand, and mean historical duration, using a strictly earlier end timestamp. A charger with no history gets a zero count and training-median imputed numerical history. Categories are one-hot encoded and numeric values scaled within a fitted preprocessing pipeline. End time, actual duration, current demand and user ID are excluded as model inputs.

Training uses approximately the first 70% of records by chronological date, validation the next 15%, and test the final 15%. The initial training partition contains completed sessions only. For held-out sessions, history is frozen to training observations. This is conservative and lets evaluation mimic a model with a fixed historical snapshot. The final app can use the additional observed historical transactions for a new input date, because prediction history is restricted by that date.

## 7. Regression

`src/train.py` builds a preprocessing and estimator pipeline for each model. The algorithms compared are a median baseline, Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost and LightGBM. Nonnegative predicted demand is enforced in evaluation and the app. The model with the lowest validation RMSE among trained candidates is persisted. The untouched test period measures real generalization.

- MAE measures mean absolute error in source demand units.
- MSE measures mean squared error and penalizes large mistakes.
- RMSE is the square root of MSE, in the target's units.
- R² compares prediction error to the variance of the actual demand. Values near 1 indicate better fit, while negative values can indicate weak generalization.

## 8. Classification

Use the median demand from the training partition as the threshold. A session at or above the threshold is High Demand (1), and a session below it is Normal Demand (0). The models are a majority baseline, Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost and LightGBM. A stratified sample of up to 8,000 training observations is used for the SVM to keep training practical. Assess the minority-class share. When it is below 35%, random oversampling is applied to training only through an imbalanced-learn pipeline. The median-derived classes are expected to be nearly balanced, so synthetic sampling is unnecessary for the supplied distribution. SMOTE creates interpolated minority samples and ADASYN emphasizes difficult minority cases. They should be considered for genuinely imbalanced future data, with care for categorical features and evaluation isolation.

Choose the trained classifier with the highest validation F1. Accuracy measures all correct labels. Precision measures how many predicted high-demand sessions are truly high. Recall measures how many true high sessions are caught. F1 balances precision and recall. ROC-AUC measures ranking ability across thresholds. The dashboard also displays a confusion matrix and ROC curve.

## 9. Forecasting

`src/forecast.py` aggregates demand by calendar start date, excluding the first and last possibly incomplete dates. It compares a weekly seasonal naive method (repeat the value from seven days earlier) and a regularized Ridge regression using lagged demand at 1, 7, 14 and 28 days, rolling means, and cyclic weekday features. The penultimate 28-day period is used for model selection. The final 28-day period is held out for recursive evaluation without access to future observations. The selected method is fitted using all complete daily observations and projects 30 days into the future. Values are bounded at zero.

## 10. Explainable AI

`src/explain.py` calculates permutation importance on a held-out sample, measuring performance change when input features are shuffled. It estimates SHAP contributions with a model-agnostic permutation explainer on encoded inputs, using a training reference sample and 40 test cases for global attribution. LIME fits a local surrogate for one held-out input; its weights explain the model behavior nearby. The app can also explain a user-submitted example. These attributions describe associations learned by a model, and correlated features can share importance. Encoded categorical features and scaled continuous variables are used for SHAP/LIME.

## 11. Train and generate outputs

From the project directory:

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Follow console messages for each trained model. The script writes the cleaned data, regression/classification metrics, test predictions, confusion matrix, ROC points, explanation CSVs, EDA charts, forecasting results, and the trained model bundle. `reports/metadata.json` records the exact data quality, split sizes and dates, class counts, threshold and selected models. `models/charging_models.joblib` stores fitted pipelines and historical data for the app. `data/processed/model_features.csv` contains the actual supervised feature set with split and target. Regenerate the report and presentation from fresh results with `.\.venv\Scripts\python.exe -m src.build_deliverables`.

## 12. Launch and demonstrate Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`. In the Usage overview, select a location and date range. Compare demand and session counts. In Session prediction, select a charger or enter a new charger's context, then select the start date/time. Click Predict charging demand, review the result and optional local explanations. Go to Model evaluation for metrics, Daily forecast for the 30-day projection, and Explainability to discuss feature importance. Stop the server using Ctrl+C.

## 13. Live evaluation preparation

Be ready to explain the target definition, the cleaning decisions, how date/time features were created, the difference between a regression target and a classification label, why chronological splitting avoids future leakage, why actual duration is excluded from prediction, how models were selected, and what evaluation errors mean. Practice using the app with a new input and interpreting its demand and probability separately. Review the actual results in the project report and presentation before evaluation.

## 14. Version control and submission

For a new Git repository, run the following commands in the project directory. Review the staged files before committing. The `.gitignore` excludes the virtual environment, Python caches, logs and secret files.

```powershell
git init
git add .gitignore .streamlit src app.py requirements.txt requirements-lock.txt README.md DEVELOPMENT_GUIDE.md notebooks tests setup.bat run_dashboard.bat
git commit -m "Implement EV charging analysis and prediction pipeline"
git add data reports models
git commit -m "Add trained results, dashboard artifacts and project report"
```

A GitHub repository can be created from the student's own account, then connected using its repository URL and pushed. Keep the original link in the README. Avoid including the `.venv` folder or private credentials. The submitted package contains the source, dataset, notebooks, model results, Streamlit application, report, presentation and instructions. The original PDF records the evaluation and submission guidelines.


