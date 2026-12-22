# EV Charging Demand Prediction and Usage Pattern Analysis

**Student:** Nikita Kate  
**Domain:** Electric vehicles and sustainable transportation

This project studies historical EV charging transactions, predicts the demand of a session at charging start, classifies the session as High Demand or Normal Demand, and forecasts daily aggregate demand. The Streamlit dashboard connects the analysis, models, evaluation and explanations.

## Start the dashboard

The original dataset and trained artifacts are included. On this machine, open PowerShell in the project directory and run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501** in a browser. Alternatively, double-click `run_dashboard.bat`.

## Fresh installation and reproduction

Use **64-bit Python 3.14** (tested version 3.14.5), or a compatible Python 3.12+ environment. On a new machine, download the full project folder and open PowerShell in it.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m streamlit run app.py
```

`setup.bat` installs dependencies and retrains the models. `requirements-lock.txt` records the exact tested environment. To reproduce it on the same Python and platform, install from that file. Use Ctrl+C in the terminal to stop Streamlit. The training script regenerates the processed data, fitted models, metrics, figures and explanations. Run `.\.venv\Scripts\python.exe -m src.build_deliverables` to regenerate the PDF report and PowerPoint from those results. Training time depends on the computer. The application runs offline once the dataset and dependencies are installed.

## Dataset

- Source: [Charging Record (provided Google Drive file)](https://drive.google.com/file/d/1PMxUeYp1djE5gxiaPpB2ae3meSQGbhwF/view?usp=sharing)
- Raw data: `data/raw/charging_record.csv` (72,856 records, 13 columns)
- Cleaned sessions: `data/processed/charging_sessions.csv`
- Regression target: `Demand`
- High-demand classification target: `Demand >= median training demand`
- Forecast target: sum of recorded session demand by session start date

The supplied file uses numeric codes for charger type and charging company. The code meanings and physical demand unit are unspecified in the brief, so the app displays the original codes and source units. User IDs are not used for prediction.

## Project structure

```text
app.py                         Streamlit application
src/config.py                 Shared paths and feature definitions
src/data.py                   Cleaning, temporal and historical features
src/train.py                  Model training and evaluation
src/forecast.py               Recursive daily demand forecasting
src/eda.py                    Exploratory analysis and plots
src/explain.py                Permutation importance, SHAP and LIME
src/build_deliverables.py     PDF report and editable PowerPoint generator
notebooks/charging_analysis.ipynb  Analysis notebook
data/raw/                      Original provided data
data/processed/                Cleaned and engineered data
models/                        Trained regression and classification models
reports/                       Metrics, figures, predictions and report
tests/test_project.py         Feature and dashboard smoke tests
requirements.txt              Direct Python dependencies
requirements-lock.txt         Exact installed versions
setup.bat                      Windows setup and training
run_dashboard.bat              Windows dashboard launcher
```

## Application pages

1. **Usage overview** — filter dates, locations, charger types and companies. View session counts, demand, hourly trends and weekday/hour heatmap. Download filtered records.
2. **Session prediction** — select an existing charger or an unknown charger, choose start date and time, and predict demand and demand category. Optionally calculate SHAP and LIME for the submitted input.
3. **Model evaluation** — view regression MAE, MSE, RMSE and R², plus classification accuracy, precision, recall, F1 and ROC-AUC. Compare models, inspect the actual/predicted plot, confusion matrix and ROC curve.
4. **Daily forecast** — compare daily aggregate forecast models on a 28-day holdout and download the 30-day projection.
5. **Explainability** — inspect held-out permutation feature importance, global SHAP and example local SHAP/LIME weights.

## ML methodology

Sessions are divided by date into approximately 70% training, 15% validation and 15% test. A session spanning the first cut-off is excluded from training. The threshold is derived from training demand alone. Every supervised model is trained on the training period, selected by validation RMSE (regression) or validation F1 (classification), and evaluated on later unseen sessions. Historical features use only strictly earlier completed sessions. Validation and test history is frozen to the training reference. The deployed model uses the observed history to calculate features at the requested date.

Algorithms include Linear Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost and LightGBM for regression. Classification includes Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost and LightGBM. Median/majority baselines provide context. SVM uses a reproducible stratified training sample to limit quadratic training overhead. The class distribution is checked before any oversampling. Random oversampling is enabled only if the training minority share is below 35% and is applied inside the training pipeline. SMOTE and ADASYN are alternative methods when needed.

## Development and further study

Read [Development Guide](DEVELOPMENT_GUIDE.md) for the complete implementation sequence and evaluation explanation. See the `reports/` directory for computed metrics, figures, `Project_Report.pdf`, and `Project_Presentation.pptx`. For an interactive notebook, open `notebooks/charging_analysis.ipynb` through Jupyter or VS Code after installing its Python extension and selecting `.venv`.

To update the source data, place a compatible CSV at `data/raw/charging_record.csv` and rerun training and the report generator. Reopen Streamlit after retraining so cached artifacts are refreshed.

## Limitations

The data covers approximately one year, and forecasts reflect the historical timeframe. Aggregated demand is assigned to the start date of each session. Actual power-grid load and occupancy require additional information such as energy delivery curves, charger capacity and availability. Actual final duration and end time are deliberately excluded from session-start prediction because they are known only after charging. Model outputs are estimates and their error should be considered for capacity planning.


## Verification

Run the automated feature and dashboard checks after training.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

