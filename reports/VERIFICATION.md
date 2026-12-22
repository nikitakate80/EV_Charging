# Verification record

The project was executed on Windows using Python 3.14.5 and the versions in `requirements-lock.txt`.

| Check | Result |
|---|---|
| Original Drive download and schema | Passed, 72,856 records and 13 source columns |
| Data preparation | Passed, 72,826 valid records |
| Train regression and classification candidates | Passed, all 13 requested candidates and two baselines |
| Recursive forecast | Passed, both forecast methods and 30-day output |
| Permutation importance, SHAP and LIME | Passed for both selected models |
| Notebook | Passed, all nine code cells executed and outputs saved |
| Automated tests | Passed, 3 tests including temporal history, single-session prediction and dashboard interactions |
| Streamlit browser | Running on localhost:8501; overview visually verified |
| PDF project report | Seven pages rendered and reviewed |
| Presentation | Ten slides opened/exported in PowerPoint and reviewed |
| Python lint and formatting | Passed Ruff checks |
| Python dependency consistency | Passed pip check |

Reproduce the automated checks with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`. The measured predictive performance and forecast limitations are described in `PROJECT_REPORT.md` and the PDF report.
