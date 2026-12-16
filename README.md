# ChurnGuard

Customer churn prediction for a telecom company. Machine Learning course project, Capital University, Faculty of Engineering, 2026/2027.

ChurnGuard predicts which customers are likely to leave, shows the main reasons for each customer, and ranks customers by revenue at risk (churn probability × monthly revenue), so a retention team can call the most valuable at-risk customers first.

## Results

Six models go through the same pipeline (`churnguard.py`), are compared with 5-fold stratified cross-validation on an 80% training part, and are tuned with a random search (12 settings each). The final model, picked from the cross-validation table before looking at the test set, is the **tuned XGBoost**. The 20% test part (10,210 customers) was scored once:

| Model | Recall | Precision | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost (final)** | 0.803 | 0.362 | 0.499 | 0.450 | 0.675 |
| Random Forest | 0.746 | 0.366 | 0.491 | 0.439 | 0.667 |
| Keras MLP | 0.844 | 0.328 | 0.473 | 0.389 | 0.625 |
| Logistic Regression | 0.800 | 0.326 | 0.463 | 0.373 | 0.613 |
| SVM (RBF) | 0.857 | 0.320 | 0.466 | 0.367 | 0.606 |
| TabNet | 0.861 | 0.312 | 0.458 | 0.353 | 0.591 |

All the tables (before and after tuning, times, model sizes) are in `results/` and in the app's "Model comparison" tab. The EDA charts and the SHAP chart are in `results/figures/`.

## Just run the app (Windows)

1. Install Python 3.13 from python.org (tick "Add python.exe to PATH").
2. Download the project (green **Code** button, then **Download ZIP**) and extract it.
3. Double-click `run_app.bat` (if Windows warns about it, click "More info", then "Run anyway"). The first time it installs what the app needs (a few minutes), then the app opens in your browser. After that it starts in a few seconds. The app does not need the data.
4. To try the CSV upload tab, download the data (see [Data](#data)) and upload `cell2cellholdout.csv`.

Close the black window to stop the app.

## Full setup (notebooks and scripts)

1. Install Python 3.13.
2. In the project folder:
   ```
   py -3.13 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. In VS Code, open a notebook, click **Select Kernel** and pick `.venv (Python 3.13)`.

## Data

Cell2Cell telecom churn dataset (Teradata Center for Customer Relationship Management, Duke University), from Kaggle: https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom

The data is not in the GitHub repository. Download it from Kaggle and put `cell2celltrain.csv` and `cell2cellholdout.csv` in a `data/` folder.

Only `cell2celltrain.csv` has churn labels (51,047 rows, 28.82% churn); it is used for training and testing. `cell2cellholdout.csv` (20,000 rows) has an empty `Churn` column, so it is used for the CSV upload in the app and for the SHAP chart.

## How to run each part

Run these from the project folder.

| What | Command |
|---|---|
| The app | `.venv\Scripts\python.exe -m streamlit run app\app.py` |
| Self-check of the shared code | `.venv\Scripts\python.exe churnguard.py` |
| First look at the raw data | `.venv\Scripts\python.exe notebooks\step0_data_check.py data` |
| Data checks and EDA charts | `notebooks/01_data_check_eda.ipynb` |
| Logistic Regression and XGBoost | `notebooks/02_traditional_models.ipynb` |
| Cross-validation for one model | `.venv\Scripts\python.exe notebooks\step3_models.py <lr, xgboost, rf, svm, mlp or tabnet>` |
| Tuning one model | `.venv\Scripts\python.exe notebooks\step3_tune.py <key>`, then `step3_models.py <key> --tuned` |
| Comparison table | `.venv\Scripts\python.exe notebooks\step3_table.py` (add `--tuned` for the tuned table) |
| SHAP chart | `.venv\Scripts\python.exe notebooks\step5_shap_chart.py` |

`notebooks/step3_test.py` scored the test set once and refuses to run again.

## Folders

| Path | Contents |
|---|---|
| `churnguard.py` | shared code: loading, the 80/20 split, cleaning, the pipeline, evaluation, scoring, SHAP reasons |
| `app/` | the Streamlit app, its theme and its own small `requirements.txt` |
| `notebooks/` | the two notebooks and the script for each step |
| `models/` | the final model (pipeline + cutoff) and the form's starting values |
| `results/` | comparison tables, tuning results, EDA and SHAP charts |
| `data/` | the Kaggle CSV files (not in GitHub, see [Data](#data)) |

## License

MIT, see [LICENSE](LICENSE).
