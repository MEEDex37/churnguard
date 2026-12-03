# ChurnGuard

Customer churn prediction and retention-priority system for telecom operators. Machine Learning course project, Helwan University, Faculty of Engineering, 2026/2027.

ChurnGuard predicts which customers are likely to leave, explains the main reasons for each customer, and ranks customers by revenue at risk (churn probability × monthly revenue) so a retention team contacts the most valuable at-risk customers first.

## Results

Six models were trained through one shared pipeline (`churnguard.py`), compared with 5-fold stratified cross-validation on an 80% training part, and tuned (random search, 12 settings each). The final model, chosen on the cross-validation table before the test set was used, is the **tuned XGBoost**. The 20% test part (10,210 customers) was scored once:

| Model | Recall | Precision | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| **XGBoost (final)** | 0.803 | 0.362 | 0.499 | 0.450 | 0.675 |
| Random Forest | 0.746 | 0.366 | 0.491 | 0.439 | 0.667 |
| Keras MLP | 0.844 | 0.328 | 0.473 | 0.389 | 0.625 |
| Logistic Regression | 0.800 | 0.326 | 0.463 | 0.373 | 0.613 |
| SVM (RBF) | 0.857 | 0.320 | 0.466 | 0.367 | 0.606 |
| TabNet | 0.861 | 0.312 | 0.458 | 0.353 | 0.591 |

Full tables (cross-validation before and after tuning, times, model sizes) are in `results/` and in the app's "Model comparison" tab. EDA charts and the overall SHAP chart are in `results/figures/`.

## Setup

Main place to run: **VS Code** on Windows, with the Python and Jupyter extensions.

1. Install Python 3.13 (`py install 3.13`).
2. In the repository folder:
   ```
   py -3.13 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Open a notebook in VS Code, click **Select Kernel** and pick `.venv (Python 3.13)`.

Backup: **Google Colab**. `requirements.txt` is pinned to Colab's preinstalled versions (checked 2026-12-01), except matplotlib, which is pinned to the laptop's version.

## Data

Cell2Cell telecom churn dataset (Teradata Center for Customer Relationship Management, Duke University), Kaggle mirror: https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom

The data is **not** stored in this repository (its licence on Kaggle is listed as "Unknown"). To get it:

1. Log in to Kaggle and download the dataset zip from the page above.
2. Unzip it and put `cell2celltrain.csv` and `cell2cellholdout.csv` in a `data/` folder at the root of this repository.

Only `cell2celltrain.csv` has churn labels (51,047 rows, 28.82% churn); it is used for training and testing. `cell2cellholdout.csv` (20,000 rows) has an empty `Churn` column and is used to demonstrate batch scoring in the app and for the overall SHAP chart.

## How to run

All commands run from the repository root.

| What | Command |
|---|---|
| The app | `.venv\Scripts\python.exe -m streamlit run app\app.py` |
| Self-check of the shared code | `.venv\Scripts\python.exe churnguard.py` |
| Data check (step 0) | `.venv\Scripts\python.exe notebooks\step0_data_check.py data` |
| EDA, retention-column check | `notebooks/01_data_check_eda.ipynb` |
| Logistic Regression and XGBoost (step 1) | `notebooks/02_traditional_models.ipynb` |
| One model's cross-validation and saved file | `.venv\Scripts\python.exe notebooks\step3_models.py <lr, xgboost, rf, svm, mlp or tabnet>` |
| Tuning one model | `.venv\Scripts\python.exe notebooks\step3_tune.py <key>`, then `step3_models.py <key> --tuned` |
| Comparison table | `.venv\Scripts\python.exe notebooks\step3_table.py` (add `--tuned` for the tuned table) |
| Overall SHAP chart | `.venv\Scripts\python.exe notebooks\step5_shap_chart.py` |

`notebooks/step3_test.py` scored the test set once and refuses to run again.

## Layout

| Path | Contents |
|---|---|
| `churnguard.py` | shared code: loading, the fixed 80/20 split, cleaning rules, the pipeline, evaluation, scoring, SHAP reasons |
| `app/` | the Streamlit app and its own small `requirements.txt` |
| `notebooks/` | EDA and step 1 notebooks, and the scripts of each step |
| `models/` | the saved final model (pipeline + decision cutoff), the step 2 XGBoost, and the app form's starting values |
| `results/` | comparison tables, tuning results, EDA and SHAP charts |
| `data/` | the Kaggle CSV files (not in git) |

## License

MIT, see [LICENSE](LICENSE).
