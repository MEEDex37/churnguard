# ChurnGuard

Customer churn prediction and retention-priority system for telecom operators. Machine Learning course project, Helwan University, Faculty of Engineering, 2026/2027.

ChurnGuard predicts which customers are likely to leave, explains the main reasons for each customer, and ranks customers by revenue at risk (churn probability × monthly revenue) so a retention team contacts the most valuable at-risk customers first.

**Status:** proposal approved 2026-12-01. Step 0 done: data and library checks (`notebooks/step0_*.py`) and a pinned environment. Models not started yet.

## Setup

Main place to run: **VS Code** on Windows, with the Python and Jupyter extensions.

1. Install Python 3.13 (`py install 3.13`).
2. In the repository folder:
   ```
   py -3.13 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Open a notebook in VS Code, click **Select Kernel** and pick `.venv (Python 3.13)`.

Backup: **Google Colab**. `requirements.txt` is pinned to Colab's preinstalled versions (checked 2026-12-01), so `pip install -r requirements.txt` there only adds streamlit and pytorch-tabnet.

## Data

Cell2Cell telecom churn dataset (Teradata Center for Customer Relationship Management, Duke University), Kaggle mirror: https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom

The data is **not** stored in this repository (its licence on Kaggle is listed as "Unknown"). To get it:

1. Log in to Kaggle and download the dataset zip from the page above.
2. Unzip it and put `cell2celltrain.csv` and `cell2cellholdout.csv` in a `data/` folder at the root of this repository.

Only `cell2celltrain.csv` has churn labels (51,047 rows, 28.82% churn); it is used for training and testing. `cell2cellholdout.csv` (20,000 rows) has an empty `Churn` column and is used only to demonstrate batch scoring in the app.

## Layout

| Folder | Contents |
|---|---|
| `data/` | the Kaggle CSV files (not in git) |
| `notebooks/` | one notebook per stage: data check and EDA, traditional models, deep models, comparison and SHAP |
| `app/` | the Streamlit app |
| `models/` | the saved final pipeline (preprocessing + model + decision cutoff) |
| `results/` | comparison tables and charts |

## Planned models

Logistic Regression, SVM (RBF kernel, on a stratified sample), Random Forest, XGBoost, a Keras MLP and TabNet, compared on recall, precision, F1, PR-AUC, ROC-AUC and accuracy, plus training and prediction time and model size.

## License

MIT, see [LICENSE](LICENSE).
