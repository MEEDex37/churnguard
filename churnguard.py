"""ChurnGuard shared code. Every notebook and the app import this file.

load / split: the labelled data and the one fixed 80/20 split.
build: the one Pipeline (cleaning rules of 2026-12-01 -> impute -> encode/scale -> model).
       The retention columns are dropped by default (measured 2026-12-01: they add almost nothing).
evaluate: 5-fold stratified CV on the 80%, cutoff from the out-of-fold predictions, one row of metrics.
Run this file directly for a self-check of the cleaning rules against the step 0 numbers.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
DATA = Path(__file__).resolve().parent / "data"
RETENTION = ["RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]
UNKNOWN_TEXT = ["HandsetPrice", "MaritalStatus"]  # the text "Unknown" means missing
UNKNOWN_ZERO = ["AgeHH1", "AgeHH2", "IncomeGroup"]  # 0 is impossible, so it means missing


def load(path=DATA / "cell2celltrain.csv"):
    """Labelled file -> (X, y), y = 1 for churn. CustomerID stays in X until the pipeline drops it."""
    df = pd.read_csv(path)
    assert set(df["Churn"].unique()) == {"Yes", "No"}, "expected only Yes/No in Churn"
    y = (df.pop("Churn") == "Yes").astype(int)
    return df, y


def split(X, y):
    """Stratified 80/20 with a fixed seed. Everything uses the 80%; the 20% test part is used once, at the end."""
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def clean(X, drop=()):
    """Row-by-row rules (decided 2026-12-01). Learns nothing from the data, so it is leak-free by construction."""
    X = X.drop(columns=["CustomerID", "Churn", *drop], errors="ignore").copy()
    for c in UNKNOWN_TEXT:
        X[c] = X[c].mask(X[c] == "Unknown")  # mask, not replace: keeps the text type on a one-row input
    for c in UNKNOWN_ZERO:
        X[c] = X[c].replace(0, np.nan)
    X["HandsetPrice"] = pd.to_numeric(X["HandsetPrice"])
    for c in UNKNOWN_TEXT + UNKNOWN_ZERO:
        X[c + "_unknown"] = X[c].isna().astype(int)  # also covers values that were empty in the file
    X["ServiceArea"] = X["ServiceArea"].str[:3]
    return X


def build(model, drop=RETENTION):
    """The one pipeline. Numbers: median + scaling. Text: most common value + one column per value."""
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        # unseen values (a small ServiceArea prefix missing from a fold) become all zeros instead of an error
        ("txt", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_exclude="number")),
    ])
    return Pipeline([("clean", FunctionTransformer(clean, kw_args={"drop": list(drop)})),
                     ("prep", prep), ("model", model)])


def best_cutoff(y, p):
    """Cutoff with the highest F1 on the given predictions (use out-of-fold ones, never the test set)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[np.argmax(f1)])


def evaluate(name, model, X, y, drop=RETENTION):
    """5-fold stratified CV on the training part. Returns (one row of metrics, out-of-fold probabilities).
    Recall/precision/F1/accuracy use the cutoff chosen on these same out-of-fold predictions, so they are
    slightly optimistic; PR-AUC and ROC-AUC do not depend on a cutoff. The test set gives the honest number."""
    pipe = build(model, drop)
    oof = np.zeros(len(y))
    fit_s, pred_s = [], []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        p = clone(pipe)
        t = time.perf_counter()
        p.fit(X.iloc[tr], y.iloc[tr])
        fit_s.append(time.perf_counter() - t)
        t = time.perf_counter()
        oof[va] = p.predict_proba(X.iloc[va])[:, 1]
        pred_s.append(time.perf_counter() - t)
    cut = best_cutoff(y, oof)
    hard = (oof >= cut).astype(int)
    row = {"model": name, "retention_cols": "dropped" if drop else "kept",
           "recall": recall_score(y, hard), "precision": precision_score(y, hard), "f1": f1_score(y, hard),
           "pr_auc": average_precision_score(y, oof), "roc_auc": roc_auc_score(y, oof),
           "accuracy": accuracy_score(y, hard), "cutoff": cut,
           "fit_s_per_fold": np.mean(fit_s), "predict_s_per_fold": np.mean(pred_s)}
    return row, oof


HIGH = 0.6  # Medium/High line, chosen by the user 2026-12-01; the Low/Medium line is the saved cutoff


def score(bundle, X):
    """Saved bundle + raw rows -> probability, risk, priority, sorted as the call list.
    Priority = probability x MonthlyRevenue. Missing or <= 0 revenue: priority 0, "revenue unknown", ranked last."""
    # HIGH was picked on XGBoost's scores; a model whose cutoff reaches it needs new lines (ask the user)
    assert bundle["cutoff"] < HIGH, f"cutoff {bundle['cutoff']:.3f} is not below the High line {HIGH}"
    p = bundle["pipeline"].predict_proba(X)[:, 1]
    rev = pd.to_numeric(X["MonthlyRevenue"], errors="coerce")
    known = (rev > 0).to_numpy()  # NaN > 0 is False
    out = pd.DataFrame({"CustomerID": X["CustomerID"] if "CustomerID" in X else None,
                        "probability": p,
                        "risk": np.select([p >= HIGH, p >= bundle["cutoff"]], ["High", "Medium"], "Low"),
                        "MonthlyRevenue": rev,
                        "priority": np.where(known, p * rev, 0.0),
                        "note": np.where(known, "", "revenue unknown")}, index=X.index)
    return (out.assign(_known=known).sort_values(["_known", "priority", "probability"], ascending=False)
            .drop(columns="_known"))


class _Fixed:
    """Stub pipeline for the self-check: returns the probability stored in column p."""
    def predict_proba(self, X):
        return np.c_[1 - X["p"].to_numpy(), X["p"].to_numpy()]


if __name__ == "__main__":
    # self-check of the risk and priority rules on four made-up rows
    s = score({"pipeline": _Fixed(), "cutoff": 0.358},
              pd.DataFrame({"CustomerID": [1, 2, 3, 4], "p": [0.2, 0.5, 0.7, 0.9],
                            "MonthlyRevenue": [100, np.nan, 0, 50]}))
    assert s["CustomerID"].tolist() == [4, 1, 3, 2], s  # known revenue by priority, then unknown by probability
    assert s.set_index("CustomerID")["risk"].to_dict() == {1: "Low", 2: "Medium", 3: "High", 4: "High"}
    assert s["priority"].round(6).tolist() == [45.0, 20.0, 0.0, 0.0]
    assert s["note"].tolist() == ["", "", "revenue unknown", "revenue unknown"]
    # self-check: the cleaning rules must reproduce the step 0 counts (Data Check - 2026-12-01, full labelled file)
    X, y = load()
    C = clean(X)
    assert "CustomerID" not in C and C["HandsetPrice"].dtype.kind == "f"
    assert C["HandsetPrice_unknown"].sum() == 28982 and C["MaritalStatus_unknown"].sum() == 19700
    assert C["AgeHH1_unknown"].sum() == 13917 + 909 and C["IncomeGroup_unknown"].sum() == 12835
    assert C["ServiceArea"].dropna().str.len().eq(3).all()
    assert not any(c in clean(X, RETENTION) for c in RETENTION)
    print("self-check passed:", C.shape[1], "columns after cleaning,", C.select_dtypes("number").shape[1], "numeric")
