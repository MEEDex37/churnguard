# Shared code for ChurnGuard: data loading, cleaning, the pipeline, evaluation and scoring.
# Run this file directly to run the self-checks at the bottom.
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

SEED = 42
DATA = Path(__file__).resolve().parent / "data"
RETENTION = ["RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]
UNKNOWN_TEXT = ["HandsetPrice", "MaritalStatus"]
UNKNOWN_ZERO = ["AgeHH1", "AgeHH2", "IncomeGroup"]


# read the labelled file, Churn becomes y (1 = left)
def load(path=DATA / "cell2celltrain.csv"):
    df = pd.read_csv(path)
    assert set(df["Churn"].unique()) == {"Yes", "No"}, "expected only Yes/No in Churn"
    y = (df.pop("Churn") == "Yes").astype(int)
    return df, y


# 80/20 split, the 20% test part is only used once at the end
def split(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


# "Unknown" text and impossible zeros become missing, plus a flag column for each
def clean(X, drop=()):
    X = X.drop(columns=["CustomerID", "Churn", *drop], errors="ignore").copy()
    for c in UNKNOWN_TEXT:
        X[c] = X[c].mask(X[c] == "Unknown")  # mask keeps the column as text even for a single row
    for c in UNKNOWN_ZERO:
        X[c] = X[c].replace(0, np.nan)
    X["HandsetPrice"] = pd.to_numeric(X["HandsetPrice"])
    for c in UNKNOWN_TEXT + UNKNOWN_ZERO:
        X[c + "_unknown"] = X[c].isna().astype(int)
    X["ServiceArea"] = X["ServiceArea"].str[:3]
    return X


# clean -> fill missing -> scale numbers / one-hot text -> model
def build(model, drop=RETENTION):
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        # handle_unknown="ignore" so a rare ServiceArea missing from a fold doesn't crash
        ("txt", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_exclude="number")),
    ])
    return Pipeline([("clean", FunctionTransformer(clean, kw_args={"drop": list(drop)})),
                     ("prep", prep), ("model", model)])


# cutoff with the best F1
def best_cutoff(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thr[np.argmax(f1)])


# 5-fold CV, returns one row of metrics and the out-of-fold probabilities
def evaluate(name, model, X, y, drop=RETENTION):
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


# Keras and TabNet want a dense float32 array
def _dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


# RBF SVM trained on a sample of n rows (full data is too slow)
# ClassifierMixin has to come before BaseEstimator or sklearn doesn't see it as a classifier
class SampledSVC(ClassifierMixin, BaseEstimator):
    def __init__(self, n=10000, C=1.0, gamma="scale"):
        self.n, self.C, self.gamma = n, C, gamma

    def fit(self, X, y):
        y = np.asarray(y)
        if self.n < len(y):
            X, _, y, _ = train_test_split(X, y, train_size=self.n, stratify=y, random_state=SEED)
        self.model_ = SVC(kernel="rbf", C=self.C, gamma=self.gamma, probability=True, class_weight="balanced",
                          random_state=SEED).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


# small Keras MLP, early stopping on PR-AUC using 10% of its training rows
class KerasMLP(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden=(64, 32), dropout=0.2, pos_weight=1.0, lr=1e-3, epochs=100, patience=10,
                 batch_size=256):
        self.hidden, self.dropout, self.pos_weight, self.lr = hidden, dropout, pos_weight, lr
        self.epochs, self.patience, self.batch_size = epochs, patience, batch_size

    def fit(self, X, y):
        import keras
        keras.utils.set_random_seed(SEED)
        Xt, Xv, yt, yv = train_test_split(_dense(X), np.asarray(y), test_size=0.1, stratify=y, random_state=SEED)
        layers = [keras.Input((Xt.shape[1],))]
        for h in self.hidden:
            layers += [keras.layers.Dense(h, activation="relu"), keras.layers.Dropout(self.dropout)]
        m = keras.Sequential(layers + [keras.layers.Dense(1, activation="sigmoid")])
        m.compile(keras.optimizers.Adam(learning_rate=self.lr), "binary_crossentropy",
                  metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
        stop = keras.callbacks.EarlyStopping("val_pr_auc", mode="max", patience=self.patience,
                                             restore_best_weights=True)
        h = m.fit(Xt, yt, validation_data=(Xv, yv), epochs=self.epochs, batch_size=self.batch_size,
                  class_weight={0: 1.0, 1: float(self.pos_weight)}, callbacks=[stop], verbose=0)
        self.model_, self.epochs_run_, self.classes_ = m, len(h.history["loss"]), np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.model_.predict(_dense(X), batch_size=4096, verbose=0).ravel()
        return np.c_[1 - p, p]


# TabNet with balanced batches, early stopping on ROC-AUC using 10% of its training rows
class TabNet(ClassifierMixin, BaseEstimator):
    def __init__(self, n_d=8, n_steps=3, gamma=1.3, lambda_sparse=1e-3, lr=2e-2, max_epochs=100, patience=10,
                 batch_size=1024):
        self.n_d, self.n_steps, self.gamma, self.lambda_sparse, self.lr = n_d, n_steps, gamma, lambda_sparse, lr
        self.max_epochs, self.patience, self.batch_size = max_epochs, patience, batch_size

    def fit(self, X, y):
        from pytorch_tabnet.tab_model import TabNetClassifier
        Xt, Xv, yt, yv = train_test_split(_dense(X), np.asarray(y), test_size=0.1, stratify=y, random_state=SEED)
        self.model_ = TabNetClassifier(n_d=self.n_d, n_a=self.n_d, n_steps=self.n_steps, gamma=self.gamma,
                                       lambda_sparse=self.lambda_sparse, optimizer_params={"lr": self.lr},
                                       seed=SEED, verbose=0)
        self.model_.fit(Xt, yt, eval_set=[(Xv, yv)], eval_metric=["auc"], weights=1, max_epochs=self.max_epochs,
                        patience=self.patience, batch_size=self.batch_size)
        self.epochs_run_, self.classes_ = len(self.model_.history["loss"]), np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(_dense(X))


# risk levels: Low below the model's cutoff, Medium up to HIGH, High from HIGH
HIGH = 0.6


# probability, risk level and priority (probability x revenue) for each customer, sorted as a call list
# customers with missing or zero revenue get priority 0 and go to the end
def score(bundle, X):
    assert bundle["cutoff"] < HIGH, f"cutoff {bundle['cutoff']:.3f} is not below the High line {HIGH}"
    p = bundle["pipeline"].predict_proba(X)[:, 1]
    rev = pd.to_numeric(X["MonthlyRevenue"], errors="coerce")
    known = (rev > 0).to_numpy()
    out = pd.DataFrame({"CustomerID": X["CustomerID"] if "CustomerID" in X else None,
                        "probability": p,
                        "risk": np.select([p >= HIGH, p >= bundle["cutoff"]], ["High", "Medium"], "Low"),
                        "MonthlyRevenue": rev,
                        "priority": np.where(known, p * rev, 0.0),
                        "note": np.where(known, "", "revenue unknown")}, index=X.index)
    return (out.assign(_known=known).sort_values(["_known", "priority", "probability"], ascending=False)
            .drop(columns="_known"))


# SHAP values per original field (XGBoost's built-in pred_contribs, so no shap package needed)
# one-hot columns and _unknown flags are added back into their field; positive = raises the risk
def explain(bundle, X):
    import xgboost as xgb
    pipe = bundle["pipeline"]
    contrib = pipe[-1].get_booster().predict(xgb.DMatrix(pipe[:-1].transform(X)), pred_contribs=True)
    fields = []
    for name, steps, cols in pipe.named_steps["prep"].transformers_:
        if name == "num":
            fields += [c.removesuffix("_unknown") for c in cols]
        elif name == "txt":
            fields += [c for c, cats in zip(cols, steps[-1].categories_) for _ in cats]
    assert len(fields) == contrib.shape[1] - 1, f"{len(fields)} fields for {contrib.shape[1] - 1} columns"
    vals = pd.DataFrame(contrib[:, :-1].T, index=fields, columns=X.index).groupby(level=0, sort=False).sum().T
    return vals, float(contrib[0, -1])


# fake model for the self-check, returns the probability stored in column p
class _Fixed:
    def predict_proba(self, X):
        return np.c_[1 - X["p"].to_numpy(), X["p"].to_numpy()]


if __name__ == "__main__":
    # risk levels and priority order on four made-up customers
    s = score({"pipeline": _Fixed(), "cutoff": 0.358},
              pd.DataFrame({"CustomerID": [1, 2, 3, 4], "p": [0.2, 0.5, 0.7, 0.9],
                            "MonthlyRevenue": [100, np.nan, 0, 50]}))
    assert s["CustomerID"].tolist() == [4, 1, 3, 2], s
    assert s.set_index("CustomerID")["risk"].to_dict() == {1: "Low", 2: "Medium", 3: "High", 4: "High"}
    assert s["priority"].round(6).tolist() == [45.0, 20.0, 0.0, 0.0]
    assert s["note"].tolist() == ["", "", "revenue unknown", "revenue unknown"]

    # cleaning must give the missing-value counts found in the raw data
    X, y = load()
    C = clean(X)
    assert "CustomerID" not in C and C["HandsetPrice"].dtype.kind == "f"
    assert C["HandsetPrice_unknown"].sum() == 28982 and C["MaritalStatus_unknown"].sum() == 19700
    assert C["AgeHH1_unknown"].sum() == 13917 + 909 and C["IncomeGroup_unknown"].sum() == 12835
    assert C["ServiceArea"].dropna().str.len().eq(3).all()
    assert not any(c in clean(X, RETENTION) for c in RETENTION)
    from sklearn.base import is_classifier
    assert all(is_classifier(build(m())) for m in (SampledSVC, KerasMLP, TabNet)), "wrapper not seen as a classifier"

    # SHAP values of the final model must add up to its probabilities
    import joblib
    bundle = joblib.load(Path(__file__).resolve().parent / "models" / "xgboost_tuned.joblib")
    Xs = split(X, y)[0].iloc[:500]
    vals, base = explain(bundle, Xs)
    assert set(vals.columns) == {c for c in clean(X, RETENTION) if not c.endswith("_unknown")}, "not the raw fields"
    p = bundle["pipeline"].predict_proba(Xs)[:, 1]
    assert np.allclose(1 / (1 + np.exp(-(base + vals.sum(axis=1)))), p, atol=1e-5), "SHAP sum != probability"
    print("self-check passed:", C.shape[1], "columns after cleaning,", C.select_dtypes("number").shape[1], "numeric")
