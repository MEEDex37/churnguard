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


def _dense(X):
    """Keras and TabNet need a dense float32 array; the encoder may hand over a sparse matrix."""
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)


# ClassifierMixin must come first: with BaseEstimator first, sklearn 1.6 treats the wrapper as a non-classifier
# and RandomizedSearchCV refuses predict_proba scoring (seen 2026-12-02)
class SampledSVC(ClassifierMixin, BaseEstimator):
    """RBF SVM fitted on a stratified, seeded sample of n of its training rows (SVM time grows about with
    rows squared). Sampling happens inside fit, so CV still predicts every validation row."""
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


class KerasMLP(ClassifierMixin, BaseEstimator):
    """Small Keras MLP. Leavers weigh pos_weight times more in the loss. Early stopping watches PR-AUC on a
    10% split of the training rows it is given (never the CV validation fold)."""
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


class TabNet(ClassifierMixin, BaseEstimator):
    """pytorch-tabnet with balanced resampling (weights=1: each batch draws leavers and stayers equally often).
    Early stopping watches ROC-AUC on a 10% split of the training rows it is given."""
    # defaults = pytorch-tabnet 4.1.0's own (n_d = n_a = 8, n_steps 3, gamma 1.3, lambda_sparse 1e-3, lr 0.02)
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


# Medium/High line, chosen on XGBoost's out-of-fold scores and kept for the tuned XGBoost.
# The Low/Medium line is the model's saved cutoff.
HIGH = 0.6


def score(bundle, X):
    """Saved bundle + raw rows -> probability, risk, priority, sorted as the call list.
    Priority = probability x MonthlyRevenue. Missing or <= 0 revenue: priority 0, "revenue unknown", ranked last."""
    # HIGH was picked on XGBoost's scores; a model whose cutoff reaches it needs new risk lines first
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


def explain(bundle, X):
    """SHAP values of a saved XGBoost bundle per raw field -> (table rows x fields, base value), in log-odds:
    positive raises the risk, negative lowers it; base + row sum = the model's log-odds for that row.
    Uses XGBoost's own TreeSHAP (pred_contribs), equal to shap.TreeExplainer on 2,000 holdout rows (checked
    2026-12-02), so the app needs no shap package. One-hot columns and the "_unknown" flags are summed into their
    field; SHAP values add up, so the sum is exact."""
    import xgboost as xgb
    pipe = bundle["pipeline"]
    contrib = pipe[-1].get_booster().predict(xgb.DMatrix(pipe[:-1].transform(X)), pred_contribs=True)
    fields = []  # raw field of each encoded column, by position: numbers 1 column each, text 1 per category
    for name, steps, cols in pipe.named_steps["prep"].transformers_:
        if name == "num":
            fields += [c.removesuffix("_unknown") for c in cols]
        elif name == "txt":
            fields += [c for c, cats in zip(cols, steps[-1].categories_) for _ in cats]
    assert len(fields) == contrib.shape[1] - 1, f"{len(fields)} fields for {contrib.shape[1] - 1} columns"
    vals = pd.DataFrame(contrib[:, :-1].T, index=fields, columns=X.index).groupby(level=0, sort=False).sum().T
    return vals, float(contrib[0, -1])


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
    from sklearn.base import is_classifier
    assert all(is_classifier(build(m())) for m in (SampledSVC, KerasMLP, TabNet)), "wrapper not seen as a classifier"
    # self-check of explain() on the final model, 500 rows of the 80% part (never the test part)
    import joblib
    bundle = joblib.load(Path(__file__).resolve().parent / "models" / "xgboost_tuned.joblib")
    Xs = split(X, y)[0].iloc[:500]
    vals, base = explain(bundle, Xs)
    assert set(vals.columns) == {c for c in clean(X, RETENTION) if not c.endswith("_unknown")}, "not the raw fields"
    p = bundle["pipeline"].predict_proba(Xs)[:, 1]
    assert np.allclose(1 / (1 + np.exp(-(base + vals.sum(axis=1)))), p, atol=1e-5), "SHAP sum != probability"
    print("self-check passed:", C.shape[1], "columns after cleaning,", C.select_dtypes("number").shape[1], "numeric")
