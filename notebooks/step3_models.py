# Step 3: 5-fold CV for one of the six models, then train it on the whole 80% part and save it.
# Writes results/cv_step3_<key>.csv, results/oof_<key>_step3.npy and models/<key>.joblib
# Run: .venv\Scripts\python.exe notebooks\step3_models.py rf    (keys: lr xgboost rf svm mlp tabnet)
#      add --tuned to use the best setting from step3_tune.py
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import churnguard as cg  # noqa: E402

NAMES = {"lr": "Logistic Regression", "xgboost": "XGBoost", "rf": "Random Forest", "svm": "SVM (RBF)",
         "mlp": "Keras MLP", "tabnet": "TabNet"}


# a new untrained model with its class weight (ratio = stayers per leaver)
def make(key, ratio, svm_n):
    if key == "lr":
        import warnings
        from sklearn.linear_model import LogisticRegression
        warnings.filterwarnings("ignore", message="Unknown solver options")
        return LogisticRegression(class_weight="balanced", max_iter=2000), 'class_weight="balanced", max_iter=2000'
    if key == "xgboost":
        from xgboost import XGBClassifier
        return (XGBClassifier(scale_pos_weight=ratio, random_state=cg.SEED, n_jobs=-1),
                f"defaults, scale_pos_weight={ratio:.2f}")
    if key == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return (RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=cg.SEED),
                'defaults (100 trees, full depth), class_weight="balanced"')
    if key == "svm":
        return (cg.SampledSVC(n=svm_n),
                f'RBF, C=1, probability=True, class_weight="balanced", {svm_n:,}-row stratified sample per fit')
    if key == "mlp":
        m = cg.KerasMLP(pos_weight=ratio)
        return m, (f"Dense {m.hidden} relu, dropout {m.dropout}, adam, leaver weight {ratio:.2f}, "
                   "early stop on PR-AUC (10% of the training rows)")
    if key == "tabnet":
        return cg.TabNet(), ("TabNetClassifier defaults, balanced resampling (weights=1), "
                             "early stop on ROC-AUC (10% of the training rows)")
    raise SystemExit(f"unknown model key {key!r}; use one of {list(NAMES)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=list(NAMES))
    ap.add_argument("--tuned", action="store_true", help="use the best setting in results/tune_<key>.json")
    a = ap.parse_args()
    tag = "_tuned" if a.tuned else ""

    X, y = cg.load()
    X_train, X_test, y_train, y_test = cg.split(X, y)
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    name = NAMES[a.key] + (" (tuned)" if a.tuned else "")
    best = json.loads((ROOT / "results" / f"tune_{a.key}.json").read_text()) if a.tuned else {}

    # cross-validation
    model, settings = make(a.key, ratio, 10000)
    model.set_params(**best)
    if best:
        settings += f" | tuned: {best}"
    row, oof = cg.evaluate(name, model, X_train, y_train)

    # train on the whole 80% part and save
    t = time.perf_counter()
    pipe = cg.build(model).fit(X_train, y_train)
    row["final_fit_s"] = time.perf_counter() - t
    out = ROOT / "models" / f"{a.key}{tag}.joblib"
    joblib.dump({"pipeline": pipe, "cutoff": row["cutoff"], "model": name,
                 "trained_on": f"80% part, {len(y_train):,} rows, seed {cg.SEED}"}, out)
    row["file_bytes"] = out.stat().st_size
    # the reloaded file must give the same scores as the model in memory
    back = joblib.load(out)["pipeline"].predict_proba(X_train.iloc[:500])[:, 1]
    assert np.allclose(back, pipe.predict_proba(X_train.iloc[:500])[:, 1], atol=1e-6), "reloaded model differs"
    row["settings"] = settings
    if hasattr(pipe[-1], "epochs_run_"):
        row["epochs_final_fit"] = pipe[-1].epochs_run_

    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    pd.DataFrame([row]).to_csv(ROOT / "results" / f"cv_step3_{a.key}{tag}.csv", index=False)
    np.save(ROOT / "results" / f"oof_{a.key}{tag}_step3.npy", oof)


if __name__ == "__main__":
    main()
