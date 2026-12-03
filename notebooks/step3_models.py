"""Step 3: the six models through the one pipeline, 5-fold CV on the 80% part, then fit on the whole 80% and save.

One model per run, so a crash or a slow model never loses the others. Each run writes
  results/cv_step3_<key>.csv   one row: the CV metrics, the saved file size, the settings
  results/oof_<key>_step3.npy  the out-of-fold probabilities (git-ignored)
  models/<key>.joblib          pipeline + cutoff, the same bundle as step 2 (its size = the model size)
The test part is not touched. Settings are library defaults plus class weights: NOT tuned.

Run from the repo root:
  .venv\\Scripts\\python.exe notebooks\\step3_models.py rf             (keys: lr xgboost rf svm mlp tabnet)
  .venv\\Scripts\\python.exe notebooks\\step3_models.py rf --twice     (CV twice, reports whether they match)
  .venv\\Scripts\\python.exe notebooks\\step3_models.py rf --smoke     (2,000 rows, saves nothing in the repo)
"""
import argparse
import json
import sys
import tempfile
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


def make(key, ratio, svm_n):
    """A fresh, unfitted model. ratio = stayers per leaver in the 80% part (the class weight)."""
    if key == "lr":
        import warnings
        from sklearn.linear_model import LogisticRegression
        # sklearn 1.6.1 passes a print option newer scipy no longer knows; it only affects printing (notebook 02)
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
    ap.add_argument("--svm-n", type=int, default=10000, help="SVM sample size per fit")
    ap.add_argument("--twice", action="store_true", help="run the CV twice and compare")
    ap.add_argument("--smoke", action="store_true", help="2,000 rows, nothing saved in the repo")
    ap.add_argument("--tuned", action="store_true", help="use the best setting in results/tune_<key>.json")
    a = ap.parse_args()
    tag = "_tuned" if a.tuned else ""

    X, y = cg.load()
    X_train, X_test, y_train, y_test = cg.split(X, y)  # X_test is not touched
    if a.smoke:
        X_train, _, y_train, _ = cg.train_test_split(X_train, y_train, train_size=2000, stratify=y_train,
                                                     random_state=cg.SEED)
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    name = NAMES[a.key] + (" (tuned)" if a.tuned else "")
    best = json.loads((ROOT / "results" / f"tune_{a.key}.json").read_text()) if a.tuned else {}

    def fresh():
        m, s = make(a.key, ratio, min(a.svm_n, int(len(y_train) * 0.8)))
        return m.set_params(**best), s + (f" | tuned: {best}" if best else "")

    model, settings = fresh()
    row, oof = cg.evaluate(name, model, X_train, y_train)
    if a.twice:
        row2, oof2 = cg.evaluate(name, fresh()[0], X_train, y_train)
        diff = np.abs(oof - oof2).max()
        print(f"rerun: OOF identical {np.array_equal(oof, oof2)}, max difference {diff:.3g}; "
              + ", ".join(f"{k} {row[k]:.6f} vs {row2[k]:.6f}" for k in ("recall", "pr_auc", "roc_auc", "cutoff")))
        row["rerun_max_oof_diff"] = diff

    t = time.perf_counter()
    pipe = cg.build(model).fit(X_train, y_train)
    row["final_fit_s"] = time.perf_counter() - t
    out_dir = Path(tempfile.mkdtemp()) if a.smoke else ROOT / "models"
    out = out_dir / f"{a.key}{tag}.joblib"
    joblib.dump({"pipeline": pipe, "cutoff": row["cutoff"], "model": name,
                 "trained_on": f"80% part, {len(y_train):,} rows, seed {cg.SEED}"}, out)
    row["file_bytes"] = out.stat().st_size
    # the saved file must give the same scores as the model in memory, or the size measures the wrong thing
    back = joblib.load(out)["pipeline"].predict_proba(X_train.iloc[:500])[:, 1]
    assert np.allclose(back, pipe.predict_proba(X_train.iloc[:500])[:, 1], atol=1e-6), "reloaded model differs"
    row["settings"] = settings
    if hasattr(pipe[-1], "epochs_run_"):
        row["epochs_final_fit"] = pipe[-1].epochs_run_

    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    if a.smoke:
        print("smoke run OK (saved + reloaded in", out_dir, ")")
        return
    pd.DataFrame([row]).to_csv(ROOT / "results" / f"cv_step3_{a.key}{tag}.csv", index=False)
    np.save(ROOT / "results" / f"oof_{a.key}{tag}_step3.npy", oof)


if __name__ == "__main__":
    main()
