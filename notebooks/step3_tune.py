"""Step 3 tuning (the user's choice, 2026-12-02): random search, 12 settings per model, 3-fold CV on the 80% part,
scored by PR-AUC. The test part is not touched. Writes
  results/tune_<key>.csv   every setting tried, with its mean and spread of PR-AUC over the 3 folds
  results/tune_<key>.json  the best setting
Then run  step3_models.py <key> --tuned  to score that setting with the normal 5-fold CV and save it.

Run from the repo root:  .venv\\Scripts\\python.exe notebooks\\step3_tune.py xgboost
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "notebooks"))
import churnguard as cg  # noqa: E402
from step3_models import NAMES, make  # noqa: E402

TRIES = 12
SPACES = {
    "lr": {"C": loguniform(1e-3, 1e2)},
    "xgboost": {"n_estimators": [100, 200, 400, 800], "learning_rate": loguniform(0.01, 0.3),
                "max_depth": [3, 4, 5, 6, 8], "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
                "min_child_weight": [1, 5, 10]},
    "rf": {"n_estimators": [100, 200, 400], "max_depth": [None, 8, 12, 16, 24],
           "min_samples_leaf": [1, 2, 5, 10, 20], "max_features": ["sqrt", 0.3, 0.5]},
    "svm": {"C": loguniform(0.1, 100), "gamma": loguniform(1e-4, 1e-1)},
    "mlp": {"hidden": [(64, 32), (128, 64), (256, 128), (64,), (128, 64, 32)], "dropout": [0.0, 0.1, 0.2, 0.3, 0.5],
            "lr": loguniform(1e-4, 3e-3), "batch_size": [128, 256, 512]},
    "tabnet": {"n_d": [8, 16, 24, 32], "n_steps": [3, 4, 5, 6], "gamma": [1.0, 1.3, 1.5, 2.0],
               "lambda_sparse": loguniform(1e-5, 1e-2), "lr": [0.005, 0.01, 0.02]},
}


def main(key):
    X, y = cg.load()
    X_train, X_test, y_train, y_test = cg.split(X, y)  # X_test is not touched
    ratio = (y_train == 0).sum() / (y_train == 1).sum()
    model, _ = make(key, ratio, 10000)
    search = RandomizedSearchCV(
        cg.build(model), {f"model__{k}": v for k, v in SPACES[key].items()}, n_iter=TRIES,
        scoring="average_precision", cv=StratifiedKFold(3, shuffle=True, random_state=cg.SEED),
        random_state=cg.SEED, refit=False, error_score="raise",
        n_jobs=4 if key == "svm" else 1)  # libsvm uses one core, so 4 SVM fits run side by side
    t = time.perf_counter()
    search.fit(X_train, y_train)
    r = pd.DataFrame(search.cv_results_)
    cols = [c for c in r if c.startswith("param_")] + ["mean_test_score", "std_test_score", "mean_fit_time"]
    r = r[cols].rename(columns=lambda c: c.replace("param_model__", "")).sort_values("mean_test_score",
                                                                                   ascending=False)
    r.to_csv(ROOT / "results" / f"tune_{key}.csv", index=False)
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    (ROOT / "results" / f"tune_{key}.json").write_text(
        json.dumps(best, default=lambda o: o.item(), indent=1))  # .item(): numpy numbers -> plain numbers
    pd.set_option("display.width", 220)
    print(NAMES[key], f"search took {time.perf_counter() - t:.0f} s")
    print(r.round(4).to_string(index=False))
    print("best:", best)


if __name__ == "__main__":
    main(sys.argv[1])
