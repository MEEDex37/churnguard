# Step 3: score the six tuned models on the 20% test part. This is the only time the test part is used,
# so the script refuses to run if results/test_step3.csv already exists.
# Run: .venv\Scripts\python.exe notebooks\step3_test.py --yes-use-the-test-set
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import churnguard as cg  # noqa: E402

OUT = ROOT / "results" / "test_step3.csv"
FILES = ["lr_tuned", "xgboost_tuned", "rf_tuned", "svm_tuned", "mlp_tuned", "tabnet_tuned"]

assert "--yes-use-the-test-set" in sys.argv, "the test set is used only once; add --yes-use-the-test-set"
assert not OUT.exists(), f"{OUT.name} exists: the test set was already used, don't score it again"
X, y = cg.load()
X_train, X_test, y_train, y_test = cg.split(X, y)

# each saved model as it is: no retraining, its own cutoff from cross-validation
rows = []
for f in FILES:
    b = joblib.load(ROOT / "models" / f"{f}.joblib")
    t = time.perf_counter()
    p = b["pipeline"].predict_proba(X_test)[:, 1]
    sec = time.perf_counter() - t
    hard = (p >= b["cutoff"]).astype(int)
    rows.append({"model": b["model"], "recall": recall_score(y_test, hard), "precision": precision_score(y_test, hard),
                 "f1": f1_score(y_test, hard), "pr_auc": average_precision_score(y_test, p),
                 "roc_auc": roc_auc_score(y_test, p), "accuracy": accuracy_score(y_test, hard),
                 "cutoff": b["cutoff"], "predict_s_test": sec, "test_rows": len(y_test)})
t = pd.DataFrame(rows)
t.to_csv(OUT, index=False)
pd.set_option("display.width", 220)
print(t.round(3).to_string(index=False))
