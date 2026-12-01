"""Step 2: fit the XGBoost pipeline on the whole 80% part and save it, with its cutoff, for the app.

The cutoff comes from the 5-fold out-of-fold predictions (same rule as step 1: highest F1), never the test set.
The test part is not touched. Prints the saved file size (the "model size" of the plan) and the spread of the
out-of-fold probabilities, which is what the Low/Medium/High lines are chosen from.
Run from the repo root:  .venv\\Scripts\\python.exe notebooks\\step2_save_model.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import churnguard as cg  # noqa: E402

X, y = cg.load()
X_train, X_test, y_train, y_test = cg.split(X, y)
ratio = (y_train == 0).sum() / (y_train == 1).sum()
model = XGBClassifier(scale_pos_weight=ratio, random_state=cg.SEED, n_jobs=-1)  # same settings as notebook 02

row, oof = cg.evaluate("XGBoost", model, X_train, y_train)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})

pipe = cg.build(model).fit(X_train, y_train)
out = ROOT / "models" / "xgboost.joblib"
# the app's one-customer form starts from a typical customer (median number, most common text) of the 80% part,
# because the data itself is never pushed and so is not there when the app is deployed
fields = [c for c in X_train.columns if c not in ["CustomerID", *cg.RETENTION]]
num = X_train[fields].select_dtypes("number").columns
typical = {c: float(X_train[c].median()) if c in num else X_train[c].mode()[0] for c in fields}
choices = {c: sorted(X_train[c].dropna().unique().tolist()) for c in fields if c not in num}
joblib.dump({"pipeline": pipe, "cutoff": row["cutoff"], "model": "XGBoost",
             "trained_on": f"80% part, {len(y_train):,} rows, seed {cg.SEED}"}, out)
print("saved", out.name, out.stat().st_size, "bytes (the model size)")
# kept in its own file so the model file's size stays the model size
form = ROOT / "models" / "form_defaults.joblib"
joblib.dump({"fields": fields, "typical": typical, "choices": choices}, form)
print("saved", form.name, form.stat().st_size, "bytes")

# spread of the out-of-fold probabilities, for choosing the risk lines
print("oof quantiles 10..90:", np.round(np.quantile(oof, np.linspace(0.1, 0.9, 9)), 3))
np.save(ROOT / "results" / "oof_xgboost_step2.npy", oof)
