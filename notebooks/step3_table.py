"""Step 3: join the six results/cv_step3_<key>.csv rows into one table and print it.
Run from the repo root after step3_models.py has run for every model:
  .venv\\Scripts\\python.exe notebooks\\step3_table.py           (default settings -> results/cv_step3_all.csv)
  .venv\\Scripts\\python.exe notebooks\\step3_table.py --tuned   (tuned settings -> results/cv_step3_all_tuned.csv)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
tag = "_tuned" if "--tuned" in sys.argv else ""
KEYS = ["lr", "xgboost", "rf", "svm", "mlp", "tabnet"]
files = [ROOT / "results" / f"cv_step3_{k}{tag}.csv" for k in KEYS]
missing = [f.name for f in files if not f.exists()]
assert not missing, f"no results yet: {missing}; run step3_models.py for them first"
t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
t.to_csv(ROOT / "results" / f"cv_step3_all{tag}.csv", index=False)
cols = ["model", "recall", "precision", "f1", "pr_auc", "roc_auc", "accuracy", "cutoff",
        "fit_s_per_fold", "predict_s_per_fold", "file_bytes"]
pd.set_option("display.width", 220)
print(t[cols].sort_values("pr_auc", ascending=False).round(3).to_string(index=False))
