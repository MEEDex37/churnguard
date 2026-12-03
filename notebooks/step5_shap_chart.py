"""Step 5: one overall SHAP chart for the report: which fields the final model relies on most, across customers.

Runs churnguard.explain() (XGBoost's own TreeSHAP, summed into the 53 original fields) on the holdout file
(20,000 customers the model never trained on; the user's choice, 2026-12-04). Never the test part.
Importance of a field = the mean of |SHAP value| over customers, taken AFTER explain() has summed each field's
encoded columns per customer (abs per encoded column first would inflate fields with many categories).
Writes results/shap_overall.csv (all 53 fields) and results/figures/shap_overall.png (top 15).
Run from the repo root: .venv\\Scripts\\python.exe notebooks\\step5_shap_chart.py
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import churnguard as cg  # noqa: E402

TOP = 15
BAR, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#52514e", "#e6e5e0"  # same colours as the EDA charts

bundle = joblib.load(ROOT / "models" / "xgboost_tuned.joblib")
X = pd.read_csv(cg.DATA / "cell2cellholdout.csv")
vals, base = cg.explain(bundle, X)
assert vals.shape == (20_000, 53), vals.shape

imp = vals.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")
share = (imp / imp.sum()).rename("share_of_total")
pd.concat([imp, share], axis=1).rename_axis("field").to_csv(ROOT / "results" / "shap_overall.csv", float_format="%.6f")
print(f"customers: {len(vals):,} | fields: {vals.shape[1]} | base value (log-odds): {base:.7f}")
print(f"top {TOP} fields hold {share.head(TOP).sum():.1%} of the total mean |SHAP|")
print(pd.concat([imp, share], axis=1).head(TOP).round(4).to_string())

top = imp.head(TOP)[::-1]
fig, ax = plt.subplots(figsize=(8, 5.6))
ax.barh(top.index, top.values, height=0.75, color=BAR, edgecolor="white", linewidth=2, zorder=2)
ax.set_xlabel("mean |SHAP value| over 20,000 holdout customers (log-odds)", color=MUTED)
ax.set_title(f"Which fields the final model (tuned XGBoost) relies on most: top {TOP} of 53",
             loc="left", fontsize=11, color=INK)
ax.tick_params(colors=MUTED, labelsize=9)
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color(GRID)
fig.text(0.01, 0.01, "Shows what the model uses for its scores, not what makes customers leave.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
(ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(ROOT / "results" / "figures" / "shap_overall.png", dpi=180, facecolor="white")
print("saved results/shap_overall.csv and results/figures/shap_overall.png")
