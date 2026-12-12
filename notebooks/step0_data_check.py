# First look at the raw data: shapes, missing values, churn rate, text columns.
# Run: .venv\Scripts\python.exe notebooks\step0_data_check.py data
import sys
from pathlib import Path

import pandas as pd

d = Path(sys.argv[1])
pd.set_option("display.width", 200, "display.max_rows", 200)

# read everything as text first to see which strings are used for "missing"
raw = pd.read_csv(d / "cell2celltrain.csv", dtype=str, keep_default_na=False)
hold_raw = pd.read_csv(d / "cell2cellholdout.csv", dtype=str, keep_default_na=False)
print("train shape", raw.shape, "| holdout shape", hold_raw.shape)
print("columns identical:", list(raw.columns) == list(hold_raw.columns))

suspicious = ["", "NA", "NaN", "nan", "N/A", "?", "Unknown", "null", "NULL"]
print("\nraw strings that may mean 'missing' (train):")
for s in suspicious:
    n = (raw == s).sum()
    n = n[n > 0]
    if len(n):
        print(f"  {s!r}: {dict(n)}")

tr = pd.read_csv(d / "cell2celltrain.csv")
ho = pd.read_csv(d / "cell2cellholdout.csv")

print("\nChurn values (train):", tr["Churn"].value_counts(dropna=False).to_dict())
print("churn rate (Yes share):", round((tr["Churn"] == "Yes").mean(), 4))
print("Churn values (holdout):", ho["Churn"].value_counts(dropna=False).to_dict())

print("\nCustomerID unique (train):", tr["CustomerID"].is_unique,
      "| overlap with holdout:", len(set(tr["CustomerID"]) & set(ho["CustomerID"])))
print("CustomerID range train", tr["CustomerID"].min(), tr["CustomerID"].max(),
      "| holdout", ho["CustomerID"].min(), ho["CustomerID"].max())
print("fully duplicated rows (train, ignoring ID):", tr.drop(columns="CustomerID").duplicated().sum())

print("\ncolumn types (train):", tr.dtypes.value_counts().to_dict())
num = tr.select_dtypes("number").columns
cat = tr.select_dtypes(exclude="number").columns
print(f"numeric ({len(num)}):", list(num))
print(f"text ({len(cat)}):", list(cat))

print("\ntext columns, number of distinct values and top values (train):")
for c in cat:
    vc = tr[c].value_counts(dropna=False)
    print(f"  {c}: {len(vc)} distinct; top {dict(vc.head(4))}")

print("\nmissing values per column (pandas NaN), train / holdout:")
m = pd.DataFrame({"train": tr.isna().sum(), "holdout": ho.isna().sum()})
m = m[(m.train > 0) | (m.holdout > 0)]
m["train_%"] = (m.train / len(tr) * 100).round(2)
print(m)
print("rows with any missing (train):", tr.isna().any(axis=1).sum())

print("\nMonthlyRevenue (train):")
print(tr["MonthlyRevenue"].describe().round(2).to_dict())
print("MonthlyRevenue <= 0:", (tr["MonthlyRevenue"] <= 0).sum(), "| missing:", tr["MonthlyRevenue"].isna().sum())
print("TotalRecurringCharge (train):", tr["TotalRecurringCharge"].describe().round(2).to_dict())
print("churn rate by MonthlyRevenue missing:",
      tr.groupby(tr["MonthlyRevenue"].isna())["Churn"].apply(lambda s: round((s == "Yes").mean(), 3)).to_dict())
