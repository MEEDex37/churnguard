"""ChurnGuard app: score one customer or a whole CSV with the final model (tuned XGBoost), show each customer's
SHAP reasons, and compare the six models of step 3.
Run from the repo root:  .venv\\Scripts\\python.exe -m streamlit run app\\app.py
"""
import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the saved pipeline points at churnguard.clean, so churnguard must be importable
import churnguard as cg  # noqa: E402

st.set_page_config(page_title="ChurnGuard", page_icon=":material/person_remove:")


@st.cache_resource
def load_bundle():
    # the final model, chosen in step 3 (2026-12-02): tuned XGBoost
    return (joblib.load(ROOT / "models" / "xgboost_tuned.joblib"),
            joblib.load(ROOT / "models" / "form_defaults.joblib"))


bundle, form = load_bundle()
cut = bundle["cutoff"]


@st.cache_data(max_entries=3)
def score_csv(data):
    """CSV bytes -> (missing columns, scored table or None, raw table)."""
    df = pd.read_csv(io.BytesIO(data))
    missing = [f for f in form["fields"] if f not in df.columns]
    return missing, None if missing else cg.score(bundle, df), df


@st.cache_data
def load_results():
    r = ROOT / "results"
    return pd.read_csv(r / "test_step3.csv"), pd.read_csv(r / "cv_step3_all_tuned.csv"), pd.read_csv(r / "cv_step3_all.csv")


def _show(x):
    return "missing" if pd.isna(x) else f"{x:g}" if isinstance(x, float) else str(x)


def reasons(raw, k=8):
    """One raw row -> its k strongest SHAP reasons (biggest push on the score first)."""
    v = cg.explain(bundle, raw)[0].iloc[0]
    top = v.abs().sort_values(ascending=False).index[:k]
    return pd.DataFrame({"field": top, "value": [_show(raw.iloc[0][f]) for f in top],
                         "effect": np.where(v[top] > 0, "raises risk", "lowers risk"), "shap": v[top].to_numpy()})


def show_reasons(raw):
    st.dataframe(reasons(raw), hide_index=True, column_config=REASONS, alt="This customer's strongest reasons")
    st.caption("The fields that pushed this customer's score most, compared with the model's average customer "
               "(SHAP values from XGBoost). They show what the model used, not what makes a customer leave.")


COLUMNS = {
    "probability": st.column_config.NumberColumn("Probability", format="%.3f"),
    "risk": st.column_config.TextColumn("Risk"),
    "MonthlyRevenue": st.column_config.NumberColumn("Monthly revenue", format="%.2f"),
    "priority": st.column_config.NumberColumn("Priority", format="%.2f", help="probability x monthly revenue"),
    "note": st.column_config.TextColumn("Note"),
}
REASONS = {
    "field": st.column_config.TextColumn("Field"),
    "value": st.column_config.TextColumn("This customer"),
    "effect": st.column_config.TextColumn("Effect"),
    "shap": st.column_config.NumberColumn("SHAP value", format="%+.3f",
                                          help="Push on the model's score in log-odds; positive raises the risk"),
}
COMPARE = {
    "model": st.column_config.TextColumn("Model"),
    **{c: st.column_config.NumberColumn(n, format="%.3f") for c, n in [
        ("recall", "Recall"), ("precision", "Precision"), ("f1", "F1"), ("pr_auc", "PR-AUC"),
        ("roc_auc", "ROC-AUC"), ("accuracy", "Accuracy"), ("cutoff", "Cutoff"), ("file_mb", "Saved file (MB)")]},
    "fit_s_per_fold": st.column_config.NumberColumn("Fit s / fold", format="%.1f"),
    "predict_s_per_fold": st.column_config.NumberColumn("Predict s / fold", format="%.2f"),
    "predict_s_test": st.column_config.NumberColumn("Predict s (10,210 rows)", format="%.2f"),
}
METRICS = ["recall", "precision", "f1", "pr_auc", "roc_auc", "accuracy"]


def compare_table(df, extra, alt):
    t = df.assign(model=df["model"].str.removesuffix(" (tuned)")).sort_values("pr_auc", ascending=False)
    if "file_bytes" in t:
        t["file_mb"] = t["file_bytes"] / 1e6
    st.dataframe(t[["model", *METRICS, *extra]], hide_index=True, column_config=COMPARE, alt=alt)


st.title("ChurnGuard")
st.caption(f"{bundle['model']}, trained on the {bundle['trained_on']}. "
           f"Risk: Low below {cut:.3f} (the model's cutoff), Medium from {cut:.3f} to {cg.HIGH}, High from {cg.HIGH}.")
st.caption("The probability is the model's score, not a measured chance: the class weight pushes it up "
           "(about 0.47 on average, while about 29% of customers leave). Use it to rank customers.")

one, many, compare = st.tabs(["One customer", "CSV upload", "Model comparison"])

with one:
    st.caption("Starts from a typical customer (median numbers, most common text). Change any field.")
    with st.form("customer"):
        cols = st.columns(3)
        row = {}
        for i, f in enumerate(form["fields"]):
            v = form["typical"][f]
            with cols[i % 3]:
                if f in form["choices"]:
                    opts = form["choices"][f]
                    row[f] = st.selectbox(f, opts, index=opts.index(v), key=f"f_{f}")
                else:
                    row[f] = st.number_input(f, value=v, key=f"f_{f}")
        go = st.form_submit_button("Score this customer", key="score_one", width="stretch")
    if go:
        raw = pd.DataFrame([row])
        r = cg.score(bundle, raw).iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Probability", f"{r['probability']:.3f}")
        c2.metric("Risk", r["risk"])
        c3.metric("Priority", f"{r['priority']:.2f}" if r["note"] == "" else "0, revenue unknown")
        st.subheader("Why this score")
        show_reasons(raw)

with many:
    up = st.file_uploader("Customer CSV with the same columns as cell2cellholdout.csv", type="csv", key="csv")
    if up is not None:
        try:
            missing, scored, raw = score_csv(up.getvalue())
        except Exception as e:  # trust boundary: any file can be uploaded
            st.error(f"Could not score this file: {e}")
            st.stop()
        if missing:
            st.error(f"The file is missing {len(missing)} columns: {', '.join(missing)}")
            st.stop()
        n = scored["risk"].value_counts()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers", f"{len(scored):,}")
        c2.metric("High", f"{n.get('High', 0):,}")
        c3.metric("Medium", f"{n.get('Medium', 0):,}")
        c4.metric("Low", f"{n.get('Low', 0):,}")
        st.caption(f"Priority list: highest probability x revenue first. "
                   f"{(scored['note'] != '').sum():,} customers with missing or zero revenue are ranked last. "
                   f"Click a row to see why that customer scores as they do.")
        event = st.dataframe(scored, hide_index=True, column_config=COLUMNS, alt="Customers ranked by priority",
                             # key per upload: a selection left over from the last file crashed (IndexError) or
                             # would show the wrong customer, seen 2026-12-02
                             on_select="rerun", selection_mode="single-row", key=f"ranked_{up.file_id}")
        st.download_button("Download the priority list", scored.to_csv(index=False), "churnguard_priority.csv",
                           "text/csv", key="download", icon=":material/download:")
        if event.selection.rows:
            pos = event.selection.rows[0]
            i, cid = scored.index[pos], scored["CustomerID"].iloc[pos]
            who = f"customer {cid}" if pd.notna(cid) else f"row {pos + 1} of the list"
            st.subheader(f"Why {who} scores {scored.at[i, 'probability']:.3f} ({scored.at[i, 'risk']})")
            show_reasons(raw.loc[[i]])

with compare:
    test, tuned, untuned = load_results()
    st.caption("All six models went through the same pipeline and the same 5 folds. PR-AUC ranks them; recall, "
               "precision, F1 and accuracy use each model's own cutoff, chosen on the cross-validation predictions.")
    st.subheader("Test set (used once)")
    compare_table(test, ["predict_s_test"], "Test set results of the six tuned models")
    st.caption("Each saved tuned model scored the 10,210 test customers once (2026-12-02) with its own cutoff. "
               "The final model, tuned XGBoost, was chosen on the tuned cross-validation table before this run.")
    st.subheader("Cross-validation after tuning")
    compare_table(tuned, ["cutoff", "fit_s_per_fold", "predict_s_per_fold", "file_mb"],
                  "Cross-validation results after tuning")
    st.caption("Best of 12 random settings per model. A little optimistic: the same 80% part picked and scored "
               "the settings. Times are wall-clock on the laptop (8 cores), not all from one sitting. The SVM trains "
               "on a 10,000-row sample, the others on about 32,670 rows per fold. Saved file is the model file's size.")
    st.subheader("Cross-validation before tuning")
    compare_table(untuned, ["cutoff", "fit_s_per_fold", "predict_s_per_fold", "file_mb"],
                  "Cross-validation results with default settings")
    st.caption("Library default settings, run in one sitting on 2026-12-01.")
