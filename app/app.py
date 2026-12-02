"""ChurnGuard thin app (step 2): score one customer or a whole CSV with the saved XGBoost pipeline.
Run from the repo root:  .venv\\Scripts\\python.exe -m streamlit run app\\app.py
"""
import io
import sys
from pathlib import Path

import joblib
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
    """CSV bytes -> (missing columns, scored table or None)."""
    df = pd.read_csv(io.BytesIO(data))
    missing = [f for f in form["fields"] if f not in df.columns]
    return missing, None if missing else cg.score(bundle, df)


COLUMNS = {
    "probability": st.column_config.NumberColumn("Probability", format="%.3f"),
    "risk": st.column_config.TextColumn("Risk"),
    "MonthlyRevenue": st.column_config.NumberColumn("Monthly revenue", format="%.2f"),
    "priority": st.column_config.NumberColumn("Priority", format="%.2f", help="probability x monthly revenue"),
    "note": st.column_config.TextColumn("Note"),
}

st.title("ChurnGuard")
st.caption(f"{bundle['model']}, trained on the {bundle['trained_on']}. "
           f"Risk: Low below {cut:.3f} (the model's cutoff), Medium from {cut:.3f} to {cg.HIGH}, High from {cg.HIGH}.")
st.caption("The probability is the model's score, not a measured chance: the class weight pushes it up "
           "(about 0.47 on average, while about 29% of customers leave). Use it to rank customers.")

one, many = st.tabs(["One customer", "CSV upload"])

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
        r = cg.score(bundle, pd.DataFrame([row])).iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Probability", f"{r['probability']:.3f}")
        c2.metric("Risk", r["risk"])
        c3.metric("Priority", f"{r['priority']:.2f}" if r["note"] == "" else "0, revenue unknown")

with many:
    up = st.file_uploader("Customer CSV with the same columns as cell2cellholdout.csv", type="csv", key="csv")
    if up is not None:
        try:
            missing, scored = score_csv(up.getvalue())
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
                   f"{(scored['note'] != '').sum():,} customers with missing or zero revenue are ranked last.")
        st.dataframe(scored, hide_index=True, column_config=COLUMNS, alt="Customers ranked by priority")
        st.download_button("Download the priority list", scored.to_csv(index=False), "churnguard_priority.csv",
                           "text/csv", key="download", icon=":material/download:")
