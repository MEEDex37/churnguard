# ChurnGuard Streamlit app. Run from the project folder:
#   .venv\Scripts\python.exe -m streamlit run app\app.py
import io
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# the saved model uses churnguard.clean, so churnguard.py has to be importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import churnguard as cg  # noqa: E402

st.set_page_config(page_title="ChurnGuard", page_icon=":material/person_remove:", layout="wide")


# final model (tuned XGBoost) and the starting values for the form
@st.cache_resource
def load_bundle():
    return (joblib.load(ROOT / "models" / "xgboost_tuned.joblib"),
            joblib.load(ROOT / "models" / "form_defaults.joblib"))


bundle, form = load_bundle()
cut = bundle["cutoff"]

# the form's 53 fields split into groups
GROUPS = {
    "Billing and plan": ["MonthlyRevenue", "TotalRecurringCharge", "OverageMinutes", "PercChangeRevenues",
                         "AdjustmentsToCreditRating"],
    "Usage": ["MonthlyMinutes", "PercChangeMinutes", "RoamingCalls", "DirectorAssistedCalls", "ReceivedCalls",
              "OutboundCalls", "InboundCalls", "PeakCallsInOut", "OffPeakCallsInOut", "ThreewayCalls",
              "CallForwardingCalls", "CallWaitingCalls"],
    "Call quality and care": ["DroppedCalls", "BlockedCalls", "UnansweredCalls", "DroppedBlockedCalls",
                              "CustomerCareCalls"],
    "Account": ["MonthsInService", "UniqueSubs", "ActiveSubs", "ServiceArea", "ReferralsMadeBySubscriber",
                "CreditRating"],
    "Phone": ["CurrentEquipmentDays", "Handsets", "HandsetModels", "HandsetPrice", "HandsetRefurbished",
              "HandsetWebCapable", "NewCellphoneUser", "NotNewCellphoneUser"],
    "Household and demographics": ["AgeHH1", "AgeHH2", "ChildrenInHH", "IncomeGroup", "Homeownership",
                                   "MaritalStatus", "Occupation", "PrizmCode", "TruckOwner", "RVOwner",
                                   "OwnsMotorcycle", "OwnsComputer", "HasCreditCard", "NonUSTravel",
                                   "BuysViaMailOrder", "RespondsToMailOffers", "OptOutMailings"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(form["fields"]), "every form field must be in exactly one group"

RISK_COLOR = {"Low": "green", "Medium": "orange", "High": "red"}
RAISES, LOWERS = "▲ raises risk", "▼ lowers risk"


# returns (missing columns, scored table, raw table)
@st.cache_data(max_entries=3)
def score_csv(data):
    df = pd.read_csv(io.BytesIO(data))
    missing = [f for f in form["fields"] if f not in df.columns]
    return missing, None if missing else cg.score(bundle, df), df


@st.cache_data
def load_results():
    r = ROOT / "results"
    return pd.read_csv(r / "test_step3.csv"), pd.read_csv(r / "cv_step3_all_tuned.csv"), pd.read_csv(r / "cv_step3_all.csv")


def _show(x):
    return "missing" if pd.isna(x) else f"{x:g}" if isinstance(x, float) else str(x)


# the k fields that pushed this customer's score the most
def reasons(raw, k=8):
    v = cg.explain(bundle, raw)[0].iloc[0]
    top = v.abs().sort_values(ascending=False).index[:k]
    return pd.DataFrame({"field": top, "value": [_show(raw.iloc[0][f]) for f in top],
                         "effect": np.where(v[top] > 0, RAISES, LOWERS), "shap": v[top].to_numpy()})


# bar chart + table of the reasons
def show_reasons(raw):
    r = reasons(raw)
    chart = alt.Chart(r).mark_bar().encode(
        x=alt.X("shap:Q", title="SHAP value (left lowers risk, right raises it)"),
        y=alt.Y("field:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
        color=alt.Color("effect:N", scale=alt.Scale(domain=[RAISES, LOWERS], range=["#E07A4A", "#4F8FCC"]),
                        legend=None),
        tooltip=["field", "value", "effect", alt.Tooltip("shap:Q", format="+.3f")]).properties(height=28 * len(r))
    st.altair_chart(chart, alt="Bar chart of this customer's strongest reasons: right raises risk, left lowers it")
    effect_colour = r.style.map(lambda e: f"color: {'#F09A6E' if e == RAISES else '#8CBDE8'}", subset=["effect"])
    st.dataframe(effect_colour, hide_index=True, column_config=REASONS, alt="This customer's strongest reasons")
    st.caption("The fields that pushed this customer's score most, compared with the model's average customer "
               "(SHAP values from XGBoost). They show what the model used, not what makes a customer leave.")


def risk_badge(risk):
    return f":{RISK_COLOR[risk]}-badge[{risk}]"


# column names and number formats for the tables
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
FINAL = "XGBoost"


# results table sorted by PR-AUC, with the final model's row highlighted
def compare_table(df, extra, alt_text):
    t = df.assign(model=df["model"].str.removesuffix(" (tuned)")).sort_values("pr_auc", ascending=False)
    if "file_bytes" in t:
        t["file_mb"] = t["file_bytes"] / 1e6
    t = t[["model", *METRICS, *extra]]
    styled = (t.style.apply(lambda row: ["background-color: #17293A" if row["model"] == FINAL else ""] * len(row), axis=1)
              .map(lambda _: "background-color: #171D24", subset=["pr_auc"]))
    st.dataframe(styled, hide_index=True, column_config=COMPARE, alt=alt_text)


def pr_auc_chart(test):
    t = test.assign(model=test["model"].str.removesuffix(" (tuned)"), final=lambda d: d["model"] == FINAL)
    order = t.sort_values("pr_auc", ascending=False)["model"].tolist()
    base = alt.Chart(t).encode(
        x=alt.X("pr_auc:Q", title="Test PR-AUC", scale=alt.Scale(domain=[0, 0.5])),
        y=alt.Y("model:N", sort=order, title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)))
    bars = base.mark_bar().encode(color=alt.Color("final:N", scale=alt.Scale(domain=[True, False],
                                                                             range=["#5BA3D9", "#4A5563"]),
                                                  legend=None))
    labels = base.mark_text(align="left", dx=4, color="#E6EAF0").encode(text=alt.Text("pr_auc:Q", format=".3f"))
    st.altair_chart((bars + labels).properties(height=32 * len(t)), alt="Test PR-AUC per model; tuned XGBoost is highest at 0.450")


# page content, centred and at most 1240 px wide
with st.container(horizontal_alignment="center"), st.container(width=1240):
    st.title("ChurnGuard")
    st.caption(f"{bundle['model']}, trained on the {bundle['trained_on']}. "
               f"Risk: Low below {cut:.3f} (the model's cutoff), Medium from {cut:.3f} to {cg.HIGH}, High from {cg.HIGH}.")
    st.info("The probability is the model's score, not a measured chance: the class weight pushes it up "
            "(about 0.47 on average, while about 29% of customers leave). Use it to rank customers.",
            icon=":material/info:")

    one, many, compare = st.tabs(["One customer", "CSV upload", "Model comparison"])

    # tab 1: form on the left, score and reasons on the right
    with one:
        left, right = st.columns([5, 7], gap="large")
        with left:
            st.caption("Starts from a typical customer (median numbers, most common text). Change any field.")
            with st.form("customer"):
                st.markdown("**Customer details**")
                row = {}
                for group, fields in GROUPS.items():
                    with st.expander(f"{group} · {len(fields)} fields", expanded=group == "Account"):
                        cols = st.columns(2)
                        for i, f in enumerate(fields):
                            v = form["typical"][f]
                            with cols[i % 2]:
                                if f in form["choices"]:
                                    opts = form["choices"][f]
                                    row[f] = st.selectbox(f, opts, index=opts.index(v), key=f"f_{f}")
                                else:
                                    row[f] = st.number_input(f, value=v, key=f"f_{f}")
                go = st.form_submit_button("Score this customer", key="score_one", type="primary", width="stretch")
        with right:
            if go:
                raw = pd.DataFrame([row])[form["fields"]]
                r = cg.score(bundle, raw).iloc[0]
                c1, c2, c3 = st.columns(3)
                c1.metric("Probability", f"{r['probability']:.3f}", border=True)
                c2.metric("Risk", risk_badge(r["risk"]), border=True)
                c3.metric("Priority", f"{r['priority']:.2f}" if r["note"] == "" else "0, revenue unknown", border=True)
                st.subheader("Why this score")
                show_reasons(raw)
            else:
                st.caption("The score, risk level, priority and reasons appear here after you press "
                           "Score this customer.")

    # tab 2: upload a CSV, get the priority list
    with many:
        up = st.file_uploader("Customer CSV with the same columns as cell2cellholdout.csv", type="csv", key="csv")
        missing = scored = raw = None
        if up is None:
            with st.container(border=True):
                st.subheader("No file uploaded yet")
                st.markdown("Upload a customer CSV above. After scoring you will see:\n"
                            "- how many customers are High, Medium and Low risk\n"
                            "- the priority list, highest probability x revenue first, which you can download\n"
                            "- the reasons behind any customer you click")
        else:
            try:
                missing, scored, raw = score_csv(up.getvalue())
            except Exception as e:
                st.error(f"Could not score this file: {e}")
            if missing:
                st.error(f"The file is missing {len(missing)} columns: {', '.join(missing)}")
        if scored is not None:
            n = scored["risk"].value_counts()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Customers", f"{len(scored):,}", border=True)
            for c, level in zip((c2, c3, c4), ("High", "Medium", "Low")):
                c.metric(f":{RISK_COLOR[level]}[●] {level}", f"{n.get(level, 0):,}", border=True)
            st.caption(f"Priority list: highest probability x revenue first. "
                       f"{(scored['note'] != '').sum():,} customers with missing or zero revenue are ranked last. "
                       f"Click a row to see why that customer scores as they do.")
            left, right = st.columns([7, 5], gap="large")
            with left:
                # new key for every upload, otherwise an old row selection carries over to the new file
                event = st.dataframe(scored, hide_index=True, column_config=COLUMNS, alt="Customers ranked by priority",
                                     on_select="rerun", selection_mode="single-row", key=f"ranked_{up.file_id}")
                st.download_button("Download the priority list", scored.to_csv(index=False), "churnguard_priority.csv",
                                   "text/csv", key="download", icon=":material/download:")
            with right, st.container(border=True):
                if event.selection.rows:
                    pos = event.selection.rows[0]
                    i, cid = scored.index[pos], scored["CustomerID"].iloc[pos]
                    who = f"customer {cid}" if pd.notna(cid) else f"row {pos + 1} of the list"
                    st.subheader(f"Why {who} scores {scored.at[i, 'probability']:.3f} ({scored.at[i, 'risk']})")
                    show_reasons(raw.loc[[i]])
                else:
                    st.caption("Click a row in the priority list to see that customer's reasons here.")

    # tab 3: the six models compared
    with compare:
        test, tuned, untuned = load_results()
        st.caption("All six models went through the same pipeline and the same 5 folds. PR-AUC ranks them; recall, "
                   "precision, F1 and accuracy use each model's own cutoff, chosen on the cross-validation predictions.")
        st.subheader("Test PR-AUC per model")
        pr_auc_chart(test)
        st.subheader("Test set (used once)")
        compare_table(test, ["predict_s_test"], "Test set results of the six tuned models")
        st.caption("Each tuned model scored the 10,210 test customers once with its own cutoff. "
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
        st.caption("Library default settings, all run in one sitting.")
