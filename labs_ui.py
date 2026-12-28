"""Streamlit pages for HR attrition and fraud detection."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ml
from loader import load_table

DEMO = Path("sample_data/labs")


def _data(key, demo_file):
    file = st.file_uploader("Upload your own CSV (optional)", type=["csv"], key=f"{key}_file")
    if file:
        name, raw = file.name, file.getvalue()
        source = f"Uploaded file: {name}"
    else:
        name, raw = demo_file, (DEMO / demo_file).read_bytes()
        source = ("Demo data: synthetic, made up for this app. "
                  "Its scores say nothing about real companies or banks.")
    df, note = load_table(name, raw)
    if note:
        st.warning(note)
    st.info(f"{source} · {len(df):,} rows × {df.shape[1]} columns")
    return df, (name, len(raw), hash(raw))


def _target(df, preferred, key):
    cols = list(df.columns)
    found = next((i for i, c in enumerate(cols) if str(c).lower() == preferred), len(cols) - 1)
    return st.selectbox("Column to predict", cols, index=found, key=key)


def _trained(key, sig, label, train):
    """Train on click and keep the result until the data or target changes."""
    if st.button(label, type="primary", key=f"{key}_run"):
        with st.spinner("Training..."):
            st.session_state[key] = (sig, train())
    saved = st.session_state.get(key)
    return saved[1] if saved and saved[0] == sig else None


def _confusion(m, negative, positive):
    fig = px.imshow([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], text_auto=True,
                    x=[f"Predicted {negative}", f"Predicted {positive}"],
                    y=[f"Actual {negative}", f"Actual {positive}"],
                    color_continuous_scale=["#19283d", "#4da6ff"], title="Confusion matrix (test rows)")
    fig.update_layout(coloraxis_showscale=False)
    return fig


def _roc(curves):
    fig = go.Figure()
    for name, r in curves:
        fig.add_scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{name} (AUC {r['auc']:.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                    line=dict(dash="dash", color="#64748b"))
    fig.update_layout(title="ROC curve", xaxis_title="False positive rate",
                      yaxis_title="True positive rate",
                      legend=dict(orientation="h", y=-0.25))
    return fig


def _scores(m, auc, pr_auc, positive):
    cols = st.columns(5)
    cols[0].metric(f"{positive} caught (recall)", f"{m['recall']:.0%}")
    cols[1].metric("Alerts that are right (precision)", f"{m['precision']:.0%}")
    cols[2].metric("Accuracy", f"{m['accuracy']:.1%}")
    cols[3].metric("ROC-AUC", f"{auc:.3f}")
    cols[4].metric("PR-AUC", f"{pr_auc:.3f}")
    st.caption(f"Always predicting the more common outcome would already score "
               f"{m['baseline']:.1%} accuracy, so read recall and precision first.")


def _stability(key, sig, run):
    with st.expander("How stable are these scores? (5-fold cross-validation)"):
        st.caption("Trains five times, testing on a different fifth of the data each time, "
                   "at a threshold of 0.50. A wide gap between lowest and highest means one "
                   "split cannot be trusted on its own.")
        table = _trained(key, sig, "Run cross-validation", run)
        if table is not None:
            st.dataframe((table * 100).round(1).rename(columns=lambda c: f"{c} %"))
            st.caption("ROC-AUC is shown on the same 0-100 scale.")


def attrition_page():
    st.subheader("👥 HR attrition")
    st.caption("Random Forest that estimates who is likely to leave. Works with the IBM HR "
               "Analytics CSV or any table with a Yes/No attrition column.")
    df, sig = _data("hr", "hr_demo_synthetic.csv")
    target = _target(df, "attrition", "hr_target")
    y = ml.binary_target(df[target])

    a, b, c = st.columns(3)
    a.metric("Employees", f"{len(df):,}")
    b.metric("Left", f"{int(y.sum()):,}")
    c.metric("Attrition rate", f"{y.mean():.1%}")

    groups = [col for col in df.columns if col != target and 1 < df[col].nunique() <= 15]
    if "Age" in df and pd.api.types.is_numeric_dtype(df["Age"]):
        groups.append("Age group")
    if groups:
        by = st.selectbox("Attrition rate by", groups,
                          index=groups.index("Department") if "Department" in groups else 0)
        values = (pd.cut(df["Age"], [0, 25, 35, 45, 200], labels=["25 or under", "26-35", "36-45", "46+"])
                  if by == "Age group" else df[by])
        rate = y.groupby(values, observed=True).mean().rename("rate").reset_index()
        rate.columns = ["group", "rate"]
        fig = px.bar(rate, x="group", y="rate", labels={"group": by, "rate": "Attrition rate"})
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig)

    result = _trained("hr_model", (sig, target), "Train Random Forest",
                      lambda: ml.train_attrition(df, target))
    _stability("hr_cv", (sig, target), lambda: ml.cross_validate_attrition(df, target))
    if result is None:
        return
    cut = st.slider("Flag an employee when the risk score is at least", 0.05, 0.95, 0.50, 0.05,
                    help="Lower catches more leavers but raises more false alarms.")
    m = ml.evaluate(result["y"], result["prob"], cut)
    _scores(m, result["auc"], result["pr_auc"], "Leavers")
    left, right = st.columns(2)
    left.plotly_chart(_confusion(m, "stay", "leave"))
    right.plotly_chart(_roc([("Random Forest", result)]))

    top = result["importance"].head(8).rename("importance").reset_index()
    top.columns = ["feature", "importance"]
    fig = px.bar(top, x="importance", y="feature", orientation="h",
                 title="What the model relies on most")
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig)
    st.caption("Importance shows what the model used, not what causes people to leave. "
               "It also tends to favour columns with many distinct values.")

    st.markdown("**Highest risk scores among the test employees**")
    ranked = df.loc[result["index"]].drop(columns=[target])
    ranked.insert(0, "risk_score", result["prob"].round(2))
    st.dataframe(ranked.sort_values("risk_score", ascending=False).head(15), hide_index=True)
    st.caption("A learning demo. A score is not a fact about a person and should not "
               "drive decisions about individual employees on its own.")


def fraud_page():
    st.subheader("🛡️ Fraud detection")
    st.caption("Logistic Regression with SMOTE on the training rows only. Works with the Kaggle "
               "creditcard.csv (Class column) or any numeric table with a 0/1 label.")
    df, sig = _data("fraud", "fraud_demo_synthetic.csv")
    target = _target(df, "class", "fraud_target")
    y = ml.binary_target(df[target])

    a, b, c = st.columns(3)
    a.metric("Transactions", f"{len(df):,}")
    b.metric("Fraud cases", f"{int(y.sum()):,}")
    c.metric("Fraud rate", f"{y.mean():.2%}")

    result = _trained("fraud_model", (sig, target), "Train fraud model",
                      lambda: ml.train_fraud(df, target))
    _stability("fraud_cv", (sig, target), lambda: ml.cross_validate_fraud(df, target))
    if result is None:
        return
    balance = pd.DataFrame({
        "stage": ["Before SMOTE"] * 2 + ["After SMOTE"] * 2,
        "class": ["Legitimate", "Fraud"] * 2,
        "rows": [*result["before"], *result["after"]]})
    st.plotly_chart(px.bar(balance, x="stage", y="rows", color="class", barmode="group",
                           title="Training rows by class"))
    cut = st.slider("Flag a transaction when the score is at least", 0.05, 0.99, 0.50, 0.01)
    model = result["smote"]
    m = ml.evaluate(result["y"], model["prob"], cut)
    _scores(m, model["auc"], model["pr_auc"], "Fraud")
    left, right = st.columns(2)
    left.plotly_chart(_confusion(m, "legit", "fraud"))
    right.plotly_chart(_roc([("With SMOTE", model), ("Without SMOTE", result["plain"])]))

    rows = []
    for name, key in (("With SMOTE", "smote"), ("Without SMOTE", "plain")):
        s = ml.evaluate(result["y"], result[key]["prob"], cut)
        rows.append({"Model": name, "Recall %": round(s["recall"] * 100, 1),
                     "Precision %": round(s["precision"] * 100, 1),
                     "Frauds missed": s["fn"], "False alarms": s["fp"]})
    st.markdown("**Did SMOTE help? Same test rows, same threshold**")
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("SMOTE usually raises recall at the cost of more false alarms. Moving the "
               "threshold without SMOTE can give a similar trade-off.")
