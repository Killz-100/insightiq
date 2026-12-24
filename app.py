from pathlib import Path

import pandas as pd
import streamlit as st

from ai import ask_section, get_api_key
from dashboard import dashboard_section
from evaluate import evaluate_section
from forecast import forecast_section
from mapping import choose_columns, standardize
from quality import quality_section
from report import report_section
from style import apply_style, hero, welcome

st.set_page_config(page_title="InsightIQ", page_icon="📊", layout="wide")
apply_style()

SAMPLE = Path("sample_data/sales_sample.csv")

df = None
with st.sidebar:
    st.markdown("### 📊 InsightIQ")
    st.caption("AI-powered business intelligence")
    st.divider()
    st.selectbox("AI provider for your key", ["Gemini", "Groq"], key="provider")
    st.text_input("Your own API key (optional)", type="password", key="user_key",
                  help="Press Enter after pasting. Used only in this browser session.")
    if st.session_state.get("user_key", "").strip():
        st.caption(f"🔑 Using the {st.session_state['provider']} key you pasted")
    elif get_api_key():
        st.caption("🔑 Using the app's built-in key")
    else:
        st.caption("🔑 No key set (suggested questions still work)")
    file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    if SAMPLE.exists() and st.button("Try sample data"):
        st.session_state["use_sample"] = True
    if file:
        if file.name.lower().endswith(".csv"):
            try:
                df = pd.read_csv(file)
            except UnicodeDecodeError:
                file.seek(0)
                df = pd.read_csv(file, encoding="latin-1")
        else:
            excel = pd.ExcelFile(file)
            sheet = st.selectbox("Sheet", excel.sheet_names)
            df = excel.parse(sheet)
    elif st.session_state.get("use_sample"):
        df = pd.read_csv(SAMPLE)
        st.success("Using the 5,000-row sample file")

hero()
if df is None:
    welcome()
    st.stop()

def needs_mapping():
    st.info("Choose a date column and an amount column in the "
            "'Setup & quality' tab.")

tabs = st.tabs(["🧹 Setup & quality", "📊 Dashboard", "📈 Forecast",
                "💬 Ask AI", "📄 Report", "🧪 Accuracy test"])

std = None
mapping = None
with tabs[0]:
    mapping = choose_columns(df)
    if mapping:
        std, unreadable, excluded = standardize(df, mapping)
        notes = []
        if unreadable:
            notes.append(f"{unreadable:,} rows ignored (date or amount unreadable)")
        if excluded:
            notes.append(f"{excluded:,} rows excluded by status")
        if notes:
            st.caption(" · ".join(notes))
        if std.empty:
            st.error("No usable rows with these column choices. "
                     "Try a different date or amount column.")
            std = None
    quality_section(df)

with tabs[1]:
    if std is not None:
        dashboard_section(std, mapping)
    else:
        needs_mapping()
with tabs[2]:
    if std is not None:
        forecast_section(std)
    else:
        needs_mapping()
with tabs[3]:
    ask_section(df, mapping)
with tabs[4]:
    if std is not None:
        report_section(std, mapping)
    else:
        needs_mapping()
with tabs[5]:
    evaluate_section(df, mapping)