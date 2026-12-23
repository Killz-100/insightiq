from pathlib import Path

import pandas as pd
import streamlit as st

from ai import ask_section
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
    st.text_input("Your own Gemini API key (optional)", type="password",
                  key="user_key",
                  help="Used only in this browser session to answer your typed questions.")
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

mapping = choose_columns(df)
std = None
if mapping:
    std, dropped = standardize(df, mapping)
    if dropped:
        st.caption(f"{dropped:,} rows were ignored because their date or amount "
                   "could not be read.")
    if std.empty:
        st.error("No usable rows with these column choices. "
                 "Try a different date or amount column.")
        std = None

def needs_mapping():
    st.info("Choose a date column and an amount column in 'Map your columns' above.")

tabs = st.tabs(["🧹 Data quality", "📊 Dashboard", "📈 Forecast",
                "💬 Ask AI", "📄 Report", "🧪 Accuracy test"])
with tabs[0]:
    quality_section(df)
with tabs[1]:
    dashboard_section(std) if std is not None else needs_mapping()
with tabs[2]:
    forecast_section(std) if std is not None else needs_mapping()
with tabs[3]:
    ask_section(df)
with tabs[4]:
    report_section(std) if std is not None else needs_mapping()
with tabs[5]:
    evaluate_section(df)