from pathlib import Path

import pandas as pd
import streamlit as st

from ai import ask_section, get_api_key
from dashboard import dashboard_section
from evaluate import evaluate_section
from forecast import forecast_section
from loader import excel_sheets, load_table
from mapping import choose_columns, standardize
from quality import quality_section
from report import report_section
from style import apply_style, hero, welcome

st.set_page_config(page_title="InsightIQ", page_icon="📊", layout="wide")
apply_style()

SAMPLE = Path("sample_data/sales_sample.csv")

def safe(section, *args):
    """Run one tab so an error in it never takes the whole app down."""
    try:
        section(*args)
    except Exception as error:
        st.error(f"This section could not run on your data: {error}")

df = None
load_note = ""
with st.sidebar:
    st.markdown("### 📊 InsightIQ")
    st.caption("AI-powered business intelligence")
    st.divider()
    st.info("Public demo: please don't upload confidential data. "
            "InsightIQ does not save uploaded files.")
    st.selectbox("AI provider for your key", ["Gemini", "Groq"], key="provider")
    st.text_input("Your own API key (optional)", type="password", key="user_key",
                  help="Press Enter after pasting. Used only in this browser session.")
    if st.session_state.get("user_key", "").strip():
        st.caption(f"🔑 Using the {st.session_state['provider']} key you pasted")
    elif get_api_key():
        st.caption("🔑 Using the app's built-in key (limited)")
    else:
        st.caption("🔑 No key set (suggested questions still work)")
    file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    if SAMPLE.exists() and st.button("Try sample data"):
        st.session_state["use_sample"] = True
    try:
        if file:
            data = file.getvalue()
            sheet = None
            if not file.name.lower().endswith(".csv"):
                sheet = st.selectbox("Sheet", excel_sheets(data))
            df, load_note = load_table(file.name, data, sheet)
            if df.empty:
                raise ValueError("the file has no data rows")
        elif st.session_state.get("use_sample"):
            df = pd.read_csv(SAMPLE)
            st.success("Using the 5,000-row sample file")
    except Exception as error:
        df = None
        st.error(f"Could not read this file ({error}). Check that it is a valid "
                 "CSV or Excel file with a header row.")
    if load_note:
        st.warning(load_note)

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
    try:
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
    except Exception as error:
        mapping, std = None, None
        st.error(f"Could not prepare this data: {error}")
    safe(quality_section, df)

with tabs[1]:
    if std is not None:
        safe(dashboard_section, std, mapping)
    else:
        needs_mapping()
with tabs[2]:
    if std is not None:
        safe(forecast_section, std)
    else:
        needs_mapping()
with tabs[3]:
    safe(ask_section, df, mapping)
with tabs[4]:
    if std is not None:
        safe(report_section, std, mapping)
    else:
        needs_mapping()
with tabs[5]:
    safe(evaluate_section, df, mapping)