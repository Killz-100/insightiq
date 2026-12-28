from pathlib import Path

import streamlit as st

from ai import ask_section, get_api_key
from analytics_ui import analytics_section
from checks import checks_section
from dashboard import dashboard_section
from evaluate import evaluate_section
from forecast import forecast_section
from labs_ui import attrition_page, fraud_page
from loader import excel_sheets, load_table
from mapping import choose_columns, standardize
from quality import quality_section
from report import report_section
from style import apply_style, hero, side_logo, theme_switch, welcome

st.set_page_config(page_title="InsightIQ", page_icon="📊", layout="wide")
apply_style()

SAMPLE_DIR = Path("sample_data")
SAMPLE_FILES = (sorted(p for p in SAMPLE_DIR.iterdir()
                       if p.suffix.lower() in (".csv", ".xlsx", ".xls"))
                if SAMPLE_DIR.exists() else [])

def safe(section, *args):
    """Run one tab so an error in it never takes the whole app down."""
    try:
        section(*args)
    except Exception as error:
        st.error(f"This section could not run on your data: {error}")

df = None
load_note = ""
source = ""
with st.sidebar:
    side_logo()
    st.caption("AI-powered business intelligence")
    workspace = st.radio("Workspace", ["📊 Sales intelligence", "👥 HR attrition",
                                       "🛡️ Fraud detection"], key="workspace")
    st.divider()
    if "Sales" not in workspace:
        st.caption("The controls below are for Sales intelligence only.")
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

    sample = None
    if SAMPLE_FILES:
        names = [p.name for p in SAMPLE_FILES]
        picked = st.selectbox("Or try a sample dataset", names, key="sample_name")
        sample = SAMPLE_DIR / picked
        if st.button("Load sample dataset"):
            st.session_state["use_sample"] = True

    name = data = origin = None
    if file:
        name, data, origin = file.name, file.getvalue(), "Uploaded file"
    elif sample is not None and st.session_state.get("use_sample"):
        name, data, origin = sample.name, sample.read_bytes(), "Sample dataset"

    sheet = None
    try:
        if name:
            if not name.lower().endswith(".csv"):
                sheet = st.selectbox("Sheet", excel_sheets(data))
            df, load_note = load_table(name, data, sheet)
            if df.empty:
                raise ValueError("the file has no data rows")
            kind = "CSV" if name.lower().endswith(".csv") else "Excel"
            sheet_part = f" · sheet **{sheet}**" if sheet else ""
            source = (f"📂 **{origin}:** `{name}` · {kind}{sheet_part} · "
                      f"{len(df):,} rows × {df.shape[1]} columns")
    except Exception as error:
        df = None
        st.error(f"Could not read this file ({error}). Check that it is a valid "
                 "CSV or Excel file with a header row.")
    if load_note:
        st.warning(load_note)

theme_switch()
hero()
if workspace != "📊 Sales intelligence":
    safe(attrition_page if "HR" in workspace else fraud_page)
    st.stop()
if df is None:
    welcome()
    st.stop()
st.info(source)

def needs_mapping():
    st.info("Choose a date column and an amount column in the "
            "'Setup & quality' tab.")

tabs = st.tabs(["🧹 Setup & quality", "📊 Dashboard", "📈 Forecast",
                "🔬 Business analytics", "💬 Ask AI", "📄 Report",
                "🧪 Accuracy test"])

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
    if std is not None:
        safe(checks_section, len(df), std, unreadable, excluded, mapping["currency"])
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
    if std is not None:
        safe(analytics_section, df, mapping)
    else:
        needs_mapping()
with tabs[4]:
    safe(ask_section, df, mapping)
with tabs[5]:
    if std is not None:
        safe(report_section, std, mapping)
    else:
        needs_mapping()
with tabs[6]:
    safe(evaluate_section, df, mapping)
