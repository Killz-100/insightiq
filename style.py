import streamlit as st

CSS = """
<style>
.block-container { padding-top: 2rem; max-width: 1300px; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #11302e, #0c1f1e);
    border: 1px solid #1f5450;
    border-radius: 14px;
    padding: 16px 18px;
}
[data-testid="stMetricLabel"] { opacity: .8; }
.stTabs [data-baseweb="tab"] { font-size: 1rem; padding: 10px 18px; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; }
.hero { padding: 6px 0 18px 0; }
.hero h1 {
    font-size: 2.6rem; margin: 0;
    background: linear-gradient(90deg, #2dd4bf, #38bdf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { opacity: .75; margin: 4px 0 0 0; font-size: 1.05rem; }
.card {
    background: #11302e; border: 1px solid #1f5450;
    border-radius: 14px; padding: 18px; height: 100%;
}
.card h4 { margin: 0 0 6px 0; color: #2dd4bf; }
.card p { margin: 0; opacity: .8; font-size: .95rem; }
</style>
"""

def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)

def hero():
    st.markdown(
        '<div class="hero"><h1>InsightIQ</h1>'
        "<p>Upload your data, explore it, forecast it and ask it questions "
        "in plain English.</p></div>", unsafe_allow_html=True)

def welcome():
    cards = [
        ("🧹 Check your data", "Spot duplicates, missing values and text-stored dates in seconds."),
        ("📈 Explore and forecast", "Filter a live dashboard and see where sales are heading."),
        ("💬 Ask in plain English", "AI writes the SQL, shows the result and explains it."),
    ]
    for col, (title, text) in zip(st.columns(3), cards):
        col.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.info("Upload a file in the sidebar, or click **Try sample data** to explore.")