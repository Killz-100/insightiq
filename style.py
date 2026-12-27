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
.card { animation: rise .6s ease both; transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease; }
.card:hover, [data-testid="stMetric"]:hover {
    transform: translateY(-4px); border-color: #2dd4bf;
    box-shadow: 0 10px 28px rgba(45, 212, 191, .16);
}
[data-testid="stMetric"] { transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease; animation: rise .5s ease both; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { animation: rise .65s ease both; }
[data-baseweb="tab-panel"] { animation: fade .45s ease both; }
.stButton > button, .stDownloadButton > button { transition: transform .2s ease, box-shadow .2s ease; }
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-2px); box-shadow: 0 6px 18px rgba(45, 212, 191, .25);
}
[data-testid="stAppViewContainer"] {
    background: radial-gradient(ellipse at 10% 0%, rgba(45,212,191,.09), transparent 45%),
                radial-gradient(ellipse at 90% 10%, rgba(56,189,248,.08), transparent 45%), #0b1514;
}
.hero h1 { background-size: 200% auto !important; animation: shine 6s ease-in-out infinite alternate; }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }
@keyframes shine { to { background-position: 200% center; } }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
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
    st.info("Upload a file in the sidebar, or click **Load sample dataset** to explore.")