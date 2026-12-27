import streamlit as st

# Colours from the original presentation. Light mode uses deeper shades of the
# same four so text stays readable on white.
DARK = """
--bg:#060c18; --surf:#0c1525; --surf2:#0f1c2e; --line:#1e3050; --tx:#d8e8f8; --mu:#8aa6c4;
--red:#ff4d6d; --blue:#4da6ff; --green:#00e5a0; --yellow:#ffb347;
"""
LIGHT = """
--bg:#f7f9fd; --surf:#ffffff; --surf2:#eef2f9; --line:#cfd9e8; --tx:#14213a; --mu:#52637d;
--red:#d61f47; --blue:#1668c7; --green:#00805a; --yellow:#a86200;
"""

CSS = """
<style>
:root { __VARS__ }
.block-container { padding-top: 4.5rem; max-width: 1300px; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse at 8% 0%, color-mix(in srgb, var(--green) 9%, transparent), transparent 40%),
        radial-gradient(ellipse at 92% 4%, color-mix(in srgb, var(--blue) 10%, transparent), transparent 42%),
        radial-gradient(ellipse at 85% 95%, color-mix(in srgb, var(--red) 8%, transparent), transparent 40%),
        radial-gradient(ellipse at 10% 95%, color-mix(in srgb, var(--yellow) 7%, transparent), transparent 40%),
        var(--bg);
}

/* logo and headings */
.logo {
    font-weight: 900 !important; letter-spacing: -1.5px; line-height: 1.05;
    -webkit-text-stroke: 1px currentColor; animation: hues 8s linear infinite;
}
.hero { padding: 0 0 14px 0; }
.hero .logo { font-size: 3.6rem; }
.side-logo .logo { font-size: 2rem; }
.hero p { opacity: .8; margin: 6px 0 0 0; font-size: 1.05rem; }
.byline { margin-top: 8px; font-size: .95rem; color: var(--mu); }
.byline b { color: var(--tx); }
.stripe {
    height: 4px; width: 180px; border-radius: 4px; margin-top: 10px;
    background: linear-gradient(90deg, var(--red), var(--blue), var(--green), var(--yellow));
}
[data-testid="stHeading"] :is(h1, h2, h3), .stMarkdown :is(h2, h3, h4), .card h4 {
    animation: hues 12s linear infinite; font-weight: 800;
}

/* cards and metrics, one of the four colours per column */
[data-testid="stColumn"]:nth-of-type(4n+1) { --accent: var(--red); }
[data-testid="stColumn"]:nth-of-type(4n+2) { --accent: var(--blue); }
[data-testid="stColumn"]:nth-of-type(4n+3) { --accent: var(--green); }
[data-testid="stColumn"]:nth-of-type(4n+4) { --accent: var(--yellow); }
[data-testid="stMetric"], .card {
    background: var(--surf); border: 1px solid var(--line);
    border-top: 3px solid var(--accent, var(--blue)); border-radius: 14px; padding: 16px 18px;
    transition: transform .25s ease, box-shadow .25s ease;
    animation: rise .55s ease both;
}
.card { height: 100%; }
.card p { margin: 0; opacity: .85; font-size: .95rem; }
.card h4 { margin: 0 0 6px 0; }
.card:hover, [data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    box-shadow: 0 10px 28px color-mix(in srgb, var(--accent, var(--blue)) 22%, transparent);
}

.stTabs [data-baseweb="tab"] { font-size: 1rem; padding: 10px 18px; }
[data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, var(--red), var(--blue), var(--green), var(--yellow)) !important;
}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    border-radius: 10px; transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px color-mix(in srgb, var(--blue) 30%, transparent);
}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { animation: rise .65s ease both; }
[data-baseweb="tab-panel"] { animation: fade .45s ease both; }

@keyframes hues {
    0%, 100% { color: var(--red); } 25% { color: var(--blue); }
    50% { color: var(--green); } 75% { color: var(--yellow); }
}
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes fade { from { opacity: 0; } to { opacity: 1; } }
/* reduced motion: stop movement, keep the gentle colour change */
@media (prefers-reduced-motion: reduce) {
    [data-testid="stMetric"], .card, [data-testid="stPlotlyChart"], [data-testid="stDataFrame"],
    [data-baseweb="tab-panel"] { animation: none !important; }
    .card h4 { animation: hues 12s linear infinite !important; }
    .stButton > button:hover, .card:hover, [data-testid="stMetric"]:hover { transform: none; }
}
__LIGHT_RULES__
</style>
"""

# Streamlit's own widgets are built for the dark theme, so light mode repaints them.
LIGHT_RULES = """
[data-testid="stApp"] { background: var(--bg); color: var(--tx); }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div { background: var(--surf2); }
[data-testid="stApp"] :is(p, li, label, summary, h1, h2, h3, h4, h5, h6),
[data-testid="stMetricValue"], [data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"] { color: var(--tx); }
[data-testid="stAlertContainer"] p { color: var(--tx); }
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div,
[data-testid="stFileUploaderDropzone"], [data-testid="stNumberInput"] button,
[data-baseweb="popover"] :is(div, ul, li), [data-baseweb="calendar"],
[data-testid="stExpander"] details {
    background-color: var(--surf) !important; color: var(--tx) !important;
}
[data-testid="stApp"] input, [data-baseweb="select"] *, [data-baseweb="popover"] *,
[data-testid="stFileUploader"] * { color: var(--tx) !important; -webkit-text-fill-color: var(--tx); }
[data-baseweb="input"], [data-baseweb="select"] > div, [data-testid="stFileUploaderDropzone"],
[data-testid="stExpander"] details, [data-testid="stForm"] { border-color: var(--line) !important; }
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {
    background: var(--surf) !important; color: var(--tx) !important; border-color: var(--line) !important;
}
[data-testid="stBaseButton-secondary"] p, [data-testid="stBaseButton-secondaryFormSubmit"] p { color: var(--tx); }
[data-testid="stCode"] pre, [data-testid="stCode"] code { background: var(--surf2) !important; color: var(--tx); }
[data-testid="stCode"] code span { color: var(--tx) !important; }
/* tables are painted on a canvas that CSS cannot recolour, so flip them */
[data-testid="stDataFrame"] > div { filter: invert(.93) hue-rotate(180deg); }
[data-testid="stAlertContainer"] {
    background: color-mix(in srgb, var(--blue) 10%, var(--surf)) !important;
}
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"],
[data-testid="stMultiSelect"] [data-baseweb="select"] > div, [data-testid="stTextInputRootElement"],
[data-testid="stTextInput"] input, [data-testid="stNumberInputContainer"], [data-testid="stNumberInput"] input,
[data-testid="stDateInput"] [role="group"], [data-testid="stSelectbox"] input {
    background-color: var(--surf) !important; color: var(--tx) !important;
}
[data-testid="stSelectbox"] [role="group"], [data-testid="stTextInputRootElement"],
[data-testid="stDateInput"] [role="group"] { border: 1px solid var(--line) !important; }
[data-testid="stBaseButton-primary"] p { color: #fff !important; }
[data-testid="stSelectbox"] svg, [data-testid="stTextInput"] svg { color: var(--tx) !important; opacity: .8; }
[data-testid="stExpander"] summary { background: var(--surf2) !important; }
[role="listbox"], [role="listbox"] *, [role="dialog"], [role="dialog"] *, [role="grid"] {
    background-color: var(--surf) !important; color: var(--tx) !important;
}
[data-testid="stRadioOption"]:not([data-selected="true"]) div:has(> div:empty),
[data-testid="stCheckbox"] label:not([data-selected="true"]) > div:not([data-testid="stMarkdownContainer"]):not([data-testid="stWidgetLabel"]) {
    background-color: var(--line) !important;
}
.js-plotly-plot .main-svg { background: transparent !important; }
.js-plotly-plot .bg { fill: transparent !important; }
.js-plotly-plot :is(.xtick, .ytick, .legend, .g-gtitle, .g-xtitle, .g-ytitle, .annotation, .slicetext) text,
.js-plotly-plot .gtitle { fill: var(--tx) !important; }
.js-plotly-plot .gridlayer path { stroke: var(--line) !important; }
"""


def apply_style():
    light = st.session_state.get("light_mode", False)
    css = (CSS.replace("__VARS__", LIGHT if light else DARK)
              .replace("__LIGHT_RULES__", LIGHT_RULES if light else ""))
    st.markdown(css, unsafe_allow_html=True)


def theme_switch():
    with st.container(horizontal=True, horizontal_alignment="right",
                      vertical_alignment="center"):
        st.markdown("🌙 Dark mode", width="content")
        st.toggle("☀️ Light mode", key="light_mode", width="content")


def side_logo():
    st.markdown('<div class="side-logo"><div class="logo">InsightIQ</div></div>',
                unsafe_allow_html=True)


def hero():
    st.markdown(
        '<div class="hero"><div class="logo">InsightIQ</div>'
        "<p>Upload your data, explore it, forecast it and ask it questions "
        "in plain English.</p>"
        '<div class="byline">Built by <b>Abhishek R A</b>, MBA in Artificial '
        "Intelligence &amp; Data Science</div>"
        '<div class="stripe"></div></div>', unsafe_allow_html=True)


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
