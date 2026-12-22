from ai import ask_section
import pandas as pd
import plotly.express as px
import streamlit as st
from forecast import forecast_section
from report import report_section

st.set_page_config(page_title="InsightIQ", layout="wide")
st.title("InsightIQ")
st.caption("AI-powered business intelligence assistant")

file = st.file_uploader("Upload your data", type=["csv", "xlsx"])

if file:
    if file.name.lower().endswith(".csv"):
        df = pd.read_csv(file)
    else:
        excel = pd.ExcelFile(file)
        sheet = st.selectbox("Choose a sheet", excel.sheet_names)
        df = excel.parse(sheet)

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", len(df.columns))
    col3.metric("Missing values", f"{df.isna().sum().sum():,}")

    st.subheader("Preview")
    st.dataframe(df.head(20))

    # dashboard for the sales file
    needed = {"order_id", "order_date", "order_status", "category", "price"}
    if needed.issubset(df.columns):
        valid = df[~df["order_status"].isin(["canceled", "unavailable"])].copy()
        valid["month"] = pd.to_datetime(valid["order_date"]).dt.strftime("%Y-%m")

        st.subheader("Sales dashboard")
        a, b, c = st.columns(3)
        total = valid["price"].sum()
        count = valid["order_id"].nunique()
        a.metric("Total sales (R$)", f"{total:,.0f}")
        b.metric("Orders", f"{count:,}")
        c.metric("Average order (R$)", f"{total / count:,.2f}")

        monthly = valid.groupby("month", as_index=False)["price"].sum()
        st.plotly_chart(px.line(monthly, x="month", y="price", title="Monthly sales"))

        top = valid.groupby("category", as_index=False)["price"].sum().nlargest(10, "price")
        st.plotly_chart(px.bar(top, x="category", y="price", title="Top 10 categories"))
    if file: forecast_section(df)
    if file: report_section(df)
    if file: ask_section(df)