import pandas as pd
import plotly.express as px
import streamlit as st

def dashboard_section(df):
    needed = {"order_id", "order_date", "order_status",
              "category", "price", "customer_state"}
    if not needed.issubset(df.columns):
        st.info("The dashboard works with the prepared sales file (sales.csv).")
        return

    valid = df[~df["order_status"].isin(["canceled", "unavailable"])].copy()
    valid["order_date"] = pd.to_datetime(valid["order_date"])

    first = valid["order_date"].min().date()
    last = valid["order_date"].max().date()
    f1, f2, f3 = st.columns(3)
    dates = f1.date_input("Date range", value=(first, last),
                          min_value=first, max_value=last)
    states = f2.multiselect("State (empty = all)",
                            sorted(valid["customer_state"].unique()))
    cats = f3.multiselect("Category (empty = all)",
                          sorted(valid["category"].unique()))

    if isinstance(dates, tuple) and len(dates) == 2:
        valid = valid[(valid["order_date"] >= pd.Timestamp(dates[0])) &
                      (valid["order_date"] <= pd.Timestamp(dates[1]))]
    if states:
        valid = valid[valid["customer_state"].isin(states)]
    if cats:
        valid = valid[valid["category"].isin(cats)]

    if valid.empty:
        st.warning("No data matches these filters.")
        return

    valid["month"] = valid["order_date"].dt.strftime("%Y-%m")
    total = valid["price"].sum()
    count = valid["order_id"].nunique()
    a, b, c = st.columns(3)
    a.metric("Total sales (R$)", f"{total:,.0f}")
    b.metric("Orders", f"{count:,}")
    c.metric("Average order (R$)", f"{total / count:,.2f}")

    monthly = valid.groupby("month", as_index=False)["price"].sum()
    st.plotly_chart(px.line(monthly, x="month", y="price", title="Monthly sales"))

    left, right = st.columns(2)
    top = valid.groupby("category", as_index=False)["price"].sum().nlargest(10, "price")
    left.plotly_chart(px.bar(top, x="category", y="price", title="Top 10 categories"))
    by_state = valid.groupby("customer_state", as_index=False)["price"].sum().nlargest(10, "price")
    right.plotly_chart(px.bar(by_state, x="customer_state", y="price",
                              title="Top 10 states"))