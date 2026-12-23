import re

import pandas as pd
import plotly.express as px
import streamlit as st

def _pretty(name):
    text = str(name).replace("_", " ").strip()
    text = re.sub(r"\bid\b", "ID", text, flags=re.I)
    return text[:1].upper() + text[1:]

def dashboard_section(df, m):
    amount = _pretty(m["amount"])
    cat = _pretty(m["category"]) if m["category"] else None
    grp = _pretty(m["group"]) if m["group"] else None
    ident = _pretty(m["id"]) if m["id"] else None
    cur = m["currency"]

    valid = df.copy()
    valid["order_date"] = pd.to_datetime(valid["order_date"])
    first = valid["order_date"].min().date()
    last = valid["order_date"].max().date()

    f1, f2, f3 = st.columns(3)
    dates = f1.date_input("Date range", value=(first, last),
                          min_value=first, max_value=last)
    states, cats = [], []
    if grp:
        states = f2.multiselect(f"{grp} (empty = all)",
                                sorted(valid["customer_state"].unique()))
    if cat:
        cats = f3.multiselect(f"{cat} (empty = all)",
                              sorted(valid["category"].unique()))

    if isinstance(dates, tuple) and len(dates) == 2:
        end = pd.Timestamp(dates[1]) + pd.Timedelta(days=1)
        valid = valid[(valid["order_date"] >= pd.Timestamp(dates[0])) &
                      (valid["order_date"] < end)]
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
    count_label = f"Unique {ident}" if ident else "Rows"
    avg_label = f"Average {amount} per {ident}" if ident else f"Average {amount} per row"
    a, b, c = st.columns(3)
    a.metric(f"Total {amount}", f"{cur}{total:,.0f}")
    b.metric(count_label, f"{count:,}")
    c.metric(avg_label, f"{cur}{total / count:,.2f}")

    labels = {"price": amount, "month": "Month",
              "category": cat or "Category", "customer_state": grp or "Group"}
    monthly = valid.groupby("month", as_index=False)["price"].sum()
    st.plotly_chart(px.line(monthly, x="month", y="price", labels=labels,
                            title=f"Monthly {amount}"))

    left, right = st.columns(2)
    if cat:
        top = valid.groupby("category", as_index=False)["price"].sum().nlargest(10, "price")
        left.plotly_chart(px.bar(top, x="category", y="price", labels=labels,
                                 title=f"Top 10 {cat} by {amount}"))
    if grp:
        by_group = valid.groupby("customer_state", as_index=False)["price"].sum().nlargest(10, "price")
        right.plotly_chart(px.bar(by_group, x="customer_state", y="price",
                                  labels=labels, title=f"Top 10 {grp} by {amount}"))