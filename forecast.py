import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

def forecast_section(df):
    needed = {"order_date", "order_status", "price"}
    if not needed.issubset(df.columns):
        return
    valid = df[~df["order_status"].isin(["canceled", "unavailable"])].copy()
    valid["month"] = pd.to_datetime(valid["order_date"]).dt.to_period("M")
    monthly = valid.groupby("month")["price"].sum()
    # drop months with very little data (usually partial months at the edges)
    monthly = monthly[monthly >= 0.2 * monthly.median()]

    st.subheader("Sales forecast")
    if len(monthly) < 6:
        st.info("Not enough monthly data to forecast.")
        return

    x = np.arange(len(monthly)).reshape(-1, 1)
    model = LinearRegression().fit(x, monthly.values)
    future_x = np.arange(len(monthly), len(monthly) + 3).reshape(-1, 1)
    predicted = model.predict(future_x)
    future_months = [monthly.index[-1] + i for i in range(1, 4)]

    fig = go.Figure()
    fig.add_scatter(x=monthly.index.astype(str), y=monthly.values,
                    name="Actual", mode="lines+markers")
    fig.add_scatter(x=[str(m) for m in future_months], y=predicted,
                    name="Forecast", mode="lines+markers", line=dict(dash="dash"))
    fig.update_layout(title="Monthly sales: actual and next 3 months")
    st.plotly_chart(fig)

    st.metric("Trend fit (R²)", f"{model.score(x, monthly.values):.2f}")
    st.caption("A simple straight-line trend. It ignores seasonality "
               "(like holiday peaks), so treat it as a rough guide.")