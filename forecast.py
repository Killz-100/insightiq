import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError:
    ExponentialSmoothing = None

HOLDOUT = 6   # months kept aside to test the models
HORIZON = 3   # months to forecast

def _monthly_series(df):
    data = df.copy()
    data["month"] = pd.to_datetime(data["order_date"]).dt.to_period("M")
    monthly = data.groupby("month")["price"].sum()
    # trim partial months at the start and end of the data
    floor = 0.2 * monthly.median()
    values = monthly.values
    start, end = 0, len(monthly)
    while start < end and values[start] < floor:
        start += 1
    while end > start and values[end - 1] < floor:
        end -= 1
    monthly = monthly.iloc[start:end]
    if monthly.empty:
        return monthly
    full = pd.period_range(monthly.index[0], monthly.index[-1], freq="M")
    return monthly.reindex(full).interpolate()

def _features(index, start_t, seasonal):
    t = np.arange(start_t, start_t + len(index)).reshape(-1, 1).astype(float)
    if not seasonal:
        return t
    months = np.array([p.month for p in index])
    dummies = np.column_stack([(months == m).astype(float) for m in range(2, 13)])
    return np.hstack([t, dummies])

def _regression(seasonal, window=None):
    def run(train, future):
        data = train.iloc[-window:] if window else train
        offset = len(train) - len(data)
        model = LinearRegression().fit(
            _features(data.index, offset, seasonal), data.values)
        return model.predict(_features(future, len(train), seasonal))
    return run

def _naive(train, future):
    return np.repeat(train.values[-1], len(future))

def _recent_mean(train, future):
    return np.repeat(train.values[-3:].mean(), len(future))

def _seasonal_naive(train, future):
    last_year = train.values[-12:]
    return np.array([last_year[i % 12] for i in range(len(future))])

def _damped_trend(train, future):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            train.values.astype(float), trend="add", damped_trend=True,
            initialization_method="estimated").fit()
        return fit.forecast(len(future))

def _holt_winters(train, future):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            train.values.astype(float), trend="add", damped_trend=True,
            seasonal="add", seasonal_periods=12,
            initialization_method="estimated").fit()
        return fit.forecast(len(future))

def _models(n):
    models = {
        "Naive (last month)": _naive,
        "Average of last 3 months": _recent_mean,
        "Linear trend (all months)": _regression(False),
        "Linear trend (last 12 months)": _regression(False, 12),
    }
    if ExponentialSmoothing is not None:
        models["Damped trend"] = _damped_trend
    if n >= HOLDOUT + 24:   # seasonal models need two full years to train
        models["Trend + month effects"] = _regression(True)
        models["Seasonal naive (same month last year)"] = _seasonal_naive
        if ExponentialSmoothing is not None:
            models["Holt-Winters (damped trend + seasonality)"] = _holt_winters
    return models

def _score(actual, pred):
    mae = float(np.mean(np.abs(actual - pred)))
    nonzero = actual != 0
    mape = float(np.mean(np.abs(actual[nonzero] - pred[nonzero])
                         / np.abs(actual[nonzero])) * 100)
    return mae, mape

def error_band(monthly, run, origins=12, min_train=12):
    """Typical size of past errors for 1, 2, ... months ahead.

    The chosen model is re-run from several earlier points, each time seeing
    only the months before that point. Returns the 80th percentile absolute
    error per step, or None when there is too little history.
    """
    errors = [[] for _ in range(HORIZON)]
    for end in range(max(min_train, len(monthly) - origins), len(monthly)):
        train, actual = monthly.iloc[:end], monthly.iloc[end:end + HORIZON]
        future = pd.period_range(train.index[-1] + 1, periods=HORIZON, freq="M")
        try:
            pred = np.maximum(run(train, future), 0)
        except Exception:
            continue
        for step, value in enumerate(actual.values):
            errors[step].append(abs(value - pred[step]))
    if any(len(e) < 4 for e in errors):
        return None
    return np.maximum.accumulate([np.quantile(e, 0.8) for e in errors])


def forecast_section(df):
    st.subheader("Forecast")
    if not {"order_date", "price"}.issubset(df.columns):
        return
    monthly = _monthly_series(df)
    if len(monthly) < 12:
        st.info("Not enough monthly data to forecast (at least 12 months needed).")
        return

    models = _models(len(monthly))
    train, test = monthly.iloc[:-HOLDOUT], monthly.iloc[-HOLDOUT:]
    results, backtests = [], {}
    for name, run in models.items():
        try:
            pred = np.maximum(run(train, test.index), 0)
        except Exception:
            continue
        mae, mape = _score(test.values, pred)
        results.append({"Model": name, "MAE": mae, "MAPE %": mape})
        backtests[name] = pred
    best = min(results, key=lambda r: r["MAE"])
    best_name = best["Model"]

    future = pd.period_range(monthly.index[-1] + 1, periods=HORIZON, freq="M")
    forecast = np.maximum(models[best_name](monthly, future), 0)

    fig = go.Figure()
    fig.add_scatter(x=monthly.index.astype(str), y=monthly.values,
                    name="Actual", mode="lines+markers")
    fig.add_scatter(x=test.index.astype(str), y=backtests[best_name],
                    name="Backtest (best model)", mode="lines",
                    line=dict(dash="dot"))
    band = error_band(monthly, models[best_name])
    if band is not None:
        months = [str(p) for p in future]
        fig.add_scatter(x=months + months[::-1],
                        y=list(forecast + band) + list(np.maximum(forecast - band, 0))[::-1],
                        fill="toself", fillcolor="rgba(255,179,71,.18)",
                        line=dict(width=0), name="Typical error range", hoverinfo="skip")
    fig.add_scatter(x=[str(p) for p in future], y=forecast,
                    name="Forecast", mode="lines+markers", line=dict(dash="dash"))
    fig.update_layout(title=f"Monthly total: actual and next {HORIZON} months",
                      yaxis_title="Monthly total")
    st.plotly_chart(fig)

    a, b = st.columns(2)
    a.metric("Best model", best_name)
    b.metric("Backtest error (MAPE)", f"{best['MAPE %']:.1f}%")

    if band is not None:
        st.markdown("**Forecast with typical error range**")
        st.dataframe(pd.DataFrame({
            "Month": [str(p) for p in future], "Low": np.maximum(forecast - band, 0).round(0),
            "Forecast": forecast.round(0), "High": (forecast + band).round(0)}), hide_index=True)
        st.caption("The range is based on how far this model missed when re-run on earlier "
                   "months (80th percentile of the errors). It is a guide, not a guarantee, "
                   "and is probably optimistic because the model was picked using recent months.")
    else:
        st.caption("Too little history to estimate an error range.")

    table = pd.DataFrame(results).sort_values("MAE")
    table["MAE"] = table["MAE"].round(0)
    table["MAPE %"] = table["MAPE %"].round(1)
    st.caption(f"Each model was trained on all but the last {HOLDOUT} months, "
               "then scored on those months. The lowest MAE wins and is refit "
               "on all the data for the forecast.")
    st.dataframe(table, hide_index=True)
    if len(monthly) < HOLDOUT + 24:
        st.caption(f"Seasonal models need at least {HOLDOUT + 24} months of "
                   f"data and this file has {len(monthly)}, so they were skipped.")
    st.caption("With a short history the choice of model is noisy, so treat "
               "forecasts as a rough guide.")