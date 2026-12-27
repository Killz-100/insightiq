"""Draw a chart from an Ask AI result. No AI-written code is executed."""
import pandas as pd
import plotly.express as px

CHART_TYPES = ["Bar", "Line", "Pie", "No chart"]
TIME_WORDS = ("date", "month", "year", "quarter", "week", "day")


def _is_time(series):
    name = str(series.name).lower()
    return (pd.api.types.is_datetime64_any_dtype(series)
            or any(word in name for word in TIME_WORDS))


def chart_columns(result):
    """(label column, value column), or None when a chart makes no sense."""
    if len(result) < 2 or result.shape[1] < 2:
        return None
    result = result.loc[:, ~result.columns.duplicated()]
    numbers = [c for c in result.columns
               if pd.api.types.is_numeric_dtype(result[c]) and not _is_time(result[c])]
    labels = [c for c in result.columns if c not in numbers]
    if not numbers or not labels:
        return None
    return labels[0], numbers[0]


def default_type(result, question):
    """Use the chart named in the question, otherwise choose from the data."""
    words = question.lower()
    for kind in ("Pie", "Line", "Bar"):
        if f"{kind.lower()} chart" in words or f"{kind.lower()} graph" in words:
            return kind
    columns = chart_columns(result)
    return "Line" if columns and _is_time(result[columns[0]]) else "Bar"


def make_chart(result, kind):
    """A Plotly figure, or None with no suitable columns or chart type."""
    columns = chart_columns(result)
    if columns is None or kind == "No chart":
        return None
    x, y = columns
    data = result.loc[:, ~result.columns.duplicated()].head(30).copy()
    data[x] = data[x].astype(str)
    if data[x].duplicated().any():          # several label columns: join them
        others = [c for c in data.columns
                  if c != y and not pd.api.types.is_numeric_dtype(data[c]) and c != x]
        for col in others:
            data[x] = data[x] + " · " + data[col].astype(str)
    if kind == "Pie":
        if (data[y] < 0).any():
            return None
        return px.pie(data.head(10), names=x, values=y, hole=0.4)
    if kind == "Line":
        return px.line(data, x=x, y=y, markers=True)
    fig = px.bar(data, x=x, y=y)
    fig.update_xaxes(type="category")       # keeps the order the query returned
    return fig
