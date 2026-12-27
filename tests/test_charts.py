import pandas as pd

from charts import chart_columns, default_type, make_chart

STATES = pd.DataFrame({"State": ["California", "New York"], "Total Sales": [457687.63, 310876.27]})


def test_bar_for_categories_keeps_order():
    assert default_type(STATES, "top states bar graph") == "Bar"
    assert list(make_chart(STATES, "Bar").data[0].x) == ["California", "New York"]


def test_line_for_time_and_named_pie():
    months = pd.DataFrame({"year": [2016, 2017], "total": [1.0, 2.0]})
    assert chart_columns(months) == ("year", "total")
    assert default_type(months, "sales per year") == "Line"
    assert default_type(STATES, "show a pie chart") == "Pie"


def test_no_chart_for_single_value():
    assert make_chart(pd.DataFrame({"total": [5]}), "Bar") is None
