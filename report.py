import html
import pandas as pd
import streamlit as st
from ai import ask_gemini

def build_report(df):
    valid = df[~df["order_status"].isin(["canceled", "unavailable"])].copy()
    valid["month"] = pd.to_datetime(valid["order_date"]).dt.strftime("%Y-%m")
    total = valid["price"].sum()
    orders = valid["order_id"].nunique()

    cats = valid.groupby("category")["price"].sum().nlargest(5).round(2).reset_index()
    states = valid.groupby("customer_state")["price"].sum().nlargest(5).round(2).reset_index()
    monthly = valid.groupby("month")["price"].sum().round(2).reset_index()

    facts = (f"Total sales: R$ {total:,.2f}\nOrders: {orders:,}\n"
             f"Average order: R$ {total / orders:,.2f}\n"
             f"Top categories:\n{cats.to_csv(index=False)}\n"
             f"Top states:\n{states.to_csv(index=False)}")
    try:
        summary = ask_gemini("Write a business summary of 4 to 5 sentences for managers, "
                             "using only these figures. Do not invent any numbers.\n" + facts)
    except Exception:
        # no key or no quota: write a plain summary from the numbers
        summary = (f"Total sales were R$ {total:,.0f} across {orders:,} orders, "
                   f"an average of R$ {total / orders:,.2f} per order. "
                   f"The top category was {cats.iloc[0]['category']} and the "
                   f"top state was {states.iloc[0]['customer_state']}.")

    # friendly column names and thousands separators in the tables
    fmt = {"Sales (R$)": "{:,.2f}".format}
    names = {"price": "Sales (R$)", "category": "Category",
             "customer_state": "State", "month": "Month"}
    cat_html = cats.rename(columns=names).to_html(index=False, formatters=fmt)
    state_html = states.rename(columns=names).to_html(index=False, formatters=fmt)
    month_html = monthly.rename(columns=names).to_html(index=False, formatters=fmt)

    return f"""<html><head><meta charset="utf-8"><title>InsightIQ Report</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 800px; margin: 40px auto; color: #222; }}
h1 {{ color: #0f766e; }}
.kpis {{ display: flex; gap: 16px; margin: 20px 0; }}
.kpi {{ flex: 1; background: #f0fdfa; padding: 14px; border-radius: 8px; }}
.kpi b {{ display: block; font-size: 22px; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
th {{ background: #0f766e; color: white; }}
</style></head><body>
<h1>InsightIQ Business Report</h1>
<div class="kpis">
<div class="kpi">Total sales (R$)<b>{total:,.0f}</b></div>
<div class="kpi">Orders<b>{orders:,}</b></div>
<div class="kpi">Average order (R$)<b>{total / orders:,.2f}</b></div>
</div>
<h2>Summary</h2><p>{html.escape(summary)}</p>
<h2>Top 5 categories</h2>{cat_html}
<h2>Top 5 states</h2>{state_html}
<h2>Monthly sales</h2>