import html
import re

import pandas as pd
import streamlit as st
from ai import ask_gemini

def _pretty(name):
    text = str(name).replace("_", " ").strip()
    text = re.sub(r"\bid\b", "ID", text, flags=re.I)
    return text[:1].upper() + text[1:]

def build_report(df, m):
    amount = _pretty(m["amount"])
    cat = _pretty(m["category"]) if m["category"] else None
    grp = _pretty(m["group"]) if m["group"] else None
    ident = _pretty(m["id"]) if m["id"] else None
    cur = m["currency"]

    valid = df.copy()
    dates = pd.to_datetime(valid["order_date"])
    valid["month"] = dates.dt.strftime("%Y-%m")
    first, last = dates.min().date(), dates.max().date()
    total = valid["price"].sum()
    count = valid["order_id"].nunique()
    count_label = f"Unique {ident}" if ident else "Rows"
    avg_label = f"Average {amount} per {ident}" if ident else f"Average {amount} per row"
    avg = total / count

    def top5(col, label):
        top = valid.groupby(col)["price"].sum().nlargest(5).round(2).reset_index()
        top.columns = [label, amount]
        return top

    cats = top5("category", cat) if cat else None
    groups = top5("customer_state", grp) if grp else None
    monthly = valid.groupby("month")["price"].sum().round(2).reset_index()
    monthly.columns = ["Month", amount]

    facts = [f"Total {amount}: {cur}{total:,.2f}", f"{count_label}: {count:,}",
             f"{avg_label}: {cur}{avg:,.2f}", f"Period: {first} to {last}"]
    if cats is not None:
        facts.append(f"Top {cat} values by {amount}:\n{cats.to_csv(index=False)}")
    if groups is not None:
        facts.append(f"Top {grp} values by {amount}:\n{groups.to_csv(index=False)}")
    try:
        summary = ask_gemini("Write a business summary of 4 to 5 sentences for "
                             "managers, using only these figures. Do not invent "
                             "any numbers.\n" + "\n".join(facts))
    except Exception:
        # no key or no quota: write a plain summary from the numbers
        summary = (f"Total {amount} was {cur}{total:,.0f} between {first} and "
                   f"{last}, with an average of {cur}{avg:,.2f} ("
                   f"{avg_label.lower()}).")
        if cats is not None:
            summary += f" The top {cat} was {cats.iloc[0, 0]}."
        if groups is not None:
            summary += f" The top {grp} was {groups.iloc[0, 0]}."

    fmt = {amount: "{:,.2f}".format}
    sections = ""
    if cats is not None:
        sections += (f"<h2>Top {len(cats)} {html.escape(cat)} by {html.escape(amount)}</h2>"
                     + cats.to_html(index=False, formatters=fmt))
    if groups is not None:
        sections += (f"<h2>Top {len(groups)} {html.escape(grp)} by {html.escape(amount)}</h2>"
                     + groups.to_html(index=False, formatters=fmt))
    sections += (f"<h2>Monthly {html.escape(amount)}</h2>"
                 "<p><i>Months at the very start or end of the data may be "
                 "partial.</i></p>" + monthly.to_html(index=False, formatters=fmt))

    return f"""<html><head><meta charset="utf-8"><title>InsightIQ Report</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 800px; margin: 40px auto; color: #222; }}
h1 {{ color: #0f766e; }}
.meta {{ color: #666; margin-top: -8px; }}
.kpis {{ display: flex; gap: 16px; margin: 20px 0; }}
.kpi {{ flex: 1; background: #f0fdfa; padding: 14px; border-radius: 8px; }}
.kpi b {{ display: block; font-size: 22px; }}
table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: left; }}
th {{ background: #0f766e; color: white; }}
</style></head><body>
<h1>InsightIQ Business Report</h1>
<p class="meta">Data from {first} to {last}</p>
<div class="kpis">
<div class="kpi">Total {html.escape(amount)}<b>{html.escape(cur)}{total:,.0f}</b></div>
<div class="kpi">{html.escape(count_label)}<b>{count:,}</b></div>
<div class="kpi">{html.escape(avg_label)}<b>{html.escape(cur)}{avg:,.2f}</b></div>
</div>
<h2>Summary</h2><p>{html.escape(summary)}</p>
{sections}
</body></html>"""

def report_section(df, m):
    st.subheader("Business report")
    sig = (len(df), round(float(df["price"].sum()), 2), m["amount"], m["currency"])
    if st.session_state.get("report_sig") != sig:
        st.session_state.pop("report", None)
    if st.button("Generate report"):
        try:
            with st.spinner("Writing report..."):
                st.session_state["report"] = build_report(df, m)
                st.session_state["report_sig"] = sig
        except Exception as error:
            st.error(f"Something went wrong: {error}")
    if "report" in st.session_state:
        st.download_button("Download report (HTML)", st.session_state["report"],
                           file_name="insightiq_report.html", mime="text/html")