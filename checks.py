"""Reconcile the loaded data against a total the user already trusts."""
import pandas as pd
import streamlit as st


def reconcile(std, trusted_total, tolerance=0.005):
    """Difference between the app's total and a trusted one."""
    total = float(std["price"].sum())
    diff = total - trusted_total
    return {"total": total, "diff": diff, "match": abs(diff) <= max(tolerance, abs(trusted_total) * 1e-6)}


def data_warnings(std, today=None):
    """Plain-language problems that can make totals or forecasts misleading."""
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    found = []
    negative = int((std["price"] < 0).sum())
    if negative:
        found.append(f"{negative:,} rows have negative amounts (returns or credits?).")
    future = int((std["order_date"] > today + pd.Timedelta(days=1)).sum())
    if future:
        found.append(f"{future:,} rows are dated in the future. Check the day/month order.")
    repeated = int(std.duplicated().sum())
    if repeated:
        found.append(f"{repeated:,} rows repeat the same date, amount, category, group, ID "
                     "and status. They may be double entries or separate identical items.")
    return found


def checks_section(rows_loaded, std, unreadable, excluded, currency):
    st.subheader("Check the totals before you rely on them")
    a, b, c, d = st.columns(4)
    a.metric("Rows loaded", f"{rows_loaded:,}")
    b.metric("Rows used", f"{len(std):,}")
    c.metric("Unreadable", f"{unreadable:,}")
    d.metric("Excluded by status", f"{excluded:,}")
    for text in data_warnings(std):
        st.warning(text)
    trusted = st.number_input("Total from a source you trust, such as your accounts (optional)",
                              value=None, format="%.2f", key="trusted_total")
    st.caption(f"Total in the app: {currency}{std['price'].sum():,.2f}")
    if trusted is not None:
        result = reconcile(std, trusted)
        if result["match"]:
            st.success("The totals match.")
        else:
            st.error(f"The app's total differs by {currency}{result['diff']:,.2f}. Check the amount "
                     "column, excluded statuses and unreadable rows before using any result.")
