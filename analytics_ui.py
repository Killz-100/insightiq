import pandas as pd
import plotly.express as px
import streamlit as st

import analytics as an
from ml import estimate_clv

NONE = "(none)"
EXTRA_FIELDS = [
    ("customer", "Customer ID (for RFM)",
     ["customer_unique_id", "customer_id", "client_id"]),
    ("seller", "Seller / rep / store ID",
     ["seller_id", "seller", "salesperson", "sales_rep", "employee", "store_id"]),
    ("review", "Rating or review score",
     ["review_score", "rating", "satisfaction"]),
    ("cost", "Cost to deduct (freight, COGS...)",
     ["freight", "shipping", "cost"]),
    ("pay_type", "Payment type", ["payment_type", "payment_method"]),
    ("installments", "Payment installments", ["installment"]),
    ("delivered", "Delivered date", ["delivered"]),
    ("estimated", "Promised / estimated delivery date", ["estimated", "promised"]),
]


def _money(value, cur):
    return "n/a" if pd.isna(value) else f"{cur}{value:,.0f}"

def _pct(value, digits=0):
    return "n/a" if pd.isna(value) else f"{value:.{digits}%}"

def _guess_extras(cols):
    used, guesses = set(), {}
    for key, _label, hints in EXTRA_FIELDS:
        found = None
        for hint in hints:
            for col in cols:
                name = str(col).lower().replace(" ", "_")
                if col not in used and hint in name:
                    found = col
                    break
            if found:
                break
        if found:
            used.add(found)
        guesses[key] = found
    return guesses

def choose_extras(df):
    cols = list(df.columns)
    options = [NONE] + cols
    guesses = _guess_extras(cols)
    sig = abs(hash(tuple(cols)))
    chosen = {}
    with st.expander("⚙️ Columns for these analyses (guessed, change if wrong)"):
        grid = st.columns(3)
        for i, (key, label, _hints) in enumerate(EXTRA_FIELDS):
            guess = guesses[key]
            index = options.index(guess) if guess in options else 0
            value = grid[i % 3].selectbox(label, options, index=index,
                                          key=f"x_{key}_{sig}")
            chosen[key] = None if value == NONE else value
    return chosen

def _run(section, *args):
    """Run one sub-tab so a problem in it never blocks the others."""
    try:
        section(*args)
    except ValueError as error:
        st.warning(str(error))
    except Exception as error:
        st.error(f"This analysis could not run on your data: {error}")


# ------------------------------------------------------------------- marketing

def _marketing(work, cur):
    if "customer" not in work:
        st.info("Choose a Customer ID column under 'Columns for these analyses' "
                "to run RFM.")
        return
    covered = work["customer"].notna().mean()
    if covered < 0.95:
        st.warning(f"{1 - covered:.0%} of rows have no customer ID and are left "
                   "out of RFM.")
    cust, method = an.rfm_table(work)
    k = an.rfm_kpis(cust)
    if k["customers"] < 30:
        st.warning("Fewer than 30 customers: segment shares will be unstable.")
    if k["repeat_rate"] == 0:
        st.warning("Every customer bought only once, so frequency carries no "
                   "information and the segments mainly reflect recency.")

    a, b, c, d, e = st.columns(5)
    a.metric("Customers", f"{k['customers']:,}")
    b.metric("Orders", f"{k['orders']:,}")
    c.metric("Repeat customers", _pct(k["repeat_rate"], 1))
    d.metric("Revenue per customer", _money(k["avg_revenue"], cur))
    e.metric("Top 20% of customers", f"{_pct(k['top20_share'])} of revenue")

    summary = an.segment_summary(cust)
    left, right = st.columns(2)
    fig1 = px.bar(summary, x="customers", y="segment", orientation="h",
                  category_orders={"segment": an.SEGMENT_ORDER},
                  title="Customers per segment",
                  labels={"customers": "Customers", "segment": ""})
    fig1.update_yaxes(autorange="reversed")
    left.plotly_chart(fig1)
    fig2 = px.bar(summary, x="revenue", y="segment", orientation="h",
                  category_orders={"segment": an.SEGMENT_ORDER},
                  title="Revenue per segment",
                  labels={"revenue": "Revenue", "segment": ""})
    fig2.update_yaxes(autorange="reversed")
    right.plotly_chart(fig2)

    show = summary.rename(columns={
        "segment": "Segment", "customers": "Customers", "revenue": "Revenue",
        "avg_revenue": "Avg revenue", "avg_recency_days": "Avg days since last order",
        "avg_orders": "Avg orders", "customer_share": "Customer share",
        "revenue_share": "Revenue share"})
    for col in ("Customer share", "Revenue share"):
        show[col] = (show[col] * 100).round(1)
    show = show.round({"Revenue": 0, "Avg revenue": 2,
                       "Avg days since last order": 0, "Avg orders": 2})
    st.dataframe(show, hide_index=True,
                 column_config={"Customer share": st.column_config.NumberColumn(format="%.1f%%"),
                                "Revenue share": st.column_config.NumberColumn(format="%.1f%%")})
    st.caption("Recency = days from a customer's last order to the day after the "
               "latest order in the data. Frequency = number of orders (item rows "
               "of one order count once). Monetary = total revenue. Recency and "
               f"monetary are scored 1-5 by percentile; frequency uses {method}. "
               "Customer value here is historical spend, not a prediction of "
               "future lifetime value.")
    st.download_button("Download customer-level RFM table (CSV)",
                       cust.reset_index().to_csv(index=False),
                       file_name="rfm_customers.csv", mime="text/csv")

    with st.expander("Customer lifetime value (estimate)"):
        margin = st.slider("Assumed profit margin", 5, 80, 20, 5, format="%d%%",
                           key="clv_margin") / 100
        try:
            clv = estimate_clv(cust, margin)
        except ValueError as error:
            st.warning(str(error))
        else:
            a, b, c = st.columns(3)
            a.metric("Average CLV", f"{cur}{clv.mean():,.2f}")
            b.metric("Median CLV", f"{cur}{clv.median():,.2f}")
            c.metric("Highest CLV", f"{cur}{clv.max():,.2f}")
            by = clv.groupby(cust["segment"]).mean().rename("clv").reset_index()
            st.plotly_chart(px.bar(by, x="clv", y="segment", orientation="h",
                                   title="Average estimated CLV by segment",
                                   category_orders={"segment": an.SEGMENT_ORDER},
                                   labels={"clv": "Estimated CLV", "segment": ""}))
            st.caption("CLV = customer spend x margin / churn, where churn is 1 minus the "
                       "repeat rate (never below 20%, so the result stays sensible when "
                       "most customers return). The margin is your assumption, and "
                       "this is a rule of thumb, not a prediction.")

    with st.expander("K-means clustering (optional)"):
        st.caption("Groups customers by recency, log-frequency and log-spend. "
                   "Two common ways to pick the number of clusters are shown: the "
                   "elbow heuristic (where adding clusters stops helping much) and "
                   "the silhouette score (how well separated the clusters are). "
                   "They often disagree, so you can choose k yourself. A fixed "
                   "random seed makes results repeat.")
        mode = st.radio("How many clusters?",
                        ["Let the model choose (best silhouette)",
                         "I'll choose the number"],
                        key="km_mode", horizontal=True)
        wanted = None
        if mode.startswith("I'll"):
            top = int(min(an.MAX_FREE_K, max(len(cust) - 1, 2)))
            wanted = int(st.number_input(
                f"Number of clusters (2 to {top})", min_value=2, max_value=top,
                value=min(4, top), step=1, key="km_free"))
        sig = (len(cust), round(float(cust["monetary"].sum()), 2), wanted)
        if st.button("Run K-means", key="km_run"):
            try:
                with st.spinner("Clustering..."):
                    st.session_state["km"] = (sig, an.kmeans_profiles(cust, k=wanted))
            except ValueError as error:
                st.warning(str(error))
        saved = st.session_state.get("km")
        if saved and saved[0] == sig:
            result = saved[1]
            how = "your choice" if result["custom_k"] else "best silhouette"
            st.write(f"Using **{result['k']}** clusters ({how}). "
                     f"Silhouette suggests **{result['silhouette_k']}**; "
                     f"the elbow heuristic suggests "
                     f"**{result['elbow_k'] if result['elbow_k'] else 'no clear elbow'}**.")
            scores = result["scores"]
            elbow = px.line(scores, x="k", y="inertia", markers=True,
                            title="Elbow plot (inertia by number of clusters)")
            elbow.add_vline(x=result["k"], line_dash="dash",
                            annotation_text="used")
            st.plotly_chart(elbow)
            st.caption("Inertia always falls as k grows, so look for where the "
                       "curve bends. A smooth curve with no sharp bend means "
                       "several choices are reasonable.")
            st.dataframe(scores.round(3), hide_index=True)
            profile = result["profile"].copy()
            profile["customer_share"] = (profile["customer_share"] * 100).round(1)
            st.dataframe(profile.round(2), hide_index=True,
                         column_config={"customer_share": st.column_config.NumberColumn(
                             "customer share", format="%.1f%%")})
            counts, percent = an.segment_cluster_table(cust, result["assignments"])
            st.markdown("**How the clusters relate to the RFM segments**")
            st.caption("Each row is an RFM segment. Cells show the share of that "
                       "segment's customers that fall in each cluster (rows add up "
                       "to 100%). Use it to give each cluster a business name.")
            st.dataframe(percent.round(1), column_config={
                col: st.column_config.NumberColumn(format="%.1f%%")
                for col in percent.columns})
            with st.expander("Customer counts instead of percentages"):
                st.dataframe(counts)


# ---------------------------------------------------------------------- finance

def _finance(work, cur):
    months = an.month_table(work)
    total = float(work["amount"].sum())
    orders = work["order_id"].nunique()
    has_cost = "cost" in work and work["cost"].notna().any()

    cols = st.columns(5 if has_cost else 3)
    cols[0].metric("Total revenue", _money(total, cur))
    cols[1].metric("Orders", f"{orders:,}")
    cols[2].metric("Average order value", f"{cur}{total / orders:,.2f}")
    if has_cost:
        cost = float(work["cost"].sum())
        cols[3].metric("Cost to deduct", _money(cost, cur))
        cols[4].metric("Cost as % of revenue", _pct(cost / total if total else float("nan"), 1))
        coverage = work["cost"].notna().mean()
        if coverage < 0.95:
            st.warning(f"Only {coverage:.0%} of rows have a value in the cost column; "
                       "totals use the rows that do.")

    months["Month type"] = months["partial"].map({True: "Partial month", False: "Complete month"})
    fig = px.bar(months, x="month_label", y="revenue", color="Month type",
                 color_discrete_map={"Complete month": "#4da6ff", "Partial month": "#64748b"},
                 title="Monthly revenue", labels={"month_label": "Month", "revenue": "Revenue"})
    st.plotly_chart(fig)
    growth = an.growth_summary(months)
    if growth.get("ratio") is not None:
        st.write(f"**{growth['first_month']} → {growth['last_month']}** (complete months only): "
                 f"{_money(growth['first_revenue'], cur)} → {_money(growth['last_revenue'], cur)}, "
                 f"about **{growth['ratio']:.1f}×**. Early months often reflect a ramp-up, "
                 "so read this together with the chart.")
    if growth.get("yoy") is not None:
        st.write(f"Last 12 complete months vs the 12 before: **{growth['yoy']:+.1%}**.")
    if months["partial"].any():
        st.caption("Grey bars are months with little data or missing days at the start or "
                   "end of the file; they are left out of the growth figures.")

    if "category" in work:
        st.markdown("#### Revenue by category")
        table = an.category_table(work)
        if has_cost:
            long = table.melt(id_vars="category", value_vars=["gross", "net"],
                              var_name="Measure", value_name="Revenue")
            long["Measure"] = long["Measure"].map({"gross": "Gross", "net": "Net of cost"})
            st.plotly_chart(px.bar(long, x="Revenue", y="category", color="Measure",
                                   orientation="h", barmode="group",
                                   title="Top categories: gross vs net of cost",
                                   labels={"category": ""}))
            st.caption("Net = amount minus the cost column. Check that the column is "
                       "really a cost to the business: in Olist, freight is paid by the "
                       "customer on top of the item price, so a high freight ratio is "
                       "not necessarily lost margin.")
        else:
            st.plotly_chart(px.bar(table, x="gross", y="category", orientation="h",
                                   title="Top categories by revenue",
                                   labels={"gross": "Revenue", "category": ""}))
        shown = table.copy()
        if "cost_ratio" in shown:
            shown["cost_ratio"] = (shown["cost_ratio"] * 100).round(1)
        st.dataframe(shown.round(2), hide_index=True)

    if "pay_type" in work:
        st.markdown("#### Payment behaviour")
        pay = an.payment_table(work)
        st.plotly_chart(px.bar(pay, x="pay_type", y="revenue_share",
                               title="Share of revenue by payment type",
                               labels={"pay_type": "Payment type",
                                       "revenue_share": "Share of revenue"}))
        shown = pay.copy()
        for col in ("order_share", "revenue_share"):
            shown[col] = (shown[col] * 100).round(1)
        st.dataframe(shown.round(2), hide_index=True)
        st.caption("Orders and installments are counted once per order; revenue "
                   "adds up every item.")


# ------------------------------------------------------------ seller performance

def _sellers(work, cur):
    if "seller" not in work:
        st.info("Choose a Seller / rep / store ID column under 'Columns for these "
                "analyses' to score performers.")
        return
    labels = {"revenue": "Revenue", "review": "Review score",
              "on_time": "On-time delivery", "volume": "Order volume"}
    with st.expander("Scoring settings", expanded=False):
        min_orders = st.number_input("Minimum orders to be scored", 1, 1000, 10,
                                     key="sel_min")
        grid = st.columns(4)
        weights = {key: grid[i].number_input(f"{label} weight", 0, 100,
                                             an.DEFAULT_WEIGHTS[key], key=f"sel_w_{key}")
                   for i, (key, label) in enumerate(labels.items())}
    card, info = an.seller_scorecard(work, weights, int(min_orders))

    a, b, c = st.columns(3)
    a.metric("Sellers", f"{info['sellers_total']:,}")
    b.metric("Scored (enough orders)", f"{info['sellers_scored']:,}")
    c.metric("Metrics used", ", ".join(labels[m] for m in info["metrics_used"]) or "none")
    if info["sellers_scored"] == 0:
        st.warning("No seller has enough orders to be scored. Lower the minimum in "
                   "the scoring settings.")
        return
    if "review" not in info["metrics_used"]:
        st.info("No review or rating data, so scores use the other metrics.")
    elif info["review_coverage"] < 0.8:
        st.warning(f"Only {info['review_coverage']:.0%} of orders have a review score.")
    if "on_time" not in info["metrics_used"]:
        st.info("No usable delivered/estimated dates, so on-time delivery is not scored.")
    elif info["on_time_coverage"] < 0.8:
        st.warning(f"On-time delivery is known for only {info['on_time_coverage']:.0%} "
                   "of orders (undelivered orders have no delivery date).")

    tiers = an.tier_summary(card)
    st.plotly_chart(px.bar(tiers, x="tier", y="sellers",
                           category_orders={"tier": an.TIER_ORDER},
                           title="Sellers per performance tier",
                           labels={"tier": "", "sellers": "Sellers"}))
    shown = tiers.rename(columns={
        "tier": "Tier", "sellers": "Sellers", "avg_score": "Avg score",
        "avg_review": "Avg review", "avg_on_time": "Avg on-time rate",
        "revenue": "Revenue", "seller_share": "Seller share",
        "revenue_share": "Revenue share"})
    for col in ("Avg on-time rate", "Seller share", "Revenue share"):
        shown[col] = (shown[col] * 100).round(1)
    st.dataframe(shown.round({"Avg score": 1, "Avg review": 2, "Revenue": 0}),
                 hide_index=True)

    ranked = card[card["score"].notna()].copy()
    ranked["on_time_rate"] = (ranked["on_time_rate"] * 100).round(1)
    columns = ["seller", "orders", "revenue", "avg_review", "on_time_rate",
               "score", "tier"]
    left, right = st.columns(2)
    left.markdown("**Top 10**")
    left.dataframe(ranked.head(10)[columns].round(2), hide_index=True)
    right.markdown("**Bottom 10**")
    right.dataframe(ranked.tail(10)[columns].round(2), hide_index=True)
    st.caption("Each metric is turned into a 0-100 percentile among the scored "
               "sellers and combined with the weights above (missing metrics are "
               "skipped). Tiers: 70+ top, 50-70 good, 30-50 average, under 30 "
               "at-risk. Tiers are built from these same metrics, so gaps between "
               "tiers are expected; the useful reading is how large the gaps are. "
               "This scores sellers' performance, not employee HR data.")
    st.download_button("Download seller scorecard (CSV)",
                       card.to_csv(index=False), file_name="seller_scorecard.csv",
                       mime="text/csv")


# ------------------------------------------------------------------------ entry

def analytics_section(df, core):
    st.subheader("Business analytics")
    extras = choose_extras(df)
    work, info = an.prepare(df, core, extras)
    if work.empty:
        st.error("No usable rows with the chosen date and amount columns.")
        return
    notes = [f"{len(work):,} of {info['rows']:,} rows used"]
    if info["unreadable"]:
        notes.append(f"{info['unreadable']:,} ignored (date or amount unreadable)")
    if info["excluded_status"]:
        notes.append(f"{info['excluded_status']:,} excluded by status")
    st.caption(" · ".join(notes))
    ready = [("Marketing (RFM)", bool(extras["customer"])),
             ("Finance", True),
             ("Seller performance", bool(extras["seller"]))]
    st.caption("  ·  ".join(f"{'✅' if ok else '❌'} {name}" for name, ok in ready))

    cur = core.get("currency", "")
    marketing, finance, sellers = st.tabs(
        ["📣 Marketing (RFM)", "💰 Finance", "🏪 Seller performance"])
    with marketing:
        _run(_marketing, work, cur)
    with finance:
        _run(_finance, work, cur)
    with sellers:
        _run(_sellers, work, cur)
