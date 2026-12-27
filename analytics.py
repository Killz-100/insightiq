"""Marketing (RFM), finance and seller-performance calculations.

Plain pandas/numpy functions with no Streamlit code, so they can be tested
on their own (see tests/test_analytics.py).
"""
import warnings

import numpy as np
import pandas as pd

from mapping import to_number

SEGMENT_ORDER = ["Champions", "Loyal customers", "Potential loyalists",
                 "New customers", "Need attention", "At risk",
                 "Hibernating", "Lost"]
TIER_ORDER = ["Top performer", "Good performer", "Average performer", "At-risk"]
NOT_SCORED = "Not scored (too few orders)"
NO_METRICS = "Not scored (no metric data)"
DEFAULT_WEIGHTS = {"revenue": 40, "review": 30, "on_time": 20, "volume": 10}
MAX_FREE_K = 50          # most clusters a user can ask for


# ---------------------------------------------------------------- preparing data

def _text(series):
    out = series.astype("string").str.strip()
    return out.mask(out.isin(["", "nan", "NaN", "None", "<NA>"]))

def _dates(series, dayfirst):
    """Parse dates. If a column mixes formats (some with a time, some without),
    retry with per-value parsing instead of silently losing those rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(series, errors="coerce", dayfirst=dayfirst)
        lost = parsed.isna() & series.notna()
        if lost.any():
            retry = pd.to_datetime(series, errors="coerce", dayfirst=dayfirst,
                                   format="mixed")
            if retry.notna().sum() > parsed.notna().sum():
                parsed = retry
    return parsed

def prepare(df, core, extras):
    """Build a clean working table with fixed column names.

    core: the main column mapping (date, amount, id, status, exclude, ...).
    extras: optional columns (customer, seller, review, cost, pay_type,
            installments, delivered, estimated).
    Returns (work, info). Rows with an unreadable date or amount are dropped
    and counted, as are rows with an excluded status.
    """
    extras = extras or {}
    df = df.reset_index(drop=True)
    work = pd.DataFrame(index=df.index)
    work["date"] = _dates(df[core["date"]], core.get("dayfirst", False))
    work["amount"] = to_number(df[core["amount"]])
    row_ids = pd.Series("row" + df.index.astype(str), index=df.index, dtype="string")
    if core.get("id"):
        work["order_id"] = _text(df[core["id"]]).fillna(row_ids)
    else:
        work["order_id"] = row_ids

    keep = pd.Series(True, index=df.index)
    if core.get("status") and core.get("exclude"):
        keep = ~df[core["status"]].astype(str).isin(core["exclude"])
    readable = work["date"].notna() & work["amount"].notna()
    info = {"rows": len(df),
            "excluded_status": int((~keep).sum()),
            "unreadable": int((keep & ~readable).sum())}
    work = work[keep & readable].copy()
    src = df.loc[work.index]

    for key in ("category", "group"):
        if core.get(key):
            work[key] = _text(src[core[key]])
    for key in ("customer", "seller", "pay_type"):
        if extras.get(key):
            work[key] = _text(src[extras[key]])
    for key in ("review", "cost", "installments"):
        if extras.get(key):
            work[key] = to_number(src[extras[key]])
    for key in ("delivered", "estimated"):
        if extras.get(key):
            work[key] = _dates(src[extras[key]], core.get("dayfirst", False))
    return work, info


# ------------------------------------------------------------------- marketing

def _pct_score(values, higher_is_better=True):
    """Score 1-5 from the percentile rank. Ties get the same score."""
    s = values if higher_is_better else -values
    n = s.notna().sum()
    ranks = s.rank(method="average")
    return np.ceil(ranks * 5 / n).clip(1, 5).astype(int)

def _freq_score(freq):
    """Fixed bins (1, 2, 3, 4, 5+ orders) when most customers bought once,
    otherwise percentile scores. Returns (scores, method)."""
    if (freq > 1).mean() < 0.5:
        return freq.clip(upper=5).astype(int), "fixed bins (1, 2, 3, 4, 5+ orders)"
    return _pct_score(freq), "percentile ranks"

def assign_segment(r, f):
    """Customer segment from the recency score r and frequency score f (1-5)."""
    r, f = np.asarray(r), np.asarray(f)
    conditions = [
        (r >= 4) & (f >= 4),
        (r >= 3) & (f >= 3),
        (r >= 4) & (f == 1),
        (r >= 4),
        (r == 3),
        (r <= 2) & (f >= 3),
        (r == 2),
    ]
    labels = ["Champions", "Loyal customers", "New customers",
              "Potential loyalists", "Need attention", "At risk", "Hibernating"]
    return np.select(conditions, labels, default="Lost")

def rfm_table(work, snapshot=None):
    """One row per customer with recency, frequency, monetary, scores, segment.

    Orders are built first (several item rows of one order count as one order).
    Recency is the number of days from the customer's last order to the day
    after the latest order in the data. Returns (table, frequency_method).
    """
    if "customer" not in work:
        raise ValueError("No customer column was chosen.")
    w = work.dropna(subset=["customer"])
    if w.empty:
        raise ValueError("No rows have a customer ID.")
    orders = (w.groupby(["customer", "order_id"], as_index=False)
                .agg(date=("date", "min"), revenue=("amount", "sum")))
    if snapshot is None:
        snapshot = orders["date"].max().normalize() + pd.Timedelta(days=1)
    cust = orders.groupby("customer").agg(
        last_order=("date", "max"), frequency=("order_id", "nunique"),
        monetary=("revenue", "sum"))
    cust["recency"] = (snapshot - cust["last_order"].dt.normalize()).dt.days
    cust["R"] = _pct_score(cust["recency"], higher_is_better=False)
    cust["F"], method = _freq_score(cust["frequency"])
    cust["M"] = _pct_score(cust["monetary"])
    cust["segment"] = assign_segment(cust["R"], cust["F"])
    return cust, method

def top_share(values, pct=0.2):
    """Share of the total held by the top pct of customers."""
    v = values.clip(lower=0).sort_values(ascending=False)
    total = v.sum()
    if v.empty or total <= 0:
        return float("nan")
    k = max(int(np.ceil(len(v) * pct)), 1)
    return float(v.iloc[:k].sum() / total)

def rfm_kpis(cust):
    return {"customers": len(cust),
            "orders": int(cust["frequency"].sum()),
            "repeat_rate": float((cust["frequency"] >= 2).mean()),
            "avg_revenue": float(cust["monetary"].mean()),
            "top20_share": top_share(cust["monetary"], 0.2)}

def segment_summary(cust):
    out = (cust.groupby("segment")
               .agg(customers=("monetary", "size"), revenue=("monetary", "sum"),
                    avg_revenue=("monetary", "mean"),
                    avg_recency_days=("recency", "mean"),
                    avg_orders=("frequency", "mean"))
               .reset_index())
    out["customer_share"] = out["customers"] / out["customers"].sum()
    total = out["revenue"].sum()
    out["revenue_share"] = out["revenue"] / total if total != 0 else np.nan
    order = {name: i for i, name in enumerate(SEGMENT_ORDER)}
    return (out.sort_values("segment", key=lambda s: s.map(order))
               .reset_index(drop=True))

def elbow_k(ks, inertias):
    """Elbow heuristic: the k whose point lies farthest from the straight line
    joining the first and last points of the (scaled) inertia curve.
    Returns None when there are fewer than 3 points or the curve is flat."""
    if len(ks) < 3:
        return None
    x = np.asarray(ks, dtype=float)
    y = np.asarray(inertias, dtype=float)
    if y.max() == y.min():
        return None
    x = (x - x.min()) / (x.max() - x.min())
    y = (y - y.min()) / (y.max() - y.min())
    distance = np.abs(y - (y[0] + (y[-1] - y[0]) * x))
    return int(ks[int(np.argmax(distance))])

def kmeans_profiles(cust, k=None, max_k=8, sample=20000, seed=42):
    """K-means on recency, log frequency and log monetary value.

    For k = 2..max_k the function computes inertia (for the elbow) and a
    silhouette score on a sample. Unless k is given, the k with the best
    silhouette score is used. Returns a dict with the chosen k, both
    suggestions, the score table, the cluster profiles and each customer's
    cluster name (Cluster 1 = highest average spend).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    if len(cust) < 30:
        raise ValueError("At least 30 customers are needed for clustering.")
    X = np.column_stack([
        cust["recency"].to_numpy(float),
        np.log1p(cust["frequency"].to_numpy(float)),
        np.log1p(cust["monetary"].clip(lower=0).to_numpy(float))])
    X = StandardScaler().fit_transform(X)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    Xs = X[idx]
    distinct = len(np.unique(Xs, axis=0))
    ks = [n for n in range(2, max_k + 1) if n < distinct]
    if not ks:
        raise ValueError("The customers are too similar to form clusters.")
    if k is not None:
        limit = int(min(MAX_FREE_K, len(np.unique(X, axis=0)), len(X) - 1))
        if not 2 <= int(k) <= limit:
            raise ValueError(f"Choose between 2 and {limit} clusters for this data.")
    extra = [] if k is None or int(k) in ks else [int(k)]

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # e.g. fewer distinct points than clusters
        for n in ks + extra:
            try:
                km = KMeans(n_clusters=n, n_init=5, random_state=seed).fit(Xs)
                sil = silhouette_score(Xs, km.labels_,
                                       sample_size=min(5000, len(Xs)),
                                       random_state=seed)
            except ValueError:
                if n in extra:               # the user's own k: show it without a score
                    rows.append({"k": n, "inertia": float("nan"),
                                 "silhouette": float("nan")})
                    continue
                raise
            rows.append({"k": n, "inertia": float(km.inertia_),
                         "silhouette": float(sil)})
        scores = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)
        standard = scores[scores["k"].isin(ks)]
        silhouette_k = int(standard.loc[standard["silhouette"].idxmax(), "k"])
        chosen = silhouette_k if k is None else int(k)
        final = KMeans(n_clusters=chosen, n_init=10, random_state=seed).fit(X)
    labelled = cust[["recency", "frequency", "monetary"]].copy()
    labelled["raw"] = final.labels_
    order = (labelled.groupby("raw")["monetary"].mean()
                     .sort_values(ascending=False).index.tolist())
    names = {raw: f"Cluster {i + 1}" for i, raw in enumerate(order)}
    labelled["cluster"] = labelled["raw"].map(names)
    profile = (labelled.groupby("cluster")
                       .agg(customers=("monetary", "size"),
                            avg_recency_days=("recency", "mean"),
                            avg_orders=("frequency", "mean"),
                            avg_revenue=("monetary", "mean"))
                       .reset_index()
                       .sort_values("cluster").reset_index(drop=True))
    profile["customer_share"] = profile["customers"] / profile["customers"].sum()
    return {"k": chosen, "silhouette_k": silhouette_k,
            "elbow_k": elbow_k(standard["k"].tolist(), standard["inertia"].tolist()),
            "custom_k": k is not None,
            "scores": scores, "profile": profile,
            "assignments": labelled["cluster"]}

def segment_cluster_table(cust, assignments):
    """Customers per RFM segment (rows) and K-means cluster (columns)."""
    counts = pd.crosstab(cust["segment"], assignments)
    rows = [s for s in SEGMENT_ORDER if s in counts.index]
    counts = counts.loc[rows]
    percent = counts.div(counts.sum(axis=1), axis=0) * 100
    return counts, percent


# --------------------------------------------------------------------- finance

def month_table(work):
    """Revenue, orders and average order value per month, with partial months flagged."""
    d = work[["date", "amount", "order_id"]].copy()
    d["month"] = d["date"].dt.to_period("M")
    out = (d.groupby("month")
             .agg(revenue=("amount", "sum"), orders=("order_id", "nunique"),
                  first_day=("date", "min"), last_day=("date", "max"))
             .reset_index())
    out["aov"] = out["revenue"] / out["orders"]
    partial = pd.Series(False, index=out.index)
    median = out["revenue"].median()
    if median > 0:
        partial |= out["revenue"] < 0.2 * median
    if len(out):
        if out.loc[0, "first_day"].day > 5:
            partial.iloc[0] = True
        last = len(out) - 1
        if out.loc[last, "last_day"].day < out.loc[last, "month"].days_in_month - 5:
            partial.iloc[last] = True
    out["partial"] = partial
    out["month_label"] = out["month"].astype(str)
    return out

def growth_summary(months):
    """Growth between complete months only (partial months are ignored)."""
    done = months[~months["partial"]].reset_index(drop=True)
    out = {"complete_months": len(done)}
    if len(done) < 2:
        return out
    first, last = done.iloc[0], done.iloc[-1]
    out.update(first_month=str(first["month"]), last_month=str(last["month"]),
               first_revenue=float(first["revenue"]),
               last_revenue=float(last["revenue"]),
               ratio=(float(last["revenue"] / first["revenue"])
                      if first["revenue"] > 0 else None))
    if len(done) >= 24:
        tail = done.tail(24)
        ordinals = tail["month"].map(lambda p: p.ordinal).to_numpy()
        if (np.diff(ordinals) == 1).all():
            prev = tail["revenue"].iloc[:12].sum()
            cur = tail["revenue"].iloc[12:].sum()
            out["yoy"] = float(cur / prev - 1) if prev > 0 else None
    return out

def category_table(work, top=8):
    """Gross revenue per category, and net of a cost column when one is given."""
    if "category" not in work:
        raise ValueError("No category column was chosen.")
    agg = {"gross": ("amount", "sum"), "orders": ("order_id", "nunique")}
    has_cost = "cost" in work and work["cost"].notna().any()
    if has_cost:
        agg["cost"] = ("cost", "sum")
    out = (work.dropna(subset=["category"]).groupby("category")
               .agg(**agg).reset_index())
    if has_cost:
        out["net"] = out["gross"] - out["cost"]
        out["cost_ratio"] = out["cost"] / out["gross"].where(out["gross"] > 0)
    return out.nlargest(top, "gross").reset_index(drop=True)

def payment_table(work):
    """Orders and revenue per payment type. Order-level fields are counted once per order."""
    if "pay_type" not in work:
        raise ValueError("No payment type column was chosen.")
    w = work.dropna(subset=["pay_type"])
    if w.empty:
        raise ValueError("No rows have a payment type.")
    by_order = w.drop_duplicates("order_id")
    agg = {"orders": ("order_id", "nunique")}
    if "installments" in by_order:
        agg["avg_installments"] = ("installments", "mean")
    out = by_order.groupby("pay_type").agg(**agg)
    out["revenue"] = w.groupby("pay_type")["amount"].sum()
    out["order_share"] = out["orders"] / out["orders"].sum()
    total = out["revenue"].sum()
    out["revenue_share"] = out["revenue"] / total if total != 0 else np.nan
    return out.sort_values("revenue", ascending=False).reset_index()


# ------------------------------------------------------------ seller performance

def seller_scorecard(work, weights=None, min_orders=10):
    """Score sellers (or reps, stores) on revenue, reviews, on-time delivery and volume.

    Each metric becomes a 0-100 percentile among the sellers with at least
    min_orders orders. The composite is the weighted average of the metrics
    available for that seller. Tiers: >=70 Top, 50-70 Good, 30-50 Average,
    <30 At-risk. Returns (card, info).
    """
    if "seller" not in work:
        raise ValueError("No seller column was chosen.")
    w = work.dropna(subset=["seller"])
    if w.empty:
        raise ValueError("No rows have a seller ID.")
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}

    has_review = "review" in w and w["review"].notna().any()
    has_dates = "delivered" in w and "estimated" in w
    agg = {"revenue": ("amount", "sum")}
    if has_review:
        agg["review"] = ("review", "mean")
    if has_dates:
        agg["delivered"] = ("delivered", "min")
        agg["estimated"] = ("estimated", "min")
    per_order = w.groupby(["seller", "order_id"], as_index=False).agg(**agg)
    if has_dates:
        both = per_order["delivered"].notna() & per_order["estimated"].notna()
        on_time = (per_order["delivered"].dt.normalize()
                   <= per_order["estimated"].dt.normalize())
        per_order["on_time"] = np.where(both, on_time.astype(float), np.nan)

    seller_agg = {"orders": ("order_id", "nunique"), "revenue": ("revenue", "sum")}
    if has_review:
        seller_agg["avg_review"] = ("review", "mean")
    if has_dates:
        seller_agg["on_time_rate"] = ("on_time", "mean")
    seller = per_order.groupby("seller").agg(**seller_agg)
    for col in ("avg_review", "on_time_rate"):
        if col not in seller:
            seller[col] = np.nan

    card = seller.copy()
    card["score"] = np.nan
    card["tier"] = NOT_SCORED
    scored = seller[seller["orders"] >= min_orders]
    used = []
    if not scored.empty:
        columns = {"revenue": "revenue", "review": "avg_review",
                   "on_time": "on_time_rate", "volume": "orders"}
        scores = pd.DataFrame(index=scored.index)
        for key, col in columns.items():
            if scored[col].notna().any():
                scores[key] = scored[col].rank(method="average", pct=True) * 100
        used = list(scores.columns)
        w_series = pd.Series({k: max(float(weights.get(k, 0)), 0.0) for k in used})
        if w_series.sum() <= 0:
            raise ValueError("All metric weights are zero.")
        mask = scores.notna()
        numerator = (scores.fillna(0) * w_series).sum(axis=1)
        denominator = (mask * w_series).sum(axis=1)
        composite = numerator / denominator.where(denominator > 0)
        card.loc[composite.index, "score"] = composite
        tiers = pd.cut(composite, [-np.inf, 30, 50, 70, np.inf], right=False,
                       labels=["At-risk", "Average performer",
                               "Good performer", "Top performer"]).astype(object)
        card.loc[composite.index, "tier"] = tiers.where(tiers.notna(), NO_METRICS)

    info = {"sellers_total": len(seller), "sellers_scored": int(len(scored)),
            "metrics_used": used,
            "review_coverage": (float(per_order["review"].notna().mean())
                                if has_review else 0.0),
            "on_time_coverage": (float(per_order["on_time"].notna().mean())
                                 if has_dates else 0.0)}
    card = card.sort_values("score", ascending=False, na_position="last")
    return card.reset_index(), info

def tier_summary(card):
    scored = card[card["score"].notna()]
    if scored.empty:
        return pd.DataFrame()
    out = (scored.groupby("tier")
                 .agg(sellers=("score", "size"), avg_score=("score", "mean"),
                      avg_review=("avg_review", "mean"),
                      avg_on_time=("on_time_rate", "mean"),
                      revenue=("revenue", "sum"))
                 .reset_index())
    out["seller_share"] = out["sellers"] / out["sellers"].sum()
    total = out["revenue"].sum()
    out["revenue_share"] = out["revenue"] / total if total != 0 else np.nan
    order = {name: i for i, name in enumerate(TIER_ORDER)}
    return (out.sort_values("tier", key=lambda s: s.map(order))
               .reset_index(drop=True))
