import warnings

import pandas as pd
import streamlit as st

NONE = "(none)"
CURRENCIES = [NONE, "$", "€", "£", "₹", "R$"]
HINTS = {
    "date": ["order_date", "date", "time", "day"],
    "amount": ["price", "sales", "revenue", "amount", "total", "value", "profit"],
    "category": ["category", "product", "item", "segment", "type", "department"],
    "group": ["state", "region", "country", "city", "store", "branch"],
    "id": ["order_id", "invoice", "transaction", "id"],
    "status": ["status"],
}
KNOWN = {"order_id", "order_date", "order_status", "category", "price", "customer_state"}
BAD_WORDS = ("cancel", "unavail", "return", "refund", "fail", "reject", "void")

def parse_dates(series, **options):
    """pd.to_datetime that copes with mixed time zones. Returns plain (naive) dates."""
    try:
        dates = pd.to_datetime(series, errors="coerce", **options)
        if dates.dtype == object:
            raise ValueError("mixed time zones")
    except ValueError:
        dates = pd.to_datetime(series, errors="coerce", utc=True, **options)
    if dates.dt.tz is not None:
        dates = dates.dt.tz_localize(None)
    return dates

def to_number(series):
    """Turn numbers, or text like '$1,200.50' and '(150.00)', into floats."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").replace([float("inf"), float("-inf")], float("nan"))
    text = series.astype(str).str.strip()
    negative = text.str.startswith("(") & text.str.endswith(")")
    text = text.str.replace(r"R\$|[\s$€£₹()]", "", regex=True)
    if text.str.contains(r",\d{1,2}$").mean() > 0.5:      # 1.234,50 style
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:                                                  # 1,234.50 style
        text = text.str.replace(",", "", regex=False)
    values = pd.to_numeric(text, errors="coerce").replace([float("inf"), float("-inf")], float("nan"))
    return values.where(~negative, -values)

def _date_columns(df):
    found = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            found.append(col)
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        sample = df[col].dropna().astype(str).head(200)
        if len(sample) == 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = parse_dates(sample)
        if parsed.notna().mean() > 0.9:
            found.append(col)
    return found

def _amount_columns(df, dates):
    cols = []
    for col in df.columns:
        if col in dates or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
            continue
        sample = df[col].dropna().head(200)
        if len(sample) and to_number(sample).notna().mean() > 0.9:
            cols.append(col)
    return cols

def _pick(hints, pool, used, fallback):
    for hint in hints:
        for col in pool:
            name = str(col).lower().replace(" ", "_")
            if col not in used and hint in name:
                used.add(col)
                return col
    if fallback:
        for col in pool:
            if col not in used:
                used.add(col)
                return col
    return None

def guess(df):
    dates = _date_columns(df)
    numeric = _amount_columns(df, dates)
    text = [c for c in df.columns if c not in numeric and c not in dates]
    small = [c for c in text if df[c].nunique() <= max(60, len(df) * 0.02)]
    used = set()
    return {
        "date": _pick(HINTS["date"], dates, used, True),
        "amount": _pick(HINTS["amount"], numeric, used, True),
        "category": _pick(HINTS["category"], small, used, False),
        "group": _pick(HINTS["group"], small, used, False),
        "id": _pick(HINTS["id"], text + numeric, used, False),
        "status": _pick(HINTS["status"], small, used, False),
    }

def _index(options, value):
    return options.index(value) if value in options else 0

def _clean(value):
    return None if value == NONE else value

def choose_columns(df):
    numeric = _amount_columns(df, _date_columns(df))
    if not numeric:
        st.warning("No numeric column found, so the dashboard, forecast and report "
                   "are unavailable. Data quality and Ask AI still work.")
        return None
    cols = list(df.columns)
    optional = [NONE] + cols
    g = guess(df)
    sig = abs(hash(tuple(cols)))
    with st.expander("⚙️ Map your columns", expanded=not KNOWN.issubset(cols)):
        st.caption("InsightIQ guessed these from your column names. "
                   "Change any that look wrong.")
        a, b, c = st.columns(3)
        date = a.selectbox("Date column", cols,
                           index=_index(cols, g["date"]), key=f"m_date_{sig}")
        amount = b.selectbox("Amount column (sales, revenue...)", numeric,
                             index=_index(numeric, g["amount"]), key=f"m_amount_{sig}")
        category = c.selectbox("Category column", optional,
                               index=_index(optional, g["category"]), key=f"m_cat_{sig}")
        d, e, f = st.columns(3)
        group = d.selectbox("Group column (region, state, store...)", optional,
                            index=_index(optional, g["group"]), key=f"m_group_{sig}")
        ident = e.selectbox("ID column (order or invoice number)", optional,
                            index=_index(optional, g["id"]), key=f"m_id_{sig}")
        status = f.selectbox("Status column (optional)", optional,
                             index=_index(optional, g["status"]), key=f"m_status_{sig}")

        exclude = []
        if _clean(status):
            values = sorted(df[status].dropna().astype(str).unique())
            if len(values) <= 40:
                default = [v for v in values
                           if any(w in v.lower() for w in BAD_WORDS)]
                exclude = st.multiselect(
                    "Exclude these statuses from the analysis", values,
                    default=default, key=f"m_excl_{sig}_{status}")
            else:
                st.caption("The status column has many values, so none are excluded.")

        h, i = st.columns(2)
        default_cur = CURRENCIES.index("R$") if KNOWN.issubset(cols) else 0
        currency = h.selectbox("Currency symbol", CURRENCIES,
                               index=default_cur, key=f"m_cur_{sig}")
        dayfirst = i.checkbox("Dates are written day first (31/12/2026)",
                              key=f"m_day_{sig}")
    return {"date": date, "amount": amount, "category": _clean(category),
            "group": _clean(group), "id": _clean(ident),
            "status": _clean(status), "dayfirst": dayfirst,
            "exclude": exclude, "currency": "" if currency == NONE else currency}

def standardize(df, m):
    """Rename the chosen columns to the names the dashboard, forecast and report use."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dates = parse_dates(df[m["date"]], dayfirst=m["dayfirst"])

    def text(col, default):
        if col:
            return df[col].astype(str)
        return pd.Series(default, index=df.index)

    std = pd.DataFrame({
        "order_date": dates,
        "price": to_number(df[m["amount"]]),
        "category": text(m["category"], "All"),
        "customer_state": text(m["group"], "All"),
        "order_id": (df[m["id"]].astype(str) if m["id"]
                     else pd.Series(df.index.astype(str), index=df.index)),
        "order_status": text(m["status"], "ok"),
    })
    ok = std.dropna(subset=["order_date", "price"])
    unreadable = len(std) - len(ok)
    kept = ok[~ok["order_status"].isin(m["exclude"])] if m["exclude"] else ok
    return kept, unreadable, len(ok) - len(kept)