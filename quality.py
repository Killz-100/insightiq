import warnings

import pandas as pd
import streamlit as st

from mapping import parse_dates

def quality_section(df):
    st.subheader("Data quality")
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", len(df.columns))
    c.metric("Duplicate rows", f"{df.duplicated().sum():,}")
    d.metric("Missing values", f"{df.isna().sum().sum():,}")

    summary = pd.DataFrame({
        "type": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing %": (df.isna().mean() * 100).round(1),
        "unique values": df.nunique(),
    })
    st.dataframe(summary)

    # text columns that look like dates
    date_like = []
    for col in df.select_dtypes(include="object").columns:
        sample = df[col].dropna().head(200)
        if len(sample) == 0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = parse_dates(sample)
        if parsed.notna().mean() > 0.9:
            date_like.append(col)
    if date_like:
        st.warning("These columns look like dates but are stored as text: "
                   + ", ".join(date_like))

    st.subheader("Preview")
    st.dataframe(df.head(20))