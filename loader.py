import io

import pandas as pd
import streamlit as st

MAX_ROWS = 500_000

def _unique(names):
    used, out = set(), []
    for raw in names:
        base = str(raw).strip() or "column"
        name, n = base, 1
        while name in used:
            n += 1
            name = f"{base}_{n}"
        used.add(name)
        out.append(name)
    return out

def read_csv(file):
    """Read a CSV, trying common encodings and separators."""
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            file.seek(0)
            df = pd.read_csv(file, encoding=encoding, nrows=MAX_ROWS + 1)
            if df.shape[1] == 1:        # maybe a semicolon or tab separated file
                try:
                    file.seek(0)
                    df = pd.read_csv(file, encoding=encoding, sep=None,
                                     engine="python", nrows=MAX_ROWS + 1)
                except Exception:
                    pass                # keep the single-column result
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("the file's text encoding could not be read")

def clean_frame(df):
    """Drop empty rows and columns, make column names unique, cap the size."""
    df = df.dropna(how="all").dropna(axis=1, how="all")
    df.columns = _unique(df.columns)
    note = ""
    if len(df) > MAX_ROWS:
        df = df.head(MAX_ROWS)
        note = (f"Only the first {MAX_ROWS:,} rows were loaded "
                "to keep the app responsive.")
    return df.reset_index(drop=True), note

@st.cache_data(show_spinner=False, max_entries=2)
def excel_sheets(data):
    return pd.ExcelFile(io.BytesIO(data)).sheet_names

@st.cache_data(show_spinner="Reading file...", max_entries=2)
def load_table(name, data, sheet=None):
    """Read an uploaded file once, so button clicks don't re-read it."""
    if name.lower().endswith(".csv"):
        raw = read_csv(io.BytesIO(data))
    else:
        raw = pd.ExcelFile(io.BytesIO(data)).parse(sheet, nrows=MAX_ROWS + 1)
    return clean_frame(raw)