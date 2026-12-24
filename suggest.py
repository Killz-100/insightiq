import pandas as pd

def qcol(name):
    return '"' + str(name).replace('"', '""') + '"'

def _exclusion(m):
    if not (m["status"] and m["exclude"]):
        return ""
    values = ", ".join("'" + str(v).replace("'", "''") + "'" for v in m["exclude"])
    return f"COALESCE(CAST({qcol(m['status'])} AS VARCHAR), '') NOT IN ({values})"

def _where(m):
    cond = _exclusion(m)
    return f" WHERE {cond}" if cond else ""

def describe(m):
    """Hints that tell the AI what the mapped columns mean."""
    parts = [f"Sales, revenue or totals mean SUM({qcol(m['amount'])})."]
    if m["id"]:
        parts.append("Count orders or transactions with "
                     f"COUNT(DISTINCT {qcol(m['id'])}).")
    parts.append(f"The date column is {qcol(m['date'])}.")
    cond = _exclusion(m)
    if cond:
        parts.append("Unless the question says otherwise, only include rows "
                     f"where {cond}.")
    return " ".join(parts)

def suggestions(df, m):
    """(question, reference SQL) pairs built from the column mapping."""
    amount = m["amount"]
    amt = qcol(amount)
    where = _where(m)
    items = [(f"What is the total {amount}?",
              f"SELECT SUM({amt}) FROM sales{where}")]
    if m["category"]:
        cat = qcol(m["category"])
        items.append((f"Which 5 {m['category']} values have the highest total {amount}?",
                      f"SELECT {cat}, SUM({amt}) FROM sales{where} "
                      f"GROUP BY {cat} ORDER BY 2 DESC LIMIT 5"))
    if m["group"]:
        grp = qcol(m["group"])
        items.append((f"What is the total {amount} for each {m['group']}?",
                      f"SELECT {grp}, SUM({amt}) FROM sales{where} GROUP BY {grp}"))
        items.append((f"Which {m['group']} has the highest total {amount}?",
                      f"SELECT {grp}, SUM({amt}) FROM sales{where} "
                      f"GROUP BY {grp} ORDER BY 2 DESC LIMIT 1"))
    if m["id"]:
        items.append((f"How many distinct {m['id']} values are there?",
                      f"SELECT COUNT(DISTINCT {qcol(m['id'])}) FROM sales{where}"))
    items.append((f"What is the average {amount} per row?",
                  f"SELECT AVG({amt}) FROM sales{where}"))
    items.append((f"What is the largest single {amount} value?",
                  f"SELECT MAX({amt}) FROM sales{where}"))
    if pd.api.types.is_datetime64_any_dtype(df[m["date"]]):
        items.append((f"What is the total {amount} in each year?",
                      f"SELECT EXTRACT(year FROM CAST({qcol(m['date'])} AS DATE)), "
                      f"SUM({amt}) FROM sales{where} GROUP BY 1"))
    return items