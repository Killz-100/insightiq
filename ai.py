import time

import duckdb
import requests
import streamlit as st
from google import genai
from google.genai import types

from suggest import describe, suggestions

DEFAULT_MODEL = "gemini-4-hydrogen"
OK = "order_status NOT IN ('canceled', 'unavailable')"

# stored SQL for the Olist sales file: these run without any AI request
SAMPLES = {
    "Which 5 categories have the highest sales?": f"""SELECT category, ROUND(SUM(price), 2) AS total_sales
FROM sales
WHERE {OK}
GROUP BY category
ORDER BY total_sales DESC
LIMIT 5""",
    "What is the total sales for each customer state?": f"""SELECT customer_state, ROUND(SUM(price), 2) AS total_sales
FROM sales
WHERE {OK}
GROUP BY customer_state
ORDER BY total_sales DESC""",
    "Show monthly sales for 2017": f"""SELECT strftime(CAST(order_date AS DATE), '%Y-%m') AS month,
       ROUND(SUM(price), 2) AS total_sales
FROM sales
WHERE {OK}
  AND CAST(order_date AS DATE) BETWEEN DATE '2017-01-01' AND DATE '2017-12-31'
GROUP BY month
ORDER BY month""",
    "How many orders were delivered?": """SELECT COUNT(DISTINCT order_id) AS delivered_orders
FROM sales
WHERE order_status = 'delivered'""",
}
REQUIRED = {"order_id", "order_date", "order_status", "category",
            "price", "customer_state"}

def _secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

def _resolve_key(provider, first, own):
    """A pasted key is used for the chosen provider; otherwise the built-in key."""
    if own and provider == first:
        return own
    return _secret("GEMINI_API_KEY" if provider == "Gemini" else "GROQ_API_KEY")

def get_api_key():
    """Truthy when any AI provider is available."""
    first = st.session_state.get("provider", "Gemini")
    own = st.session_state.get("user_key", "").strip()
    return _resolve_key("Gemini", first, own) or _resolve_key("Groq", first, own)

def _is_quota(error):
    return "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error)

def _ask_groq(prompt, key):
    reply = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": _secret("GROQ_MODEL", "openai/gpt-oss-20b"),
              "messages": [{"role": "user", "content": prompt}],
              "temperature": 0},
        timeout=30)
    if reply.status_code != 200:
        raise RuntimeError(f"Groq error {reply.status_code}: {reply.text[:300]}")
    return reply.json()["choices"][0]["message"]["content"].strip()

def _ask_gemini(prompt, key):
    client = genai.Client(
        api_key=key, http_options=types.HttpOptions(timeout=30000))
    models = [_secret("GEMINI_MODEL", DEFAULT_MODEL)]
    fallback = _secret("GEMINI_FALLBACK_MODEL")
    if fallback:
        models.append(fallback)
    last_error = None
    for model in models:
        for attempt in range(2):
            try:
                reply = client.models.generate_content(model=model, contents=prompt)
                return reply.text.strip()
            except Exception as error:
                last_error = error
                if _is_quota(error):
                    break  # quota used up on this model, try the next one
                time.sleep(2)
    raise last_error

# The provider and pasted key are arguments, so changing them never returns
# an answer that was cached for a different key.
@st.cache_data(show_spinner=False)
def _ask_cached(prompt, first, own):
    last_error = None
    for provider in (first, "Groq" if first == "Gemini" else "Gemini"):
        key = _resolve_key(provider, first, own)
        if not key:
            continue
        try:
            if provider == "Groq":
                return _ask_groq(prompt, key)
            return _ask_gemini(prompt, key)
        except Exception as error:
            last_error = error
    if last_error is None:
        raise ValueError("No API key found. Choose a provider and paste a "
                         "free key in the sidebar.")
    raise last_error

def ask_gemini(prompt):
    """Ask the AI: the provider chosen in the sidebar first, then the other one."""
    return _ask_cached(prompt,
                       st.session_state.get("provider", "Gemini"),
                       st.session_state.get("user_key", "").strip())

def run_sql(df, sql):
    # only allow one read-only query
    statements = duckdb.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only SELECT queries are allowed.")
    # stop the query from reading files on your PC
    con = duckdb.connect(config={"enable_external_access": False})
    con.register("sales", df)
    return con.execute(sql).df().round(2)

def _rules(df, hint=""):
    if REQUIRED.issubset(df.columns):
        return ("Table sales has one row per order item. Sales means SUM(price). "
                "Exclude order_status canceled and unavailable unless the question "
                "says otherwise. Count orders with COUNT(DISTINCT order_id). "
                "order_date is text like 2017-09-13; use CAST(order_date AS DATE) "
                "for date logic.")
    base = ("Use only the columns listed. Columns holding dates as text can be "
            "converted with TRY_CAST(column AS DATE). Wrap column names that "
            "contain spaces or symbols in double quotes.")
    return f"{base} {hint}".strip()

def _answer(df, question, explain, sql=None, hint=""):
    if sql is None:
        sql = ask_gemini(f"""Write one DuckDB SELECT query for this question.
Table: sales
Columns:
{df.dtypes.to_string()}
Example rows:
{df.head(3).to_csv(index=False)}
Rules: {_rules(df, hint)}
Return only the SQL.
Question: {question}""")
        sql = sql.replace("```sql", "").replace("```", "").strip()
    result = run_sql(df, sql)
    answer = ""
    if explain:
        answer = ask_gemini(f"""Answer in 2 sentences, using only these results.
Question: {question}
SQL: {sql}
First rows of the result:
{result.head(20).to_csv(index=False)}""")
    return {"question": question, "sql": sql, "result": result, "answer": answer}

def ask_section(df, mapping=None):
    st.subheader("Ask your data")
    signature = tuple(df.columns)
    if st.session_state.get("history_sig") != signature:
        st.session_state["history"] = []        # new file, start a fresh history
        st.session_state["history_sig"] = signature

    olist = REQUIRED.issubset(df.columns)
    if olist:
        samples, hint = SAMPLES, ""
    elif mapping:
        samples, hint = dict(suggestions(df, mapping)), describe(mapping)
    else:
        samples, hint = {}, ""

    clicked = None
    if samples:
        st.caption("Suggested questions (instant, no AI needed):")
        cols = st.columns(2)
        for i, q in enumerate(samples):
            if cols[i % 2].button(q, key=f"sample{i}"):
                clicked = q

    has_key = bool(get_api_key())
    if has_key:
        explain = st.checkbox("Also write a short explanation (uses an extra AI request)")
    else:
        explain = False
        st.info("To ask your own questions, choose a provider and paste a free "
                "API key in the sidebar.")

    with st.form("ask"):
        typed = st.text_input("Or type your own question")
        submitted = st.form_submit_button("Ask")
    question = clicked or (typed if submitted and typed else None)

    if question:
        try:
            with st.spinner("Thinking..."):
                item = _answer(df, question, explain,
                               samples[clicked] if clicked else None, hint)
            st.session_state["history"].insert(0, item)
        except Exception as error:
            st.error(f"Something went wrong: {error}")

    history = st.session_state["history"]
    if history:
        st.markdown("---")
        if st.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()
    for i, item in enumerate(history[:8]):
        with st.expander(item["question"], expanded=(i == 0)):
            st.code(item["sql"], language="sql")
            st.dataframe(item["result"])
            if item["answer"]:
                st.write(item["answer"])
            st.download_button("Download result (CSV)",
                               item["result"].to_csv(index=False),
                               file_name=f"result_{i + 1}.csv", mime="text/csv",
                               key=f"download{i}")