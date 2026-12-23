import time
import duckdb
import streamlit as st
from google import genai
from google.genai import types

DEFAULT_MODEL = "gemini-4-hydrogen"
OK = "order_status NOT IN ('canceled', 'unavailable')"

# stored SQL: these four questions run without any AI request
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

def get_api_key():
    own = st.session_state.get("user_key", "").strip()
    return own or _secret("GEMINI_API_KEY")

@st.cache_data(show_spinner=False)
def ask_gemini(prompt):
    key = get_api_key()
    if not key:
        raise ValueError("No API key found. Paste your own free Gemini key "
                         "in the sidebar to ask your own questions.")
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
                if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
                    break  # quota used up on this model, try the next one
                time.sleep(2)
    raise last_error

def run_sql(df, sql):
    # only allow one read-only query
    statements = duckdb.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only SELECT queries are allowed.")
    # stop the query from reading files on your PC
    con = duckdb.connect(config={"enable_external_access": False})
    con.register("sales", df)
    return con.execute(sql).df().round(2)

def _rules(df):
    if REQUIRED.issubset(df.columns):
        return ("Table sales has one row per order item. Sales means SUM(price). "
                "Exclude order_status canceled and unavailable unless the question "
                "says otherwise. Count orders with COUNT(DISTINCT order_id). "
                "order_date is text like 2017-09-13; use CAST(order_date AS DATE) "
                "for date logic.")
    return ("Use only the columns listed. Columns holding dates as text can be "
            "converted with TRY_CAST(column AS DATE). Wrap column names that "
            "contain spaces or symbols in double quotes.")

def _answer(df, question, explain, sql=None):
    if sql is None:
        sql = ask_gemini(f"""Write one DuckDB SELECT query for this question.
Table: sales
Columns:
{df.dtypes.to_string()}
Example rows:
{df.head(3).to_csv(index=False)}
Rules: {_rules(df)}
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

def ask_section(df):
    st.subheader("Ask your data")
    if "history" not in st.session_state:
        st.session_state["history"] = []

    clicked = None
    if REQUIRED.issubset(df.columns):
        st.caption("Instant sample questions (no AI needed):")
        cols = st.columns(2)
        for i, q in enumerate(SAMPLES):
            if cols[i % 2].button(q, key=f"sample{i}"):
                clicked = q

    has_key = bool(get_api_key())
    if has_key:
        explain = st.checkbox("Also write a short explanation (uses an extra AI request)")
    else:
        explain = False
        st.info("To ask your own questions, paste a free Gemini API key in the sidebar.")

    with st.form("ask"):
        typed = st.text_input("Or type your own question")
        submitted = st.form_submit_button("Ask")
    question = clicked or (typed if submitted and typed else None)

    if question:
        try:
            with st.spinner("Thinking..."):
                item = _answer(df, question, explain,
                               SAMPLES[clicked] if clicked else None)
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