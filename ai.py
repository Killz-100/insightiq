import datetime
import threading
import time

import duckdb
import requests
import streamlit as st
from google import genai
from google.genai import types

from charts import CHART_TYPES, chart_columns, default_type, make_chart
from suggest import describe, suggestions

DEFAULT_MODEL = "gemini-4-hydrogen"
OK = "order_status NOT IN ('canceled', 'unavailable')"
MAX_QUESTION_CHARS = 300
MAX_RESULT_ROWS = 5000
HISTORY_LIMIT = 12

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

class AIUnavailable(Exception):
    """The AI cannot be used right now (limit reached, no key...)."""

def _secret(name, default=""):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default

def _int_secret(name, default):
    try:
        return int(_secret(name, default))
    except (TypeError, ValueError):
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

@st.cache_resource
def _budget():
    return {"day": None, "count": 0, "lock": threading.Lock()}

def _spend_builtin():
    """Count one call of the built-in key against the shared daily limit."""
    limit = _int_secret("DAILY_AI_LIMIT", 40)
    state = _budget()
    today = datetime.date.today()
    with state["lock"]:
        if state["day"] != today:
            state["day"], state["count"] = today, 0
        if state["count"] >= limit:
            return False
        state["count"] += 1
        return True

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
        builtin = not (own and provider == first)
        if builtin and not _spend_builtin():
            last_error = AIUnavailable(
                "The shared daily AI limit for this demo has been reached. "
                "Use the suggested questions, come back tomorrow, or paste your "
                "own free API key in the sidebar.")
            continue
        try:
            if provider == "Groq":
                return _ask_groq(prompt, key)
            return _ask_gemini(prompt, key)
        except Exception as error:
            last_error = error
    if last_error is None:
        raise AIUnavailable("No API key found. Choose a provider and paste a "
                            "free key in the sidebar.")
    raise last_error

def ask_gemini(prompt):
    """Ask the AI: the provider chosen in the sidebar first, then the other one."""
    return _ask_cached(prompt,
                       st.session_state.get("provider", "Gemini"),
                       st.session_state.get("user_key", "").strip())

def _friendly(error):
    if isinstance(error, AIUnavailable):
        return str(error)
    if isinstance(error, duckdb.Error):
        return ("The AI wrote a query that does not work on this data, even "
                "after one correction. Try rephrasing the question.")
    text = str(error)
    low = text.lower()
    if "429" in text or "resource_exhausted" in low or "quota" in low:
        return ("The free AI quota is used up right now. Try a suggested "
                "question, wait and retry later, or paste your own free API "
                "key in the sidebar.")
    if "503" in text or "unavailable" in low or "overloaded" in low:
        return "The AI service is busy. Please try again in a minute."
    if "401" in text or "403" in text or "api key" in low or "api_key" in low:
        return ("The API key was rejected. Check that you pasted it correctly "
                "and chose the matching provider.")
    return ("The AI could not answer this question. Try rephrasing it or "
            "asking something simpler.")

def run_sql(df, sql):
    # only allow one read-only query
    statements = duckdb.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only SELECT queries are allowed.")
    # no file access, and a memory limit so a runaway query fails safely
    con = duckdb.connect(config={"enable_external_access": False,
                                 "memory_limit": "1GB"})
    con.register("sales", df)
    return con.execute(sql).df().round(2).head(MAX_RESULT_ROWS)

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

def _sql_prompt(df, question, hint, previous=None, error=None):
    prompt = f"""Write one DuckDB SELECT query for this question.
Table: sales
Columns:
{df.dtypes.to_string()}
Example rows:
{df.head(3).to_csv(index=False)}
Rules: {_rules(df, hint)}
Return only the SQL.
Question: {question}"""
    if previous:
        prompt += f"""

A previous attempt failed.
Previous SQL: {previous}
Error: {error}
Write a corrected query."""
    return prompt

def _clean_sql(text):
    return text.replace("```sql", "").replace("```", "").strip()

def _answer(df, question, explain, sql=None, hint=""):
    ai_written = sql is None
    repaired = False
    if ai_written:
        sql = _clean_sql(ask_gemini(_sql_prompt(df, question, hint)))
        try:
            result = run_sql(df, sql)
        except Exception as error:
            repaired = True      # one automatic repair attempt
            sql = _clean_sql(ask_gemini(
                _sql_prompt(df, question, hint, sql, str(error)[:300])))
            result = run_sql(df, sql)
    else:
        result = run_sql(df, sql)

    notes = []
    if repaired:
        notes.append("The first query failed, so the AI corrected it once.")
    if result.empty:
        notes.append("The query ran but returned no rows. Check the question, "
                     "the filters or the spelling of values.")
    if len(result) >= MAX_RESULT_ROWS:
        notes.append(f"Showing only the first {MAX_RESULT_ROWS:,} rows.")
    answer = ""
    if explain and not result.empty:
        answer = ask_gemini(f"""Answer in 2 sentences, using only these results.
Question: {question}
SQL: {sql}
First rows of the result:
{result.head(20).to_csv(index=False)}""")
    return {"question": question, "sql": sql, "result": result,
            "answer": answer, "note": " ".join(notes), "ai": ai_written}

def _matches(result, expected):
    """True if the expected number or text appears in a result cell."""
    try:
        target = float(expected.strip().replace(",", ""))
    except ValueError:
        target = None
    for value in result.to_numpy().ravel():
        if target is not None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if abs(number - target) <= max(0.01, abs(target) * 0.0001):
                return True
        elif str(value).strip().lower() == expected.strip().lower():
            return True
    return False

def verdict_of(item):
    """'correct', 'wrong' or None (not checked yet) for one answered question."""
    expected = (item.get("expected") or "").strip()
    if expected:
        return "correct" if _matches(item["result"], expected) else "wrong"
    return item.get("verdict")

_STATUS = {"correct": "✅ Correct", "wrong": "❌ Wrong", None: "⏳ Not checked yet"}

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

    own = st.session_state.get("user_key", "").strip()
    builtin = bool(_secret("GEMINI_API_KEY") or _secret("GROQ_API_KEY"))
    session_limit = _int_secret("SESSION_AI_LIMIT", 10)
    used = st.session_state.get("builtin_typed", 0)

    if get_api_key():
        explain = st.checkbox("Also write a short explanation (uses an extra AI request)")
        if builtin and not own:
            st.caption(f"{max(session_limit - used, 0)} free typed questions left in "
                       "this session. Paste your own free key in the sidebar for more.")
    else:
        explain = False
        st.info("To ask your own questions, choose a provider and paste a free "
                "API key in the sidebar.")

    with st.form("ask"):
        typed = st.text_input("Or type your own question")
        submitted = st.form_submit_button("Ask")
    typed = typed.strip()
    question = clicked or (typed if submitted and typed else None)

    if question:
        counts = clicked is None and builtin and not own
        if len(question) > MAX_QUESTION_CHARS:
            st.warning(f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        elif counts and used >= session_limit:
            st.warning("You have used the free typed questions for this session. "
                       "Paste your own free API key in the sidebar to continue, "
                       "or use the suggested questions.")
        else:
            if counts:
                st.session_state["builtin_typed"] = used + 1
            try:
                with st.spinner("Thinking..."):
                    item = _answer(df, question, explain,
                                   samples[clicked] if clicked else None, hint)
                st.session_state["qid"] = st.session_state.get("qid", 0) + 1
                item["id"] = st.session_state["qid"]
                history = st.session_state["history"]
                history.insert(0, item)
                del history[HISTORY_LIMIT:]
            except Exception as error:
                st.error(_friendly(error))
                with st.expander("Technical details"):
                    st.code(str(error)[:1000])

    history = st.session_state["history"]
    if history:
        st.markdown("---")
        if st.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()
    for i, item in enumerate(history):
        with st.expander(item["question"], expanded=(i == 0)):
            if item.get("note"):
                st.warning(item["note"])
            st.code(item["sql"], language="sql")
            st.dataframe(item["result"])
            if chart_columns(item["result"]):
                kind = st.radio(
                    "Chart", CHART_TYPES, horizontal=True, key=f"chart_{item['id']}",
                    index=CHART_TYPES.index(default_type(item["result"], item["question"])))
                figure = make_chart(item["result"], kind)
                if figure is not None:
                    st.plotly_chart(figure, key=f"fig_{item['id']}")
                    if len(item["result"]) > (10 if kind == "Pie" else 30):
                        st.caption("The chart shows only the first rows of the result.")
                elif kind == "Pie":
                    st.caption("A pie chart cannot show negative values.")
            if item["answer"]:
                st.write(item["answer"])
            if item.get("ai"):
                st.markdown("**Check this answer** against your own calculation:")
                item["expected"] = st.text_input(
                    "Expected value (optional: a number or text that should "
                    "appear in the result)",
                    value=item.get("expected", ""), key=f"exp_{item['id']}")
                b1, b2, b3 = st.columns(3)
                if b1.button("✅ Correct", key=f"ok_{item['id']}"):
                    item["verdict"] = "correct"
                if b2.button("❌ Wrong", key=f"bad_{item['id']}"):
                    item["verdict"] = "wrong"
                if b3.button("Reset check", key=f"reset_{item['id']}"):
                    item["verdict"] = None
                    item["expected"] = ""
                st.caption(f"Status: {_STATUS[verdict_of(item)]}")
            st.download_button("Download result (CSV)",
                               item["result"].to_csv(index=False),
                               file_name=f"result_{item['id']}.csv", mime="text/csv",
                               key=f"download{item['id']}")