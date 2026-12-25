import time

import pandas as pd
import streamlit as st
from ai import OK, REQUIRED, _answer, get_api_key, run_sql, verdict_of
from suggest import describe, suggestions

# hand-written questions + reference SQL for the Olist sales file
TESTS = [
    ("Which 5 categories have the highest sales?",
     f"SELECT category, SUM(price) FROM sales WHERE {OK} "
     "GROUP BY category ORDER BY 2 DESC LIMIT 5"),
    ("What is the total sales for each customer state?",
     f"SELECT customer_state, SUM(price) FROM sales WHERE {OK} GROUP BY customer_state"),
    ("What were the total sales in 2017?",
     f"SELECT SUM(price) FROM sales WHERE {OK} "
     "AND CAST(order_date AS DATE) BETWEEN DATE '2017-01-01' AND DATE '2017-12-31'"),
    ("How many orders were delivered?",
     "SELECT COUNT(DISTINCT order_id) FROM sales WHERE order_status = 'delivered'"),
    ("What is the average price in the watches_gifts category?",
     f"SELECT AVG(price) FROM sales WHERE category = 'watches_gifts' AND {OK}"),
    ("How many orders were placed in 2018?",
     f"SELECT COUNT(DISTINCT order_id) FROM sales WHERE {OK} "
     "AND CAST(order_date AS DATE) BETWEEN DATE '2018-01-01' AND DATE '2018-12-31'"),
    ("Which city has the most orders?",
     f"SELECT customer_city, COUNT(DISTINCT order_id) FROM sales WHERE {OK} "
     "GROUP BY customer_city ORDER BY 2 DESC LIMIT 1"),
    ("What is the average freight value for each customer state?",
     f"SELECT customer_state, AVG(freight_value) FROM sales WHERE {OK} "
     "GROUP BY customer_state"),
]

LABELS = {"correct": "✅ Correct", "wrong": "❌ Wrong", None: "⏳ Not checked yet"}

def _norm(frame):
    rows = []
    for row in frame.itertuples(index=False):
        rows.append(tuple(str(round(v, 2)) if isinstance(v, float) else str(v)
                          for v in row))
    return sorted(rows)

def _is_quota(error):
    return "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error)

def _try_answer(df, question, hint):
    last = None
    for attempt in range(2):
        try:
            return _answer(df, question, False, None, hint)
        except Exception as error:
            last = error
            if _is_quota(error):
                break
            time.sleep(3)
    raise last

def my_questions_section():
    st.subheader("Accuracy on your own questions")
    st.caption("Typed questions you asked in the Ask AI tab. Suggested questions "
               "are left out because they run stored SQL, not the AI. Mark each "
               "answer ✅ or ❌ there, or type the value you expect, and the "
               "score appears here.")
    items = [i for i in st.session_state.get("history", []) if i.get("ai")]
    if not items:
        st.info("No typed questions yet. Ask one in the Ask AI tab, then check "
                "the answer there.")
        return
    verdicts = [verdict_of(i) for i in items]
    correct, wrong = verdicts.count("correct"), verdicts.count("wrong")
    a, b, c = st.columns(3)
    a.metric("Correct", f"{correct} of {correct + wrong} checked")
    b.metric("Wrong", wrong)
    c.metric("Not checked yet", verdicts.count(None))
    table = pd.DataFrame({
        "Question": [i["question"] for i in items],
        "Status": [LABELS[v] for v in verdicts],
        "Expected value": [i.get("expected") or "" for i in items],
        "SQL": [i["sql"] for i in items]})
    st.dataframe(table, hide_index=True)
    st.download_button("Download my results (CSV)", table.to_csv(index=False),
                       file_name="my_questions_accuracy.csv", mime="text/csv")
    st.caption("This score comes from your own checks, so it is only as reliable "
               "as those checks. The history holds the last "
               "12 questions of this session.")

def _builtin_tests(df, mapping):
    olist = REQUIRED.issubset(df.columns) and \
        {"freight_value", "customer_city"}.issubset(df.columns)
    if olist:
        tests, hint = TESTS, ""
        st.caption("Hand-written reference queries for the Olist sales file. "
                   "Row order is ignored. Questions that fail because of API "
                   "errors are not scored. This runs only when you click the button.")
    elif mapping:
        tests, hint = suggestions(df, mapping), describe(mapping)
        st.caption("Questions and reference queries are generated automatically "
                   "from your column mapping. They are simple aggregates, so "
                   "report them separately from hand-written tests. Row order "
                   "is ignored. Questions that fail because of API errors are "
                   "not scored. This runs only when you click the button.")
    else:
        st.info("Set up your columns in the 'Setup & quality' tab first.")
        return
    if not get_api_key():
        st.info("Paste a Gemini or Groq API key in the sidebar to run the test.")
        return

    key = f"eval_{abs(hash(tuple(df.columns)))}"
    if st.button(f"Run accuracy test ({len(tests)} questions)"):
        rows, bar = [], st.progress(0)
        stopped = False
        for i, (question, gold_sql) in enumerate(tests):
            base = {"Question": question, "Reference SQL": gold_sql,
                    "Expected": None, "AI SQL": "", "AI result": None, "Error": ""}
            try:
                base["Expected"] = run_sql(df, gold_sql)
            except Exception as error:
                rows.append({**base, "Status": "error",
                             "Error": f"Reference query failed: {str(error)[:200]}"})
                continue
            if stopped:
                rows.append({**base, "Status": "error",
                             "Error": "Not run: quota used up earlier in this test."})
                continue
            try:
                item = _try_answer(df, question, hint)
                correct = _norm(item["result"]) == _norm(base["Expected"])
                rows.append({**base, "Status": "correct" if correct else "wrong",
                             "AI SQL": item["sql"], "AI result": item["result"]})
            except Exception as error:
                rows.append({**base, "Status": "error", "Error": str(error)[:300]})
                if _is_quota(error):
                    stopped = True
                    st.warning("Daily quota used up, so the remaining questions were skipped.")
            bar.progress((i + 1) / len(tests))
        st.session_state[key] = rows

    rows = st.session_state.get(key)
    if not rows:
        return
    correct = sum(r["Status"] == "correct" for r in rows)
    wrong = sum(r["Status"] == "wrong" for r in rows)
    errors = sum(r["Status"] == "error" for r in rows)
    st.metric("Correct answers", f"{correct} of {correct + wrong} answered")
    if errors:
        st.warning(f"{errors} question(s) got no answer because of errors. "
                   "Click Run accuracy test again later to retry them; "
                   "answers already received are remembered.")
    labels = {"correct": "✅ Correct", "wrong": "❌ Wrong", "error": "⚠️ Not answered"}
    summary = pd.DataFrame({
        "Question": [r["Question"] for r in rows],
        "Result": [labels[r["Status"]] for r in rows]})
    st.dataframe(summary, hide_index=True)
    st.download_button("Download test results (CSV)",
                       summary.to_csv(index=False), file_name="accuracy_test.csv",
                       mime="text/csv")
    for r in rows:
        if r["Status"] != "correct":
            with st.expander(f"{labels[r['Status']]}: {r['Question']}"):
                if r["Error"]:
                    st.error(r["Error"])
                st.write("AI SQL")
                st.code(r["AI SQL"] or "(none)", language="sql")
                st.write("Reference SQL")
                st.code(r["Reference SQL"], language="sql")
                if r["Expected"] is not None:
                    st.write("Expected result")
                    st.dataframe(r["Expected"])
                if r["AI result"] is not None:
                    st.write("AI result")
                    st.dataframe(r["AI result"])

def evaluate_section(df, mapping=None):
    my_questions_section()
    st.divider()
    with st.expander("Built-in test set (runs only when you click its button)"):
        _builtin_tests(df, mapping)