import time
import duckdb
import streamlit as st
from google import genai

def ask_gemini(prompt):
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    models = [st.secrets["GEMINI_MODEL"]]
    if "GEMINI_FALLBACK_MODEL" in st.secrets:
        models.append(st.secrets["GEMINI_FALLBACK_MODEL"])
    last_error = None
    for model in models:
        for attempt in range(3):
            try:
                reply = client.models.generate_content(model=model, contents=prompt)
                return reply.text.strip()
            except Exception as error:
                last_error = error
                time.sleep(2 * (attempt + 1))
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

def ask_section(df):
    st.subheader("Ask your data")
    with st.form("ask"):
        question = st.text_input("Your question")
        submitted = st.form_submit_button("Ask")
    if not (submitted and question):
        return
    try:
        sql = ask_gemini(f"""Write one DuckDB SELECT query for this question.
Table: sales
Columns:
{df.dtypes.to_string()}
Sales means SUM(price). Exclude order_status canceled and unavailable.
Return only the SQL.
Question: {question}""")
        sql = sql.replace("```sql", "").replace("```", "").strip()
        st.code(sql, language="sql")
        result = run_sql(df, sql)
        st.dataframe(result)
        st.write(ask_gemini(f"""Answer in 2 sentences, using only these results.
Question: {question}
SQL: {sql}
First rows of the result:
{result.head(20).to_csv(index=False)}"""))
    except Exception as error:
        st.error(f"Something went wrong: {error}")
