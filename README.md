# InsightIQ: AI-Powered Business Intelligence Assistant

**Live app:** https://insightiq-bi.streamlit.app/

Upload a sales-style CSV or Excel file, check its quality, explore a dashboard, compare forecasting models, and ask questions in plain English. The AI writes the SQL, and the app shows the query and the result so you can check every answer.

![Dashboard](docs/dashboard.png)

## Features
- **Setup & quality:** automatic column mapping (date, amount, category, group, ID, status, currency) and a data-quality summary with duplicates, missing values and text-stored dates
- **Dashboard:** KPIs, monthly trend and top categories and groups, with date, group and category filters
- **Forecast:** compares several models on a 6-month backtest and uses the best one for a 3-month forecast
- **Ask AI:** suggested questions run instantly with no AI; typed questions are turned into DuckDB SQL by Gemini or Groq
- **Report:** one-click HTML business report
- **Accuracy test:** the AI's answers are compared with reference queries

![Forecast](docs/forecast.png)
![Ask AI](docs/ask-ai.png)

## Tested on
| Dataset | Rows | Notes |
|---|---|---|
| Olist Brazilian e-commerce | 112,650 order items | Main dataset |
| Sample Superstore (US retail) | 9,994 | Different columns and currency, used to test the column mapping |
| Small messy CSV | 4 | Semicolon-separated, day-first dates, amounts like "$1,200.50" and "(150.00)" |

## Results (measured in the app)
- **Olist text-to-SQL test:** 8 of 8 hand-written questions answered correctly in one run. The reference queries were written by me, and the questions are mostly simple single-table queries.
- **Superstore text-to-SQL test:** 8 of 8 auto-generated aggregate questions answered correctly in one run (Groq). These are simple single-table aggregates built from the column mapping, so this is a sanity check, not a measure of real-world accuracy.
- **Olist forecast (20 months of data):** best model was the 3-month average, with a backtest MAPE of 8.7% on the last 6 months. The plain linear trend scored 24.7% on the same test. The seasonal models were skipped because they need at least 30 months.
- **Superstore forecast (48 months):** best model was Holt-Winters (damped trend + seasonality), with a backtest MAPE of 15.6%.

## How it works
1. The uploaded file is read with pandas, and you confirm the column mapping.
2. The dashboard, forecast and report run on the mapped columns.
3. For typed questions, Gemini or Groq writes one DuckDB `SELECT` query from the column names and sample rows.
4. The query is checked (a single `SELECT` only, no file access) and run on the data in memory.
5. The SQL and the result are shown next to the answer.

## Reliability and limits
- **Built for non-confidential data.** Typed questions send column names, sample rows and results to the AI provider, and uploaded files are processed on the host. InsightIQ does not save uploaded files to disk or a database. Don't upload confidential data to the public demo.
- **Messy files:** reads semicolon and tab-separated CSVs, handles different text encodings, converts text amounts like "$1,200.50" and "(150.00)", fixes duplicate column names, accepts files up to 50 MB and loads the first 500,000 rows.
- **Failures stay contained:** each tab fails on its own with a clear message instead of crashing the app, and an unreadable file shows an error.
- **AI safeguards:** a failed SQL query is corrected once automatically, empty results are flagged, questions are limited to 300 characters, and query results are capped at 5,000 rows. If a built-in key is configured, it has per-session and daily limits.
- **No logins, permissions or audit logs.** This is a free prototype, not an enterprise deployment.

## Limitations
- One table at a time, and it works best on transactional data with a date and an amount column.
- AI-written SQL can be wrong, which is why the query is always shown.
- The forecast is a simple model comparison with no confidence intervals. Short histories give noisy results, and the winner can change with a different test window.
- The accuracy tests are small and use simple questions, so they are sanity checks, not proof of reliability on real business questions.
- Free AI quotas are small. Suggested questions need no key, and typed questions need a free Gemini or Groq key pasted in the sidebar (unless the demo's shared allowance is still available).
- The free host may put the app to sleep after inactivity, so the first load can take a moment.

## Run it locally
```bash
git clone https://github.com/Killz-100/insightiq.git
cd insightiq
python -m venv .venv
.venv\Scripts\activate      # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Optional built-in AI keys go in `.streamlit/secrets.toml`, which is git-ignored:
```toml
GEMINI_API_KEY = "your-key"
GEMINI_MODEL = "model-code"
GROQ_API_KEY = "your-key"
GROQ_MODEL = "model-code"
DAILY_AI_LIMIT = 30
SESSION_AI_LIMIT = 8
```

`sample_data/sales_sample.csv` is a 5,000-row random sample of the prepared Olist data. The full Olist dataset is on Kaggle, and `prepare_data.py` joins its tables into one sales file.

## Stack
Python, Streamlit, pandas, DuckDB, Plotly, scikit-learn, statsmodels, Gemini and Groq APIs.

Built by Abhi · [GitHub](https://github.com/Killz-100)