# InsightIQ: AI-Powered Business Intelligence Assistant

**Live app:** https://insightiq-bi.streamlit.app/

Upload a sales-style CSV or Excel file, check its quality, explore a dashboard, compare forecasting models, and ask questions in plain English. The AI writes the SQL, and the app shows the query and the result so you can check it.

![Dashboard](docs/dashboard.png)

## Features
- **Setup & quality:** automatic column mapping (date, amount, category, group, ID, status) and a data-quality summary with duplicates, missing values and text-stored dates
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

## Results (measured in the app)
- **Olist text-to-SQL test:** 8 of 8 hand-written questions answered correctly in one run. Reference queries were written by me, and the questions are mostly simple single-table queries.
- **Olist forecast (20 months of data):** best model was the 3-month average, with a backtest MAPE of 8.7% on the last 6 months. The plain linear trend scored 24.7% on the same test. The seasonal models were skipped because they need at least 30 months.
- **Superstore forecast (48 months):** best model was Holt-Winters (damped trend + seasonality), with a backtest MAPE of 15.6%.
- **Superstore text-to-SQL test:** <<SUPERSTORE_ACCURACY, for example "X of Y answered correctly">>. These questions are generated automatically from the column mapping, so they are simple aggregates.

## How it works
1. The uploaded file is read with pandas, and you confirm the column mapping.
2. The dashboard, forecast and report run on the mapped columns.
3. For typed questions, Gemini or Groq writes one DuckDB `SELECT` query from the column names and sample rows.
4. The query is checked (single `SELECT` only, no file access) and run on the data in memory.
5. The SQL and result are shown next to the answer.

## Limitations
- One table at a time, and it works best on transactional data with a date and an amount column.
- AI-written SQL can be wrong, which is why the query is always shown.
- The forecast is a simple model comparison with no confidence intervals. Short histories give noisy results, and the winner can change with a different test window.
- Free AI quotas are small, so the live app needs a visitor's own API key for typed questions. Suggested questions need no key.
- Typed questions send column names, sample rows and results to the AI provider, so use only non-sensitive data.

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
```

`sample_data/sales_sample.csv` is a 5,000-row random sample of the prepared Olist data. The full Olist dataset is on Kaggle, and `prepare_data.py` joins its tables into one sales file.

## Stack
Python, Streamlit, pandas, DuckDB, Plotly, scikit-learn, statsmodels, Gemini and Groq APIs.

Built by Abhishek · [GitHub](https://github.com/Killz-100)
