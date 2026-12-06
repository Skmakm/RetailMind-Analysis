# RetailMind 🔮: Advanced Retail Analytics Dashboard

![CI](https://github.com/Skmakm/RetailMind-Analysis/actions/workflows/ci.yml/badge.svg)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://retailmind-analysisgit-netmqjqrwuxgvbziklznco.streamlit.app/)

**🚀 Live demo: [retailmind-analysisgit-netmqjqrwuxgvbziklznco.streamlit.app](https://retailmind-analysisgit-netmqjqrwuxgvbziklznco.streamlit.app/)** (opens on a sample dataset, no upload needed; first load after idle can take about 30 s while the app wakes up)

<p align="center">
  <img src="images/Dashboard1.png" alt="Dashboard 1" width="700">
</p>
<p align="center">
  <em>Dashboard 1: Sales Overview</em>
</p>

<p align="center">
  <img src="images/dashboard2.png" alt="Dashboard 2" width="700">
</p>
<p align="center">
  <em>Dashboard 2: Customer Analytics</em>
</p>

**RetailMind** is a powerful, interactive web application built with **Streamlit** that provides a comprehensive suite of tools for analyzing retail sales data.  
This dashboard empowers users to move beyond simple sales tracking and uncover deep insights into customer behavior, predict future trends, and make data-driven decisions to boost profitability and customer retention.

From high-level sales overviews to granular, predictive customer analytics, RetailMind transforms raw transactional data into actionable intelligence.

---

## ✨ Features
The dashboard is organized into several analytical tabs, each providing a unique perspective on your data:

- **📊 Sales Overview**  
  Get a bird's-eye view of your business with KPIs like **Total Sales, Total Orders, and Unique Customers**.  
  Visualize sales trends over time and identify top-performing products and countries.

- **🎯 RFM Segmentation**  
  Automatically segment your customers using the **RFM (Recency, Frequency, Monetary)** model.  
  Identify your *Champions*, *Loyal Customers*, and customers who are *At Risk* to tailor marketing strategies.

- **🔄 Cohort Retention Analysis**  
  Visualize customer loyalty with a **retention heatmap**.  
  Understand how well you're retaining customers over time, cohort by cohort.

- **🔮 Predictive CLV (Customer Lifetime Value)**  
  Forecast the future with **BG/NBD and Gamma-Gamma models**.  
  Predict 12-month CLV for each repeat customer. A 90-day calibration/holdout backtest compares the model with a naive spend-rate baseline. On the sample data, per-customer error is **25% lower** (MAE £558 vs £743), but ranking quality is about the same (top-20% revenue capture 66.3% vs 66.1%). The model **under-predicts total spend by 37%** because the holdout includes the pre-Christmas peak and BG/NBD has no seasonality.

- **🛒 Product Affinity Analysis**  
  Uncover hidden buying patterns with **Market Basket Analysis**.  
  Discover which products are frequently purchased together to optimize cross-selling.

- **📈 12-Week Sales Forecast**  
  Weekly sales are backtested on the last 8 weeks across a naive baseline, **SARIMA** and **Holt's linear trend**; the model with the lowest MAPE forecasts the next 12 weeks with a 95% interval (on the sample data: Holt, 8.2% MAPE vs 13.3% for naive).

- **💔 Churn Prediction**  
  A **time-based churn label** (no purchase in the 90 days after a cutoff) avoids label leakage. Features use only pre-cutoff data, and a scaled **logistic regression** is evaluated on a hold-out set (on the sample data: ROC-AUC 0.74 vs 0.67 for a recency-only baseline, 69% precision in the top-risk decile).

---

## 📋 Data

The app opens on a **bundled sample**: the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, Sain & Guo, 2012; CC BY 4.0). It holds 541,909 transactions from a UK online gift retailer, Dec 2010 to Dec 2011, stored as `data/online_retail.parquet` (3 MB instead of a 45 MB CSV).

To analyse your own data, choose **Upload CSV** in the sidebar. The file needs these columns:

- **InvoiceNo**: Unique identifier for each transaction  
- **StockCode**: Unique identifier for each product  
- **Description**: Product name  
- **Quantity**: Number of items sold per transaction  
- **InvoiceDate**: Date & time of transaction (e.g., `MM/DD/YYYY HH:MM`)  
- **UnitPrice**: Price of a single unit  
- **CustomerID**: Unique identifier for each customer  
- **Country**: Country of purchase  

---

## 🚀 How to Run Locally

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Skmakm/RetailMind-Analysis.git
cd RetailMind-Analysis
make install   # uv sync: creates .venv from uv.lock
make run       # streamlit run app.py
```

Without uv: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && streamlit run app.py`

### Development

```bash
make test           # unit tests + end-to-end Streamlit smoke test
make lint           # ruff lint + format check
make format         # auto-fix lint and formatting
make requirements   # regenerate requirements.txt from uv.lock
uv run pre-commit install   # run ruff on every commit
```

CI (GitHub Actions) runs lint, format check, a `requirements.txt`/lockfile consistency check and the test suite on every push and pull request.

### Project Structure

```
app.py               Streamlit UI only
data/                Bundled sample dataset (Parquet)
analytics.py         Cleaning, RFM, cohorts, CLV, market basket, forecast, churn (no Streamlit imports)
tests/               pytest unit tests + Streamlit AppTest smoke test
pyproject.toml       Dependencies and tool config (uv.lock pins exact versions)
requirements.txt     Generated from uv.lock for hosts like Streamlit Community Cloud
```

## ☁️ Deployment

The app runs on **Streamlit Community Cloud** with no extra configuration:

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app**.
2. Pick this repository, branch `main`, main file `app.py`. Under *Advanced settings*, choose Python **3.11**.
3. Deploy. Dependencies install from the lockfile-generated `requirements.txt`.

**Performance notes:** only the selected section is computed, so a filter change takes about 0.1–0.3 s. The default view loads in under 1 s. The slowest step, FP-Growth for Product Affinity (about 4 s and 300 MB), is precomputed for the unfiltered sample (`data/sample_rules.parquet`, regenerated by `scripts/precompute_rules.py`; a test checks it is current) and runs live only for custom filters. Each analysis keeps cached results for its 10 most recent filter combinations. Basket analysis needs at least 100 invoices, and an itemset must appear in at least 5 of them, which stops tiny selections (e.g. a single small country) from blowing up combinatorially.

## 🛠️ Key Technologies & Libraries

| Technology / Library | Purpose |
|---------------------|---------|
| **Streamlit**       | Interactive web application framework |
| **Pandas**          | Data manipulation and analysis |
| **Plotly Express**  | Interactive data visualizations |
| **Lifetimes**       | Customer Lifetime Value (CLV) modeling |
| **MLxtend**         | Market Basket Analysis (Association Rules) |
| **Statsmodels**     | Time-series forecasting (SARIMA, Holt) |
| **Scikit-learn**    | Churn prediction modeling (Logistic Regression) |
