import logging
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics as an

SAMPLE_DATA = Path(__file__).parent / "data" / "online_retail.parquet"
SAMPLE_RULES = Path(__file__).parent / "data" / "sample_rules.parquet"  # scripts/precompute_rules.py
MAX_CACHED_FILTERS = 10  # results kept per analysis; bounds memory as users try filter combinations

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("retailmind")

st.set_page_config(page_title="RetailMind Analysis", page_icon="🔮", layout="wide")

st.markdown(
    """
<style>
    .kpi-card {
        background-color: #1a1a1a;
        padding: 1.5rem;
        border-radius: 10px;
        border: 1px solid #2e2e2e;
        text-align: center;
    }
    .kpi-card h3 { margin: 0; font-size: 1.2rem; color: #a0a0a0; }
    .kpi-card p { margin: 0; font-size: 2.5rem; font-weight: bold; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- cached wrappers
@st.cache_data(max_entries=MAX_CACHED_FILTERS)
def convert_df_to_csv(df):
    return df.to_csv(index=False).encode("utf-8")


@st.cache_data(max_entries=3)
def load_and_clean_data(uploaded_file):
    raw = pd.read_csv(uploaded_file, encoding="ISO-8859-1", dtype={"InvoiceNo": str, "StockCode": str})
    return an.clean_transactions(raw)


@st.cache_resource(show_spinner="Loading sample dataset...")
def load_sample_data():
    # cache_resource: one shared copy for all sessions instead of an unpickled copy per rerun.
    # The app only reads this frame (filtering creates new frames), so sharing is safe.
    return an.clean_transactions(pd.read_parquet(SAMPLE_DATA))


@st.cache_resource
def load_sample_rules():
    return an.rules_from_frame(pd.read_parquet(SAMPLE_RULES))


@st.cache_data(max_entries=MAX_CACHED_FILTERS)
def cached_rfm(df):
    return an.compute_rfm(df)


@st.cache_data(max_entries=MAX_CACHED_FILTERS)
def cached_retention(df):
    return an.compute_retention(df)


@st.cache_data(max_entries=MAX_CACHED_FILTERS)
def cached_clv(df):
    return an.predict_clv(df)


@st.cache_data(show_spinner="Backtesting CLV model...", max_entries=MAX_CACHED_FILTERS)
def cached_clv_validation(df):
    return an.validate_clv(df)


@st.cache_data(show_spinner="Mining association rules...", max_entries=MAX_CACHED_FILTERS)
def cached_rules(df):
    return an.compute_association_rules(df)


@st.cache_data(show_spinner="Backtesting forecast models...", max_entries=MAX_CACHED_FILTERS)
def cached_forecast(df):
    return an.forecast_sales(df)


@st.cache_data(show_spinner="Training churn model...", max_entries=MAX_CACHED_FILTERS)
def cached_churn(df):
    return an.predict_churn(df)


def kpi(col, label, value):
    col.markdown(f'<div class="kpi-card"><h3>{label}</h3><p>{value}</p></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- upload
st.title("RetailMind Analysis")
st.markdown("---")

st.sidebar.header("Data")
source = st.sidebar.radio(
    "Data source",
    ["Sample dataset", "Upload CSV"],
    help="The sample is the UCI Online Retail dataset: a UK online gift retailer, Dec 2010 to Dec 2011.",
)

if source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload your CSV file", type="csv")
    if uploaded_file is None:
        st.header("Upload your sales data 🔮")
        st.info("Upload a CSV in the sidebar, or switch the data source back to the sample dataset.")
        with st.expander("Required data format", expanded=True):
            st.write("""
            Your CSV file should contain the following columns:
            - **InvoiceNo**: Unique identifier for each transaction (cancellations start with "C").
            - **StockCode**: Unique identifier for each product.
            - **Description**: The name of the product.
            - **Quantity**: The number of items sold in the transaction.
            - **InvoiceDate**: The date and time of the transaction (e.g., `MM/DD/YYYY HH:MM`).
            - **UnitPrice**: The price of a single item.
            - **CustomerID**: A unique identifier for each customer.
            - **Country**: The country where the transaction occurred.
            """)
        st.stop()
    try:
        df, clean_report = load_and_clean_data(uploaded_file)
    except an.DataValidationError as e:
        st.error(str(e))
        st.stop()
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as e:
        logger.exception("Failed to read uploaded file")
        st.error(f"Could not read the file: {e}")
        st.stop()
else:
    df, clean_report = load_sample_data()
    st.caption(
        "Showing the **UCI Online Retail** sample dataset (UK online gift retailer, Dec 2010 to Dec 2011). "
        "Switch to *Upload CSV* in the sidebar to analyse your own data."
    )

if df.empty:
    st.error("No valid transactions remain after cleaning. Please check the file.")
    st.stop()

with st.sidebar.expander("Data cleaning report"):
    st.write(
        {
            "Raw rows": clean_report["raw_rows"],
            "Missing CustomerID": clean_report["missing_customer"],
            "Cancellation rows": clean_report["cancellations"],
            "Purchases later cancelled": clean_report["cancelled_purchases"],
            "Non-positive qty/price": clean_report["invalid_qty_or_price"],
            "Duplicate rows": clean_report["duplicates"],
            "Unparseable dates": clean_report["bad_dates"],
            "Clean rows": clean_report["clean_rows"],
        }
    )

# ---------------------------------------------------------------- filters
currencies = ["£", "$", "€", "₹"]
cur = st.sidebar.selectbox(
    "Currency symbol",
    currencies,
    index=0 if source == "Sample dataset" else 1,
    help="Display only: amounts are not converted. The sample dataset is in GBP (£).",
)

st.sidebar.header("Filters")
countries = sorted(df["Country"].unique())
selected_country = st.sidebar.multiselect("Select Country", options=["All"] + countries, default="All")
country_filter = countries if (not selected_country or "All" in selected_country) else selected_country

min_date, max_date = df["InvoiceDate"].min().date(), df["InvoiceDate"].max().date()
date_range = st.sidebar.date_input(
    "Select Date Range", [min_date, max_date], min_value=min_date, max_value=max_date
)
start_date, end_date = date_range if len(date_range) == 2 else (date_range[0], date_range[0])

filtered_df = df[
    df["Country"].isin(country_filter)
    & (df["InvoiceDate"].dt.date >= start_date)
    & (df["InvoiceDate"].dt.date <= end_date)
].reset_index(drop=True)

if filtered_df.empty:
    st.warning("No data available for the selected filters. Please adjust your selection.")
    st.stop()

SECTIONS = [
    "📊 Sales Overview",
    "🎯 RFM Segmentation",
    "🔄 Cohort Retention",
    "🔮 Predictive (CLV)",
    "🛒 Product Affinity",
    "📈 Sales Forecast",
    "💔 Churn Prediction",
]
# One section at a time (instead of st.tabs, which runs every tab on every rerun), so a filter
# change only recomputes what is on screen.
section = st.radio("Section", SECTIONS, horizontal=True, key="section", label_visibility="collapsed")
st.divider()

# ---------------------------------------------------------------- sales overview
if section == SECTIONS[0]:
    st.header("Key Performance Indicators")
    c1, c2, c3 = st.columns(3)
    kpi(c1, "Total Sales", f"{cur}{filtered_df['TotalPrice'].sum():,.0f}")
    kpi(c2, "Total Orders", f"{filtered_df['InvoiceNo'].nunique():,}")
    kpi(c3, "Unique Customers", f"{filtered_df['CustomerID'].nunique():,}")
    st.divider()

    st.subheader("Geospatial Sales Distribution")
    map_data = filtered_df.groupby("Country")["TotalPrice"].sum().reset_index()
    fig_map = px.choropleth(
        map_data,
        locations="Country",
        locationmode="country names",
        color="TotalPrice",
        hover_name="Country",
        color_continuous_scale=px.colors.sequential.Plasma,
        title="Global Sales by Country",
    )
    st.plotly_chart(fig_map, use_container_width=True)
    st.divider()

    st.subheader("Sales Trends and Top Products/Countries")
    monthly = (
        filtered_df.assign(InvoiceMonth=filtered_df["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("InvoiceMonth")["TotalPrice"]
        .sum()
        .reset_index()
    )
    st.plotly_chart(
        px.line(monthly, x="InvoiceMonth", y="TotalPrice", title="Total Sales Over Time"),
        use_container_width=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        top_products = filtered_df.groupby("Description")["Quantity"].sum().nlargest(10).reset_index()
        st.plotly_chart(
            px.bar(
                top_products.sort_values("Quantity"),
                x="Quantity",
                y="Description",
                orientation="h",
                title="Top 10 Products",
            ),
            use_container_width=True,
        )
    with c2:
        country_sales = filtered_df.groupby("Country")["TotalPrice"].sum().nlargest(10).reset_index()
        st.plotly_chart(
            px.bar(
                country_sales.sort_values("TotalPrice"),
                x="TotalPrice",
                y="Country",
                orientation="h",
                title="Top 10 Countries by Sales",
            ),
            use_container_width=True,
        )

# ---------------------------------------------------------------- RFM
if section == SECTIONS[1]:
    rfm_df = cached_rfm(filtered_df)
    st.header("Customer Segmentation (RFM Analysis)")
    with st.expander("What is RFM Analysis?"):
        st.write("""
            RFM ranks customers into quartiles (1-4) on:
            - **Recency:** how recently they purchased,
            - **Frequency:** how many orders they placed,
            - **Monetary:** how much they spent.

            Segments are assigned from the R and F scores; high-value lapsed customers (F=4, M=4)
            are flagged as *Can't Lose Them*.
        """)

    segment_options = ["All Segments"] + sorted(rfm_df["Segment"].unique())
    chosen_segment = st.selectbox("Select a Segment to Drill Down", segment_options)
    if chosen_segment == "All Segments":
        rfm_display_df = rfm_df
    else:
        rfm_display_df = rfm_df[rfm_df["Segment"] == chosen_segment]

    c1, c2 = st.columns((2, 3))
    with c1:
        seg = rfm_df.groupby("Segment").agg(Customers=("Monetary", "size"), Revenue=("Monetary", "sum"))
        seg["Revenue share (%)"] = (seg["Revenue"] / seg["Revenue"].sum() * 100).round(1)
        seg = seg.sort_values("Customers").reset_index()
        st.plotly_chart(
            px.bar(
                seg,
                x="Customers",
                y="Segment",
                orientation="h",
                hover_data=["Revenue share (%)"],
                title="Customer Segment Distribution",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            px.scatter(
                rfm_display_df,
                x="Recency",
                y="Frequency",
                color="Segment",
                size="Monetary",
                size_max=40,
                hover_name=rfm_display_df.index,
                log_y=True,
                title=f"Displaying: {chosen_segment}",
            ),
            use_container_width=True,
        )

    st.subheader("Customer Data for Selected Segment")
    st.dataframe(rfm_display_df)
    st.download_button(
        "Download Data for Selected Segment",
        data=convert_df_to_csv(rfm_display_df.reset_index()),
        file_name=f"{chosen_segment}_customers.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------- cohort
if section == SECTIONS[2]:
    st.header("Customer Retention Cohort Analysis")
    with st.expander("What is Cohort Analysis?"):
        st.write("""
            Each row is an acquisition cohort (month of first purchase). Each cell shows the percentage
            of that cohort that purchased again N months later.
        """)
    retention = cached_retention(filtered_df)
    fig_cohort = go.Figure(
        data=go.Heatmap(
            z=retention.values,
            x=[f"Month {i}" for i in retention.columns],
            y=retention.index,
            colorscale="Viridis",
        )
    )
    fig_cohort.update_layout(
        title="Monthly Customer Retention Rate (%)",
        xaxis_title="Months After First Purchase",
        yaxis_title="Acquisition Month",
    )
    st.plotly_chart(fig_cohort, use_container_width=True)

# ---------------------------------------------------------------- CLV
if section == SECTIONS[3]:
    st.header("Customer Lifetime Value (CLV) Prediction")
    clv_df = cached_clv(filtered_df)
    if clv_df is not None:
        with st.expander("What is CLV?"):
            st.write("""
                A BG/NBD model predicts how many purchases each customer will make, and a Gamma-Gamma
                model predicts their average order value. Together they estimate the value of each
                **repeat** customer over the next 12 months (Gamma-Gamma needs at least one repeat purchase).
            """)
        st.subheader("Top 10 Customers by Predicted CLV")
        top_clv = clv_df.head(10).reset_index()
        top_clv["CustomerID"] = top_clv["CustomerID"].astype(str)
        fig_clv = px.bar(
            top_clv.sort_values("predicted_clv"),
            x="predicted_clv",
            y="CustomerID",
            orientation="h",
            title="Top 10 Customers by Predicted CLV (Next 12 Months)",
        )
        fig_clv.update_layout(xaxis_title=f"Predicted CLV ({cur})", yaxis_title="Customer ID")
        st.plotly_chart(fig_clv, use_container_width=True)

        st.subheader("How accurate is it? (holdout backtest)")
        val = cached_clv_validation(filtered_df)
        if val is None:
            st.info("Not enough history in the selected range to backtest the CLV model.")
        else:
            st.caption(
                f"Models were refit on data up to {val['cutoff']:%Y-%m-%d}, then each of "
                f"{val['n_customers']:,} customers' spend over the next {val['holdout_days']} days was "
                f"predicted and compared with what they actually spent "
                f"({cur}{val['actual_total']:,.0f} in total). Penalizer: {val['penalizer']}."
            )
            tbl = val["table"].T
            st.dataframe(
                tbl.style.format(
                    {
                        "MAE per customer": cur + "{:,.0f}",
                        "Rank correlation (Spearman)": "{:.3f}",
                        "Top-20% revenue capture": "{:.1%}",
                        "Total predicted": cur + "{:,.0f}",
                    }
                )
            )
            m, n = val["table"]["BG/NBD + Gamma-Gamma"], val["table"]["Naive (historical spend rate)"]
            bias = m["Total predicted"] / val["actual_total"] - 1
            st.markdown(
                f"- Per-customer error is **{1 - m['MAE per customer'] / n['MAE per customer']:.0%} lower** "
                f"than the naive baseline.\n"
                f"- Ranking quality is similar (top-20% capture {m['Top-20% revenue capture']:.1%} vs "
                f"{n['Top-20% revenue capture']:.1%}).\n"
                f"- Total spend is **{bias:+.0%}** vs actual. BG/NBD assumes no seasonality, so a holdout "
                f"that includes a seasonal peak is under-predicted."
            )

        st.subheader("Full Customer CLV Data")
        st.dataframe(clv_df.reset_index())
        st.download_button(
            "Download CLV Data",
            data=convert_df_to_csv(clv_df.reset_index()),
            file_name="customer_clv.csv",
            mime="text/csv",
        )
    else:
        st.warning(
            "The CLV model could not be fitted for these filters (too few repeat customers, "
            "or the model did not converge). Try a wider date range or more countries."
        )

# ---------------------------------------------------------------- market basket
if section == SECTIONS[4]:
    st.header("Product Affinity (Market Basket Analysis)")
    with st.expander("What is Product Affinity?"):
        st.write("""
            FP-Growth finds product sets that appear together in at least 1% of invoices (and in at least
            5 invoices), and association rules of up to 3 products answer: "If a customer buys Product A,
            what are they likely to buy too?"
            **Lift > 1** means the products are bought together more often than chance would predict.
        """)
    unfiltered_sample = source == "Sample dataset" and len(filtered_df) == len(df)
    try:
        # The default sample view uses precomputed rules: FP-Growth is the slowest step (~4 s, ~300 MB).
        rules = (
            load_sample_rules() if unfiltered_sample and SAMPLE_RULES.exists() else cached_rules(filtered_df)
        )
    except MemoryError:
        logger.exception("Market basket analysis ran out of memory")
        st.error("The analysis ran out of memory. Please select a smaller date range or fewer countries.")
        rules = pd.DataFrame()

    n_invoices = filtered_df["InvoiceNo"].nunique()
    if n_invoices < an.BASKET_MIN_INVOICES:
        st.warning(
            f"Only {n_invoices} invoices match these filters. Basket analysis needs at least "
            f"{an.BASKET_MIN_INVOICES} to find reliable patterns; try a wider date range or more countries."
        )
    elif rules.empty:
        st.warning("No significant product associations found for these filters. Try wider filters.")
    else:
        products_with_rules = sorted({p for s in rules["antecedents"] for p in s})
        st.caption(
            f"{len(rules):,} rules found across {filtered_df['InvoiceNo'].nunique():,} invoices; "
            f"{len(products_with_rules)} products have at least one rule."
        )
        selected_product = st.selectbox("Select a Product", products_with_rules)
        product_rules = an.rules_for_product(rules, selected_product)
        st.subheader(f"Products frequently bought with '{selected_product}'")
        st.dataframe(
            product_rules[["antecedents", "consequents", "support", "confidence", "lift"]]
            .head(10)
            .reset_index(drop=True)
        )

# ---------------------------------------------------------------- forecast
if section == SECTIONS[5]:
    st.header("12-Week Sales Forecast")
    with st.expander("How does the forecast work?"):
        st.write("""
            Sales are aggregated weekly (partial first/last weeks removed). Three models (a naive baseline,
            SARIMA, and Holt's linear trend) are backtested on the last 8 weeks, and the one with the
            lowest MAPE is refit on the full history to forecast the next 12 weeks with a 95% interval.
            Weekly data is used because the dataset is too short for a yearly seasonal model.
        """)
    fc = cached_forecast(filtered_df)
    if fc is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fc.history.index, y=fc.history, mode="lines", name="Historical (weekly)"))
        fig.add_trace(
            go.Scatter(
                x=fc.forecast.index,
                y=fc.forecast["upper"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc.forecast.index,
                y=fc.forecast["lower"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(99,110,250,0.2)",
                name="95% interval",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc.forecast.index,
                y=fc.forecast["mean"],
                mode="lines",
                name=f"Forecast ({fc.best_model})",
                line=dict(dash="dash"),
            )
        )
        fig.update_layout(title="Weekly Sales Forecast", xaxis_title="Week", yaxis_title="Total Sales")
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Model Backtest")
            st.dataframe(fc.backtest.round(2), hide_index=True)
        with c2:
            st.subheader("Forecast Data")
            st.dataframe(fc.forecast.round(0))
    else:
        st.warning(
            "Not enough history to forecast. The model needs at least 26 full weeks of data; "
            "please select a wider date range."
        )

# ---------------------------------------------------------------- churn
if section == SECTIONS[6]:
    st.header("Customer Churn Prediction")
    churn = cached_churn(filtered_df)
    if churn is not None:
        with st.expander("How is churn defined and evaluated?"):
            st.write(f"""
                **Label:** a customer active before **{churn.cutoff:%Y-%m-%d}** is *churned* if they made no
                purchase in the following **{churn.churn_window_days} days**. Features (recency, frequency,
                spend, tenure, average order value, purchase gap, product variety) use only data up to that
                cutoff, so the model cannot see the future.

                **Model:** log transform + standard scaling + logistic regression, evaluated on a stratified
                25% hold-out. It is then applied to features as of the latest date to score current customers.
            """)
        m = churn.metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "ROC-AUC (test)",
            f"{m['roc_auc']:.3f}",
            delta=f"{m['roc_auc'] - m['baseline_recency_auc']:+.3f} vs recency-only",
        )
        c2.metric(
            "PR-AUC (test)", f"{m['pr_auc']:.3f}", delta=f"base rate {m['churn_rate']:.1%}", delta_color="off"
        )
        c3.metric("Precision @ top 10%", f"{m['precision_at_10pct']:.1%}")
        c4.metric("Train / test customers", f"{m['n_train']:,} / {m['n_test']:,}")

        st.subheader("Top 10 Customers at Risk of Churning")
        top_churn = churn.scores.head(10).reset_index()
        top_churn["CustomerID"] = top_churn["CustomerID"].astype(str)
        fig_churn = px.bar(
            top_churn.sort_values("ChurnProbability"),
            x="ChurnProbability",
            y="CustomerID",
            orientation="h",
            title="Top 10 Customers by Churn Probability",
        )
        fig_churn.update_layout(xaxis_title="Churn Probability", yaxis_title="Customer ID")
        st.plotly_chart(fig_churn, use_container_width=True)

        st.subheader("Full Customer Churn Data")
        st.dataframe(churn.scores.reset_index())
        st.download_button(
            "Download Churn Data",
            data=convert_df_to_csv(churn.scores.reset_index()),
            file_name="customer_churn_data.csv",
            mime="text/csv",
        )
    else:
        st.warning(
            "Not enough data to train the churn model. It needs at least 180 days of history and "
            "100+ customers with both churned and retained examples. Try a wider date range."
        )
