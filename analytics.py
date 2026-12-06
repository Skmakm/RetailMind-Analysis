"""Pure analytics logic for RetailMind (no Streamlit imports, so it is unit-testable)."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]


class DataValidationError(ValueError):
    """Raised when an uploaded file does not match the expected schema."""


# --------------------------------------------------------------------------- #
# Loading & cleaning
# --------------------------------------------------------------------------- #
def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean raw transactional data.

    Steps (each counted in the returned report):
      1. drop rows without CustomerID
      2. remove cancellation invoices ("C" prefix) AND the purchase lines they cancel
         (matched on CustomerID + StockCode + quantity)
      3. drop non-positive quantities / prices
      4. drop exact duplicate rows
      5. parse dates (unparseable rows dropped)
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {', '.join(missing)}")

    df = raw.copy()
    report = {"raw_rows": len(df)}
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str).str.strip()

    before = len(df)
    df = df.dropna(subset=["CustomerID"])
    report["missing_customer"] = before - len(df)

    is_cancel = df["InvoiceNo"].str.startswith("C")
    cancels = df[is_cancel]
    key_cols = ["CustomerID", "StockCode", "Quantity"]
    cancel_keys = pd.MultiIndex.from_frame(cancels[key_cols].assign(Quantity=-cancels["Quantity"]))
    df = df[~is_cancel]
    cancelled_purchase = pd.MultiIndex.from_frame(df[key_cols]).isin(cancel_keys)
    df = df[~cancelled_purchase]
    report["cancellations"] = int(is_cancel.sum())
    report["cancelled_purchases"] = int(cancelled_purchase.sum())

    before = len(df)
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    report["invalid_qty_or_price"] = before - len(df)

    before = len(df)
    df = df.drop_duplicates()
    report["duplicates"] = before - len(df)

    before = len(df)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    report["bad_dates"] = before - len(df)

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    report["clean_rows"] = len(df)
    return df.reset_index(drop=True), report


# --------------------------------------------------------------------------- #
# RFM segmentation
# --------------------------------------------------------------------------- #
def rfm_segment(r: int, f: int, m: int) -> str:
    """Map 1-4 R/F/M scores to a segment. Every branch is reachable and the grid is exhaustive.

    R\\F |  1        2         3        4
    ----+----------------------------------------
     4  | Recent   PotLoyal  Loyal    Champions
     3  | Promis.  PotLoyal  Loyal    Loyal
     2  | Sleep    Sleep     AtRisk   AtRisk / Can't Lose (M=4)
     1  | Lost     Hibern.   AtRisk   AtRisk / Can't Lose (M=4)
    """
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal Customers"
    if r == 4 and f == 1:
        return "Recent Customers"
    if r >= 3 and f == 2:
        return "Potential Loyalists"
    if r == 3 and f == 1:
        return "Promising"
    # r <= 2 from here on
    if f >= 4 and m >= 4:
        return "Can't Lose Them"
    if f >= 3:
        return "At Risk"
    if r == 2:
        return "About to Sleep"
    if f == 2:
        return "Hibernating"
    return "Lost"


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    snapshot = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda d: (snapshot - d.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    )
    # rank(method="first") guarantees unique bin edges even with many ties
    rfm["R_Score"] = pd.qcut(rfm["Recency"].rank(method="first"), 4, labels=[4, 3, 2, 1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
    rfm["RFM_Score"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)
    rfm["Segment"] = [
        rfm_segment(r, f, m) for r, f, m in zip(rfm["R_Score"], rfm["F_Score"], rfm["M_Score"], strict=True)
    ]
    return rfm


# --------------------------------------------------------------------------- #
# Cohort retention
# --------------------------------------------------------------------------- #
def compute_retention(df: pd.DataFrame) -> pd.DataFrame:
    d = df[["CustomerID", "InvoiceDate"]].copy()
    d["InvoiceMonth"] = d["InvoiceDate"].dt.to_period("M")
    d["CohortMonth"] = d.groupby("CustomerID")["InvoiceMonth"].transform("min")
    d["CohortIndex"] = (
        (d["InvoiceMonth"].dt.year - d["CohortMonth"].dt.year) * 12
        + (d["InvoiceMonth"].dt.month - d["CohortMonth"].dt.month)
        + 1
    )
    counts = d.groupby(["CohortMonth", "CohortIndex"])["CustomerID"].nunique().unstack()
    retention = (counts.divide(counts.iloc[:, 0], axis=0) * 100).round(1)
    retention.index = retention.index.strftime("%Y-%m")
    return retention


# --------------------------------------------------------------------------- #
# Market basket
# --------------------------------------------------------------------------- #
BASKET_MIN_INVOICES = 100  # below this, "frequent" patterns are just a handful of individual orders
BASKET_MIN_COUNT = 5  # an itemset must appear in at least this many invoices, whatever the %
BASKET_MAX_LEN = 3  # pairs and triples; on the full sample only 2 itemsets are longer


def compute_association_rules(
    df: pd.DataFrame,
    min_support: float = 0.01,
    min_count: int = BASKET_MIN_COUNT,
    max_len: int = BASKET_MAX_LEN,
) -> pd.DataFrame:
    """FP-Growth over all invoices.

    The effective support is max(min_support, min_count / n_invoices). A percentage alone breaks on
    small selections: with 17 invoices, 1% means "appears once", every product qualifies, and a
    58-item invoice alone has 2^58 subsets. Together with `max_len`, this bounds the work.
    Items below the support threshold are pruned first, which keeps the basket matrix small.
    Returns an empty frame if there are fewer than BASKET_MIN_INVOICES invoices.
    """
    from mlxtend.frequent_patterns import association_rules, fpgrowth

    n_invoices = df["InvoiceNo"].nunique()
    if n_invoices < BASKET_MIN_INVOICES:
        return pd.DataFrame()
    support = max(min_support, min_count / n_invoices)
    item_support = df.groupby("Description")["InvoiceNo"].nunique() / n_invoices
    frequent_items = item_support[item_support >= support].index
    d = df[df["Description"].isin(frequent_items)]
    if d.empty:
        return pd.DataFrame()

    pairs = d[["InvoiceNo", "Description"]].drop_duplicates()
    basket = pd.Series(True, index=pd.MultiIndex.from_frame(pairs)).unstack(fill_value=False)
    itemsets = fpgrowth(basket, min_support=support, use_colnames=True, max_len=max_len)
    if itemsets.empty or (itemsets["itemsets"].apply(len) > 1).sum() == 0:
        return pd.DataFrame()
    return association_rules(itemsets, metric="lift", min_threshold=1)


def rules_to_frame(rules: pd.DataFrame) -> pd.DataFrame:
    """Make rules serialisable (frozensets become sorted lists) for storing as Parquet."""
    out = rules[["antecedents", "consequents", "support", "confidence", "lift"]].copy()
    for col in ("antecedents", "consequents"):
        out[col] = out[col].apply(sorted)
    return out


def rules_from_frame(stored: pd.DataFrame) -> pd.DataFrame:
    """Inverse of rules_to_frame."""
    out = stored.copy()
    for col in ("antecedents", "consequents"):
        out[col] = out[col].apply(frozenset)
    return out


def rules_for_product(rules: pd.DataFrame, product: str) -> pd.DataFrame:
    """Rules whose antecedent contains exactly this product (set membership, not substring)."""
    if rules.empty:
        return rules
    mask = rules["antecedents"].apply(lambda s: product in s)
    out = rules[mask].sort_values("lift", ascending=False).copy()
    out["antecedents"] = out["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    out["consequents"] = out["consequents"].apply(lambda s: ", ".join(sorted(s)))
    return out


# --------------------------------------------------------------------------- #
# Forecast
# --------------------------------------------------------------------------- #
@dataclass
class ForecastResult:
    history: pd.Series
    forecast: pd.DataFrame  # columns: mean, lower, upper
    backtest: pd.DataFrame  # MAPE per candidate model
    best_model: str


def weekly_sales(df: pd.DataFrame) -> pd.Series:
    """Weekly revenue, with partial first/last weeks removed so they don't distort the trend."""
    s = df.set_index("InvoiceDate")["TotalPrice"].resample("W-SUN").sum()
    first, last = df["InvoiceDate"].min(), df["InvoiceDate"].max()
    if len(s) and first.normalize() > s.index[0] - pd.Timedelta(days=6):
        s = s.iloc[1:]
    if len(s) and last.normalize() < s.index[-1]:
        s = s.iloc[:-1]
    return s


def _mape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    nz = actual != 0
    return float(np.mean(np.abs((actual[nz] - pred[nz]) / actual[nz])) * 100)


def forecast_sales(
    df: pd.DataFrame, horizon: int = 12, holdout: int = 8, min_weeks: int = 26
) -> ForecastResult | None:
    """Backtest naive / SARIMA / Holt on the last `holdout` weeks, pick the best by MAPE,
    refit it on the full history and forecast `horizon` weeks ahead."""
    import statsmodels.api as sm
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    s = weekly_sales(df)
    if len(s) < min_weeks:
        return None

    def fit_predict(name, train, steps):
        if name == "Naive (last value)":
            mean = np.repeat(train.iloc[-1], steps)
            resid_sd = train.diff().std()
            return mean, resid_sd * np.sqrt(np.arange(1, steps + 1))
        if name == "SARIMA(2,1,1)":
            res = sm.tsa.SARIMAX(train, order=(2, 1, 1)).fit(disp=False)
            fc = res.get_forecast(steps)
            return fc.predicted_mean.to_numpy(), fc.se_mean.to_numpy()
        if name == "Holt (additive trend)":
            res = ExponentialSmoothing(train, trend="add").fit()
            resid_sd = np.std(res.resid)
            return res.forecast(steps).to_numpy(), resid_sd * np.sqrt(np.arange(1, steps + 1))
        raise ValueError(name)

    candidates = ["Naive (last value)", "SARIMA(2,1,1)", "Holt (additive trend)"]
    train, test = s.iloc[:-holdout], s.iloc[-holdout:]
    scores = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in candidates:
            try:
                mean, _ = fit_predict(name, train, holdout)
                scores[name] = _mape(test.values, mean)
            except (ValueError, np.linalg.LinAlgError) as exc:
                logger.warning("Forecast model %s failed in backtest: %s", name, exc)
        if not scores:
            return None
        best = min(scores, key=scores.get)
        mean, sd = fit_predict(best, s, horizon)

    idx = pd.date_range(s.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-SUN")
    fc = pd.DataFrame({"mean": mean, "lower": mean - 1.96 * sd, "upper": mean + 1.96 * sd}, index=idx)
    fc["lower"] = fc["lower"].clip(lower=0)
    backtest = (
        pd.DataFrame({"Model": list(scores), "Backtest MAPE (%)": list(scores.values())})
        .sort_values("Backtest MAPE (%)")
        .reset_index(drop=True)
    )
    return ForecastResult(history=s, forecast=fc, backtest=backtest, best_model=best)


# --------------------------------------------------------------------------- #
# Churn
# --------------------------------------------------------------------------- #
CHURN_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "Tenure",
    "AvgOrderValue",
    "AvgDaysBetween",
    "UniqueProducts",
]


def customer_features(df: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    d = df[df["InvoiceDate"] <= as_of]
    inv = (
        d.groupby(["CustomerID", "InvoiceNo"])
        .agg(dt=("InvoiceDate", "min"), value=("TotalPrice", "sum"))
        .reset_index()
    )
    g = inv.groupby("CustomerID")
    f = pd.DataFrame(
        {
            "Recency": (as_of - g["dt"].max()).dt.days,
            "Frequency": g.size(),
            "Monetary": g["value"].sum(),
            "Tenure": (as_of - g["dt"].min()).dt.days,
            "AvgOrderValue": g["value"].mean(),
        }
    )
    f["AvgDaysBetween"] = np.where(
        f["Frequency"] > 1, (f["Tenure"] - f["Recency"]) / (f["Frequency"] - 1).clip(lower=1), f["Tenure"]
    )
    f["UniqueProducts"] = d.groupby("CustomerID")["StockCode"].nunique()
    return f


@dataclass
class ChurnResult:
    scores: pd.DataFrame  # current customers with ChurnProbability
    metrics: dict  # test-set evaluation
    churn_window_days: int
    cutoff: pd.Timestamp


def predict_churn(
    df: pd.DataFrame, window_days: int = 90, min_customers: int = 100, seed: int = 42
) -> ChurnResult | None:
    """Time-based churn model (no label leakage).

    Label: a customer active before `cutoff = last_date - window_days` is churned (1)
    if they make NO purchase in the following `window_days`.
    Features are computed only from data up to the cutoff. The model is evaluated on
    a held-out split, then re-applied to features as of the last date to score
    the current customer base.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    last = df["InvoiceDate"].max()
    cutoff = last - pd.Timedelta(days=window_days)
    if df["InvoiceDate"].min() > cutoff - pd.Timedelta(days=window_days):
        return None  # need at least one window of history before the cutoff

    X = customer_features(df, cutoff)
    active_after = df.loc[df["InvoiceDate"] > cutoff, "CustomerID"].unique()
    y = (~X.index.isin(active_after)).astype(int)
    if len(X) < min_customers or y.min() == y.max():
        return None

    X_tr, X_te, y_tr, y_te = train_test_split(
        X[CHURN_FEATURES], y, test_size=0.25, stratify=y, random_state=seed
    )
    model = make_pipeline(
        FunctionTransformer(np.log1p),  # all features are non-negative & heavily skewed
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    ).fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    top_k = max(1, int(0.1 * len(y_te)))
    top_idx = np.argsort(-proba)[:top_k]
    metrics = {
        "roc_auc": roc_auc_score(y_te, proba),
        "pr_auc": average_precision_score(y_te, proba),
        "baseline_recency_auc": roc_auc_score(y_te, X_te["Recency"]),
        "precision_at_10pct": float(np.asarray(y_te)[top_idx].mean()),
        "churn_rate": float(y.mean()),
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }

    current = customer_features(df, last)
    current["ChurnProbability"] = model.predict_proba(current[CHURN_FEATURES])[:, 1]
    return ChurnResult(
        scores=current.sort_values("ChurnProbability", ascending=False),
        metrics=metrics,
        churn_window_days=window_days,
        cutoff=cutoff,
    )


# --------------------------------------------------------------------------- #
# CLV
# --------------------------------------------------------------------------- #
CLV_PENALIZERS = (0.05, 0.1, 0.3)  # smallest that converges is tried first; < 0.05 diverges on sample data


def daily_purchases(df: pd.DataFrame) -> pd.DataFrame:
    """One row per customer per day. lifetimes counts repeat purchases per day, and its holdout
    monetary value averages raw rows, so line-item input would understate holdout spend."""
    return (
        df.assign(Date=df["InvoiceDate"].dt.normalize())
        .groupby(["CustomerID", "Date"], as_index=False)["TotalPrice"]
        .sum()
    )


def _fit_clv_models(frequency, recency, T, monetary):
    """Fit BG/NBD + Gamma-Gamma, retrying with a stronger penalizer if the optimiser diverges."""
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import ConvergenceError

    repeat = (frequency > 0) & (monetary > 0)  # Gamma-Gamma needs repeat customers with positive spend
    for pen in CLV_PENALIZERS:
        try:
            with warnings.catch_warnings():
                # lifetimes computes parameter standard errors from the Hessian after fitting; with a
                # penalizer that can take sqrt of a negative. We never use those errors, only predictions.
                warnings.filterwarnings("ignore", "invalid value encountered in sqrt", RuntimeWarning)
                bgf = BetaGeoFitter(penalizer_coef=pen).fit(frequency, recency, T)
                ggf = GammaGammaFitter(penalizer_coef=pen).fit(frequency[repeat], monetary[repeat])
            return bgf, ggf, pen
        except ConvergenceError:
            logger.info("CLV models did not converge with penalizer %.2f, retrying", pen)
    return None


def predict_clv(df: pd.DataFrame, months: int = 12) -> pd.DataFrame | None:
    from lifetimes.utils import summary_data_from_transaction_data

    summary = summary_data_from_transaction_data(
        daily_purchases(df),
        customer_id_col="CustomerID",
        datetime_col="Date",
        monetary_value_col="TotalPrice",
    )
    repeat = summary[(summary["frequency"] > 0) & (summary["monetary_value"] > 0)].copy()
    if len(repeat) < 20:
        return None
    fitted = _fit_clv_models(
        summary["frequency"], summary["recency"], summary["T"], summary["monetary_value"]
    )
    if fitted is None:
        logger.warning("CLV models did not converge with any penalizer")
        return None
    bgf, ggf, _ = fitted
    repeat["predicted_clv"] = ggf.customer_lifetime_value(
        bgf,
        repeat["frequency"],
        repeat["recency"],
        repeat["T"],
        repeat["monetary_value"],
        time=months,
        discount_rate=0.01,
    )
    return repeat.sort_values("predicted_clv", ascending=False)


def _top_share(pred: pd.Series, actual: pd.Series, q: float = 0.2) -> float:
    """Share of actual holdout revenue earned by the customers ranked in the top `q` by `pred`."""
    top = pred.rank(ascending=False, method="first") <= q * len(pred)
    return float(actual[top].sum() / actual.sum()) if actual.sum() else float("nan")


def validate_clv(df: pd.DataFrame, holdout_days: int = 90) -> dict | None:
    """Calibration/holdout backtest: fit on data up to `last - holdout_days`, predict each customer's
    spend in the holdout window, and compare with what they actually spent and with a naive baseline
    (each customer's historical daily spend rate x holdout length)."""
    from lifetimes.utils import calibration_and_holdout_data

    daily = daily_purchases(df)
    last = daily["Date"].max()
    cutoff = last - pd.Timedelta(days=holdout_days)
    if daily["Date"].min() > cutoff - pd.Timedelta(days=holdout_days):
        return None
    ch = calibration_and_holdout_data(
        daily,
        "CustomerID",
        "Date",
        calibration_period_end=cutoff,
        observation_period_end=last,
        monetary_value_col="TotalPrice",
    )
    if ((ch["frequency_cal"] > 0) & (ch["monetary_value_cal"] > 0)).sum() < 20:
        return None
    fitted = _fit_clv_models(ch["frequency_cal"], ch["recency_cal"], ch["T_cal"], ch["monetary_value_cal"])
    if fitted is None:
        return None
    bgf, ggf, pen = fitted

    actual = (
        daily[daily["Date"] > cutoff]
        .groupby("CustomerID")["TotalPrice"]
        .sum()
        .reindex(ch.index, fill_value=0)
    )
    purchases = bgf.conditional_expected_number_of_purchases_up_to_time(
        holdout_days, ch["frequency_cal"], ch["recency_cal"], ch["T_cal"]
    )
    model = purchases * ggf.conditional_expected_average_profit(ch["frequency_cal"], ch["monetary_value_cal"])
    cal_spend = daily[daily["Date"] <= cutoff].groupby("CustomerID")["TotalPrice"].sum().reindex(ch.index)
    naive = cal_spend / (ch["T_cal"] + 1) * holdout_days

    def scores(pred):
        return {
            "MAE per customer": float((pred - actual).abs().mean()),
            "Rank correlation (Spearman)": float(pred.corr(actual, method="spearman")),
            "Top-20% revenue capture": _top_share(pred, actual),
            "Total predicted": float(pred.sum()),
        }

    table = pd.DataFrame(
        {"BG/NBD + Gamma-Gamma": scores(model), "Naive (historical spend rate)": scores(naive)}
    )
    return {
        "table": table,
        "actual_total": float(actual.sum()),
        "predicted_purchases": float(purchases.sum()),
        "actual_purchases": float(ch["frequency_holdout"].sum()),
        "cutoff": cutoff,
        "holdout_days": holdout_days,
        "n_customers": len(ch),
        "penalizer": pen,
    }
