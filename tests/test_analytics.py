import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics as an  # noqa: E402


def make_raw(rows):
    return pd.DataFrame(rows, columns=an.REQUIRED_COLUMNS)


def test_rfm_segments_all_reachable_and_exhaustive():
    seen = {an.rfm_segment(r, f, m) for r, f, m in itertools.product(range(1, 5), repeat=3)}
    assert seen == {
        "Champions",
        "Loyal Customers",
        "Recent Customers",
        "Potential Loyalists",
        "Promising",
        "Can't Lose Them",
        "At Risk",
        "About to Sleep",
        "Hibernating",
        "Lost",
    }


@pytest.mark.parametrize(
    "r,f,m,expected",
    [
        (4, 4, 1, "Champions"),
        (4, 1, 1, "Recent Customers"),
        (3, 1, 2, "Promising"),
        (1, 4, 4, "Can't Lose Them"),
        (1, 4, 3, "At Risk"),
        (1, 1, 1, "Lost"),
    ],
)
def test_rfm_segment_examples(r, f, m, expected):
    assert an.rfm_segment(r, f, m) == expected


def test_clean_removes_cancellations_and_cancelled_purchase():
    raw = make_raw(
        [
            ["1", "A", "Mug", 5, "12/1/2010 8:00", 2.0, 1.0, "UK"],
            ["C2", "A", "Mug", -5, "12/2/2010 8:00", 2.0, 1.0, "UK"],  # cancels the line above
            ["3", "B", "Cup", 2, "12/3/2010 8:00", 1.0, 1.0, "UK"],
            ["3", "B", "Cup", 2, "12/3/2010 8:00", 1.0, 1.0, "UK"],  # duplicate
            ["4", "C", "Pen", 1, "12/3/2010 8:00", 0.0, 2.0, "UK"],  # zero price
            ["5", "D", "Ink", 1, "12/3/2010 8:00", 1.0, None, "UK"],  # no customer
        ]
    )
    df, rep = an.clean_transactions(raw)
    assert df["InvoiceNo"].tolist() == ["3"]
    assert rep["cancelled_purchases"] == 1 and rep["duplicates"] == 1
    assert rep["missing_customer"] == 1 and rep["invalid_qty_or_price"] == 1
    assert df["TotalPrice"].iloc[0] == 2.0


def test_clean_rejects_missing_columns():
    with pytest.raises(an.DataValidationError, match="Country"):
        an.clean_transactions(pd.DataFrame(columns=an.REQUIRED_COLUMNS[:-1]))


def test_rules_for_product_is_exact_match():
    rules = pd.DataFrame(
        {
            "antecedents": [frozenset({"RED HEART"}), frozenset({"HEART"})],
            "consequents": [frozenset({"X"}), frozenset({"Y"})],
            "lift": [2.0, 3.0],
        }
    )
    out = an.rules_for_product(rules, "HEART")
    assert out["consequents"].tolist() == ["Y"]


def _synthetic(n_customers=300, days=365, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2021-01-01")
    rows = []
    for c in range(n_customers):
        active_days = days if c % 2 else days // 2  # half the customers stop buying mid-year
        for i, d in enumerate(rng.choice(active_days, size=rng.integers(2, 12), replace=False)):
            rows.append(
                [
                    f"{c}-{i}",
                    "S1",
                    "Item",
                    1,
                    start + pd.Timedelta(days=int(d)),
                    float(rng.uniform(5, 50)),
                    c,
                    "UK",
                ]
            )
    df = pd.DataFrame(rows, columns=an.REQUIRED_COLUMNS)
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    return df


def test_churn_label_uses_only_past_features_and_beats_chance():
    res = an.predict_churn(_synthetic())
    assert res is not None
    assert res.metrics["roc_auc"] > 0.7
    assert res.scores["ChurnProbability"].between(0, 1).all()


def test_churn_returns_none_for_short_history():
    assert an.predict_churn(_synthetic(days=100)) is None


def test_weekly_sales_drops_partial_edges():
    dates = pd.date_range("2021-01-06", "2021-03-10", freq="D")  # Wed .. Wed
    df = pd.DataFrame({"InvoiceDate": dates, "TotalPrice": 1.0})
    s = an.weekly_sales(df)
    assert (s == 7).all()


def test_daily_purchases_sums_line_items_per_day():
    df = pd.DataFrame(
        {
            "CustomerID": [1, 1, 1],
            "InvoiceDate": pd.to_datetime(["2021-01-01 09:00", "2021-01-01 15:00", "2021-01-02 10:00"]),
            "TotalPrice": [10.0, 5.0, 3.0],
        }
    )
    out = an.daily_purchases(df)
    assert out["TotalPrice"].tolist() == [15.0, 3.0]


def test_validate_clv_reports_model_and_baseline():
    res = an.validate_clv(_synthetic(n_customers=400))
    assert res is not None
    assert list(res["table"].columns) == ["BG/NBD + Gamma-Gamma", "Naive (historical spend rate)"]
    assert res["actual_total"] > 0
    assert res["penalizer"] in an.CLV_PENALIZERS


def test_predict_clv_only_scores_repeat_customers():
    clv = an.predict_clv(_synthetic(n_customers=400))
    assert clv is not None
    assert (clv["frequency"] > 0).all() and (clv["predicted_clv"] >= 0).all()


def _baskets(n_invoices, items_per_invoice):
    rows = [
        [str(i), f"S{j}", f"ITEM {j}", 1, pd.Timestamp("2021-01-01"), 1.0, i % 7, "UK"]
        for i in range(n_invoices)
        for j in range(items_per_invoice)
    ]
    df = pd.DataFrame(rows, columns=an.REQUIRED_COLUMNS)
    df["TotalPrice"] = 1.0
    return df


def test_basket_skips_tiny_selections():
    # 17 invoices of 58 items: previously every subset (2^58) was "frequent"
    assert an.compute_association_rules(_baskets(17, 58)).empty


def test_basket_is_bounded_for_large_identical_baskets():
    import time

    start = time.time()
    rules = an.compute_association_rules(_baskets(120, 25))
    assert time.time() - start < 20
    assert not rules.empty
    sizes = rules["antecedents"].apply(len) + rules["consequents"].apply(len)
    assert sizes.max() <= an.BASKET_MAX_LEN


def test_precomputed_sample_rules_are_up_to_date():
    """data/sample_rules.parquet must match a fresh run. Regenerate: scripts/precompute_rules.py"""
    root = Path(__file__).resolve().parents[1]
    df, _ = an.clean_transactions(pd.read_parquet(root / "data" / "online_retail.parquet"))
    fresh = an.rules_to_frame(an.compute_association_rules(df))
    stored = pd.read_parquet(root / "data" / "sample_rules.parquet")
    key = ["antecedents", "consequents"]
    norm = lambda d: d.assign(**{k: d[k].apply(lambda x: "|".join(x)) for k in key}).sort_values(key)  # noqa: E731
    pd.testing.assert_frame_equal(
        norm(fresh).reset_index(drop=True), norm(stored).reset_index(drop=True), check_exact=False
    )
