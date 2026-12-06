"""End-to-end smoke test: render every tab of the Streamlit app on a small synthetic dataset."""

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import analytics as an


@pytest.fixture
def sample_csv(tmp_path):
    rng = np.random.default_rng(1)
    start = pd.Timestamp("2021-01-04")
    products = [f"PRODUCT {i}" for i in range(15)]
    rows = []
    for inv in range(3000):
        cust = int(rng.integers(1000, 1300))
        date = start + pd.Timedelta(days=int(rng.integers(0, 365)), hours=int(rng.integers(8, 18)))
        for p in rng.choice(products, size=int(rng.integers(1, 5)), replace=False):
            rows.append(
                [
                    str(inv),
                    p[-2:].strip(),
                    p,
                    int(rng.integers(1, 10)),
                    date.strftime("%m/%d/%Y %H:%M"),
                    round(float(rng.uniform(1, 20)), 2),
                    cust,
                    rng.choice(["United Kingdom", "France"]),
                ]
            )
    path = tmp_path / "sample.csv"
    pd.DataFrame(rows, columns=an.REQUIRED_COLUMNS).to_csv(path, index=False)
    return str(path)


def _run_app(csv_path):
    import os
    import runpy
    import sys

    import streamlit as st

    sys.path.insert(0, os.getcwd())
    original = type(st.sidebar).file_uploader
    st.sidebar.file_uploader = lambda *a, **k: open(csv_path, "rb")  # noqa: SIM115
    try:
        runpy.run_path("app.py", run_name="__main__")
    finally:
        st.sidebar.file_uploader = original.__get__(st.sidebar)


SECTIONS = [
    "📊 Sales Overview",
    "🎯 RFM Segmentation",
    "🔄 Cohort Retention",
    "🔮 Predictive (CLV)",
    "🛒 Product Affinity",
    "📈 Sales Forecast",
    "💔 Churn Prediction",
]


def _visit_all_sections(at):
    """Open every section in turn; return all headers, subheaders and metric labels seen."""
    seen = {"header": [], "subheader": [], "metric": []}
    for name in SECTIONS:
        at.radio(key="section").set_value(name).run()
        assert not at.exception, (name, [e.value for e in at.exception])
        assert not at.error, (name, [e.value for e in at.error])
        seen["header"] += [h.value for h in at.header]
        seen["subheader"] += [s.value for s in at.subheader]
        seen["metric"] += [m.label for m in at.metric]
    return seen


def _assert_full_dashboard(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert at.radio(key="section").options == SECTIONS
    return _visit_all_sections(at)


def test_app_renders_all_sections_from_upload(sample_csv):
    at = AppTest.from_function(_run_app, args=(sample_csv,), default_timeout=120).run()
    at.sidebar.radio[0].set_value("Upload CSV").run()
    seen = _assert_full_dashboard(at)
    for expected in ["Key Performance Indicators", "12-Week Sales Forecast", "Customer Churn Prediction"]:
        assert expected in seen["header"]
    assert "ROC-AUC (test)" in seen["metric"]
    assert "How accurate is it? (holdout backtest)" in seen["subheader"]


def test_upload_mode_prompts_for_file():
    at = AppTest.from_file("app.py", default_timeout=120).run()
    at.sidebar.radio[0].set_value("Upload CSV").run()
    assert not at.exception
    assert not [r for r in at.radio if r.key == "section"]  # dashboard not rendered yet
    assert any("upload a csv" in i.value.lower() for i in at.info)


def test_sample_dataset_is_default():
    at = AppTest.from_file("app.py", default_timeout=180).run()
    _assert_full_dashboard(at)
    assert at.sidebar.radio[0].value == "Sample dataset"
    assert any("UCI Online Retail" in c.value for c in at.caption)


def test_small_country_does_not_hang_basket_analysis():
    """Regression: selecting Austria (17 invoices) made FP-Growth enumerate ~2^58 itemsets."""
    at = AppTest.from_file("app.py", default_timeout=60).run()
    at.sidebar.multiselect[0].set_value(["Austria"]).run()
    at.radio(key="section").set_value("🛒 Product Affinity").run()
    assert not at.exception
    assert any("Basket analysis needs at least" in w.value for w in at.warning)
