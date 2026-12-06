"""Precompute market-basket rules for the bundled sample dataset (default, unfiltered view).

FP-Growth is the slowest and most memory-hungry step in the app (~4 s, ~300 MB), so the default
view loads these rules from disk instead. Re-run after changing the sample data or basket logic:

    uv run python scripts/precompute_rules.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import analytics as an  # noqa: E402

if __name__ == "__main__":
    df, _ = an.clean_transactions(pd.read_parquet(ROOT / "data" / "online_retail.parquet"))
    rules = an.compute_association_rules(df)
    out = ROOT / "data" / "sample_rules.parquet"
    an.rules_to_frame(rules).to_parquet(out, index=False)
    print(f"Wrote {len(rules):,} rules to {out.relative_to(ROOT)}")
