"""Create a deterministic, illustrative monthly retail sales dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

def make_sales_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
    rows = []
    categories = ["Electronics", "Home", "Fashion", "Grocery"]
    cat_weights = {"Electronics": 0.32, "Home": 0.24, "Fashion": 0.22, "Grocery": 0.22}
    for i, date in enumerate(dates):
        month = date.month
        trend = 105_000 + i * 1_050
        seasonality = 1 + 0.13 * np.sin(2 * np.pi * (month - 1) / 12) + (0.20 if month in [11, 12] else 0)
        promo = int(rng.random() < (0.32 if month in [3, 8, 11, 12] else 0.18))
        promo_lift = 1.10 if promo else 1.0
        total = max(20_000, trend * seasonality * promo_lift + rng.normal(0, 8_000))
        for category in categories:
            share_noise = rng.normal(1, 0.035)
            sales = total * cat_weights[category] * share_noise
            rows.append({
                "date": date,
                "category": category,
                "sales": round(float(sales), 2),
                "promotion": promo,
                "orders": int(max(1, sales / rng.uniform(70, 180))),
            })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = root / "data" / "monthly_sales.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sales_data().to_csv(out, index=False)
    print(f"Created {out}")
