"""End-to-end monthly sales analysis, forecast evaluation, and recommendations."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "monthly_sales.csv"
CHARTS = ROOT / "reports" / "charts"
OUTPUTS = ROOT / "outputs"

def prepare_data():
    if not DATA.exists():
        from generate_data import make_sales_data
        DATA.parent.mkdir(parents=True, exist_ok=True)
        make_sales_data().to_csv(DATA, index=False)
    raw = pd.read_csv(DATA, parse_dates=["date"])
    # Aggregate category-level rows into one total per month for forecasting.
    monthly = raw.groupby("date", as_index=False).agg(
        sales=("sales", "sum"), promotion=("promotion", "max"),
        orders=("orders", "sum")
    ).sort_values("date")
    monthly["month"] = monthly["date"].dt.month
    monthly["year"] = monthly["date"].dt.year
    monthly["time_index"] = np.arange(len(monthly))
    for lag in [1, 2, 3, 12]:
        monthly[f"lag_{lag}"] = monthly["sales"].shift(lag)
    monthly["rolling_mean_3"] = monthly["sales"].shift(1).rolling(3).mean()
    return raw, monthly.dropna().reset_index(drop=True)

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # MAPE is expressed as a percentage; sales are positive in this dataset.
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"MAE": round(float(mae), 2), "RMSE": round(float(rmse), 2), "MAPE_percent": round(float(mape), 2)}

def make_charts(raw, monthly, test_dates, y_test, pred):
    CHARTS.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    total = raw.groupby("date", as_index=False)["sales"].sum()
    plt.figure(figsize=(10, 4))
    sns.lineplot(data=total, x="date", y="sales")
    plt.title("Monthly Retail Sales")
    plt.xlabel("Month"); plt.ylabel("Sales")
    plt.tight_layout(); plt.savefig(CHARTS / "monthly_sales.png", dpi=160); plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(test_dates, y_test, marker="o", label="Actual")
    plt.plot(test_dates, pred, marker="o", label="Random Forest forecast")
    plt.title("Held-out 12-Month Forecast vs Actual")
    plt.xlabel("Month"); plt.ylabel("Sales"); plt.legend()
    plt.tight_layout(); plt.savefig(CHARTS / "forecast.png", dpi=160); plt.close()

    cat = raw.groupby("category", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(cat["category"], cat["sales"])
    ax.set_title("Total Sales by Category"); ax.set_xlabel("Category"); ax.set_ylabel("Sales")
    fig.tight_layout(); fig.savefig(CHARTS / "category_sales.png", dpi=160); plt.close(fig)

    promo = raw.groupby("promotion", as_index=False)["sales"].mean()
    promo["promotion_label"] = promo["promotion"].map({0: "No promotion", 1: "Promotion"})
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(promo["promotion_label"], promo["sales"])
    ax.set_title("Average Category-Month Sales by Promotion Status")
    ax.set_xlabel(""); ax.set_ylabel("Average sales")
    fig.tight_layout(); fig.savefig(CHARTS / "promotion_sales.png", dpi=160); plt.close(fig)
    return cat, promo

def write_recommendations(raw, monthly, cat, promo, future):
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    cat = cat.sort_values("sales", ascending=False)
    top = cat.iloc[0]
    total_sales = raw["sales"].sum()
    share = top["sales"] / total_sales * 100
    promo_means = promo.set_index("promotion_label")["sales"]
    no_promo = float(promo_means.get("No promotion", 0))
    with_promo = float(promo_means.get("Promotion", 0))
    lift = (with_promo / no_promo - 1) * 100 if no_promo else 0
    forecast_sum = float(future.sum())
    recent_avg = float(monthly["sales"].tail(12).mean())
    text = f"""# Three data-backed business actions

1. **Plan inventory around the forecast.** The model forecasts total sales of **{forecast_sum:,.0f}** over the next three months. Use this as a planning baseline, review it weekly, and hold a safety buffer because the forecast is not guaranteed.

2. **Test promotions before scaling them.** Average category-month sales were **{with_promo:,.0f}** in promotion months versus **{no_promo:,.0f}** without promotions, a difference of **{lift:+.1f}%**. This is an association, not proof that promotions caused the difference; run controlled tests and measure margin, not revenue alone.

3. **Prioritize the leading category, but protect the mix.** **{top['category']}** contributed **{share:.1f}%** of total sales (**{top['sales']:,.0f}**). Ensure adequate availability for this category while testing targeted campaigns to grow the remaining categories.

Recent 12-month average monthly sales: **{recent_avg:,.0f}**.

*All figures are based on illustrative synthetic data created for this portfolio exercise.*
"""
    (OUTPUTS / "recommendations.md").write_text(text)
    return text

def main():
    raw, monthly = prepare_data()
    # Last 12 usable months are held out. Earlier months train the model.
    split = len(monthly) - 12
    train, test = monthly.iloc[:split].copy(), monthly.iloc[split:].copy()
    features = ["month", "year", "time_index", "promotion", "lag_1", "lag_2", "lag_3", "lag_12", "rolling_mean_3"]
    model = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42)
    model.fit(train[features], train["sales"])
    pred = model.predict(test[features])
    # Seasonal-naive benchmark: forecast each month using the same month last year.
    baseline = test["lag_12"].to_numpy()
    metrics = {
        "test_period": f"{test['date'].min():%Y-%m} to {test['date'].max():%Y-%m}",
        "model": evaluate(test["sales"], pred),
        "seasonal_naive_baseline": evaluate(test["sales"], baseline),
        "beats_baseline_on_MAE": bool(mean_absolute_error(test["sales"], pred) < mean_absolute_error(test["sales"], baseline)),
        "note": "One chronological 12-month holdout; illustrative synthetic dataset."
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    cat, promo = make_charts(raw, monthly, test["date"], test["sales"], pred)
    # Simple recursive forecast: update lag features with each predicted month.
    history = monthly[["date", "sales", "promotion"]].copy()
    future_rows, future_values = [], []
    last_date = history["date"].max()
    for step in range(1, 4):
        date = last_date + pd.offsets.MonthBegin(step)
        sales_values = history["sales"].to_numpy()
        row = {
            "month": date.month, "year": date.year,
            "time_index": len(monthly) + step - 1,
            "promotion": 0,  # future promotion schedule is unknown; assume no planned promotion
            "lag_1": sales_values[-1], "lag_2": sales_values[-2],
            "lag_3": sales_values[-3], "lag_12": sales_values[-12],
            "rolling_mean_3": float(np.mean(sales_values[-3:]))
        }
        value = float(model.predict(pd.DataFrame([row])[features])[0])
        future_values.append(value)
        history = pd.concat([history, pd.DataFrame([{"date": date, "sales": value, "promotion": 0}])], ignore_index=True)
        future_rows.append({"date": date.strftime("%Y-%m"), "forecast_sales": round(value, 2)})
    (OUTPUTS / "future_forecast.json").write_text(json.dumps(future_rows, indent=2))
    write_recommendations(raw, monthly, cat, promo, pd.Series(future_values))
    print(json.dumps(metrics, indent=2))
    print(f"\nCreated charts in {CHARTS}\nCreated metrics and recommendations in {OUTPUTS}")

if __name__ == "__main__":
    main()
