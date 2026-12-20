# Project 05 — Sales Forecast & Executive Insights

> **Portfolio case study | Data Science | Python · Pandas · Scikit-learn**

## Executive case study

### Business problem
A retail business needs a short-term sales outlook to plan inventory, staffing, and promotions. This project builds a reproducible monthly sales dataset, explores its patterns, forecasts the next three months, and translates the results into practical actions.

### Data and approach
- **Dataset:** reproducible synthetic monthly retail sales (January 2018–December 2025). It is generated locally by `src/generate_data.py`; it is not real company data.
- **EDA:** monthly trend, seasonality, promotion relationship, and product-category contribution.
- **Forecast:** chronological train/test split; compare a seasonal-naive baseline with a Random Forest using lag and calendar features.
- **Evaluation:** MAE, RMSE, and MAPE on the final 12 months. No random train/test split is used for this time-series task.

### Key charts
Run the project to generate the charts below.

| Monthly sales trend | Actual vs forecast |
|---|---|
| ![Monthly sales](reports/charts/monthly_sales.png) | ![Forecast](reports/charts/forecast.png) |

| Category contribution | Promotion comparison |
|---|---|
| ![Category sales](reports/charts/category_sales.png) | ![Promotion comparison](reports/charts/promotion_sales.png) |

### Model accuracy
After running `python src/run_analysis.py`, open `outputs/metrics.json` for the actual MAE, RMSE, and MAPE. The model is compared against a seasonal-naive baseline. Do not claim a model is useful unless it beats the baseline on the held-out period.

### Top 3 business actions
The script writes three number-backed, data-dependent recommendations to `outputs/recommendations.md`. Review those figures before presenting them:
1. **Inventory planning:** use the three-month forecast and its recent trend to set replenishment plans; keep a safety buffer for forecast uncertainty.
2. **Promotion discipline:** compare promotional and non-promotional average sales before increasing discount spend.
3. **Category allocation:** prioritize stock and marketing for categories with the strongest contribution, while investigating weaker categories.

> The generated data is illustrative. These findings demonstrate an analysis workflow and must not be represented as actual business performance.

## Folder structure

```text
project05_sales_forecast_capstone/
├── data/                  # Generated CSV (created on first run)
├── notebooks/
│   └── sales_forecast_capstone.ipynb
├── outputs/               # Metrics and recommendations (created on run)
├── reports/charts/        # PNG charts (created on run)
├── src/
│   ├── generate_data.py
│   └── run_analysis.py
├── requirements.txt
└── README.md
```

## Run locally (Mac / Windows / Linux)

Python 3.10+ is recommended.

```bash
# 1. Unzip and enter the project folder
cd project05_sales_forecast_capstone

# 2. Create and activate a virtual environment (Mac/Linux)
python3 -m venv .venv
source .venv/bin/activate

# Windows PowerShell activation:
# .venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Generate data, train/evaluate the model, and save charts/recommendations
python src/run_analysis.py

# 5. Launch the notebook
jupyter notebook notebooks/sales_forecast_capstone.ipynb
```

### Reproduce in Google Colab
1. Upload `notebooks/sales_forecast_capstone.ipynb` to Google Colab.
2. Run cells from top to bottom. The notebook generates the dataset and charts itself.
3. Download the notebook and output charts if you want to commit the executed results.

## What to check
- `outputs/metrics.json`: compare Random Forest MAE/RMSE/MAPE with baseline.
- `outputs/recommendations.md`: three recommendations populated with measured values.
- `reports/charts/`: four charts embedded above.
- `data/monthly_sales.csv`: generated input dataset.

## GitHub checklist
- [ ] Run `python src/run_analysis.py` without errors.
- [ ] Run every notebook cell from top to bottom.
- [ ] Inspect charts and metric values; don't invent or manually inflate accuracy.
- [ ] Confirm the README's numbers/recommendations match generated outputs.
- [ ] State clearly that the included data is synthetic.
- [ ] Add a short repository description and upload the project folder.
- [ ] Do not commit `.venv/`, `__pycache__/`, or large temporary files.

## Limitations
This is a learning case study using synthetic data and a simple model. Real forecasting should account for stockouts, returns, price changes, holidays, store-level differences, and external drivers. A production system should use real historical data, backtesting across multiple cutoffs, and prediction intervals.
