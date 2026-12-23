# Time Series Sales Forecasting (Task 2)

End-to-end, leakage-free **time series sales forecasting** project built on the canonical **Sample Superstore Sales Dataset (US Retail, 2014–2017)**. Covers data auditing and cleaning, multi-granularity EDA (daily, weekly, monthly), STL decomposition, ADF/KPSS stationarity testing, anomaly detection with order-level root causes, 49 forecast-time-safe features, strict chronological train-test benchmarking across statistical and ML models, residual diagnostics, future forecasts with prediction intervals, and executed Jupyter notebooks.

## Project Structure

```text
time-series-sales-forecasting/
├── data/
│   ├── raw_superstore_sales.csv          # Downloaded source dataset (9,994 rows)
│   ├── cleaned_orders.csv                # Deduplicated, chronologically sorted orders (9,993 rows)
│   ├── daily_sales.csv                   # Continuous daily calendar series (1,458 days)
│   ├── weekly_sales.csv                  # Complete weekly periods, W-SUN (207 weeks)
│   ├── monthly_sales.csv                 # Monthly aggregates, MS (48 months)
│   ├── anomalies.csv                     # Flagged weekly anomalies + top driver orders
│   ├── model_comparison.csv              # Weekly 52-week holdout leaderboard
│   ├── monthly_model_comparison.csv      # Monthly 12-month holdout leaderboard
│   ├── future_forecast_weekly.csv        # 26-week forecast + 80%/95% intervals
│   ├── future_forecast_monthly.csv       # 12-month 2018 forecast + 80%/95% intervals
│   ├── feature_dictionary.md             # Full documentation of all 49 engineered features
│   ├── pipeline_results.json             # Structured metrics & metadata
│   └── best_forecasting_model.joblib     # Serialized ML models & feature config
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb         # Executed cleaning, EDA, STL & anomaly notebook
│   └── 02_modeling_and_forecasting.ipynb # Executed modeling, evaluation & forecast notebook
├── src/
│   ├── config.py                         # Paths, frequencies, horizons, visual palette
│   ├── data_cleaning.py                  # Loading, auditing, cleaning & aggregations
│   ├── eda.py                            # Charts, STL, ADF/KPSS & anomaly detection
│   ├── feature_engineering.py            # Leakage-free calendar, Fourier, lag & rolling features
│   ├── modeling.py                       # Statistical + ML models, CV tuning & recursive forecasts
│   ├── evaluation.py                     # Metrics (MAE/RMSE/MAPE/sMAPE/WAPE), diagnostics & plots
│   ├── forecasting.py                    # Full-history refit & future forecast intervals
│   ├── run_pipeline.py                   # End-to-end CLI pipeline runner
│   └── build_notebooks.py                # Generates & executes both Jupyter notebooks
├── visualizations/                       # 14 publication-grade PNG charts
├── report.md                             # Comprehensive analytical findings & recommendations
└── requirements.txt
```

## Quick Start

```powershell
# 1. Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run the full end-to-end pipeline
python src/run_pipeline.py

# 3. Rebuild and execute both Jupyter notebooks
python src/build_notebooks.py --execute
```

## Headline Results

- **Best Weekly Model (52-week holdout, 2017):** `Ridge Regression` (Calendar + Fourier + Trend) — **MAE \$4,592 | RMSE \$6,122 | MAPE 38.79% | WAPE 32.72%** (**-33.9% RMSE** vs. Seasonal Naive baseline).
- **Monthly Benchmark (12-month holdout, 2017):** `SARIMA (0,1,1)(0,1,1,12)` led on RMSE (**\$15,492**, annual revenue error **+2.34%**); `Holt-Winters ETS (m=12)` led on MAE (**\$11,452**), MAPE (**18.05%**), and WAPE (**18.74%**).
- **2018 Forecast:** **\$826,825** projected full-year revenue (**+12.77% YoY** vs. 2017), peaking in **November 2018 (\$110,650)** with Q4 contributing **34.48%**.

> To run this pipeline on your own sales CSV, update `RAW_DATA_PATH` in `src/config.py` and adjust column mapping in `src/data_cleaning.py`.
