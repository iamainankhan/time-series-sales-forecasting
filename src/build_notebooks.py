"""Programmatically build and execute the two project Jupyter notebooks."""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_eda_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# Task 2 — Part 1: Time Series Data Cleaning & Exploratory Analysis

**Project:** Time Series Sales Forecasting (US Superstore Retail Sales, 2014–2017)  
**Objective:** Audit and clean raw transactional sales data, organize continuous date-indexed series (daily, weekly, monthly), uncover trends, seasonality, calendar patterns, and unusual observations, and test stationarity prior to feature engineering and forecasting.
"""),
        code("""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.data_cleaning import load_raw_data, clean_orders, build_daily_sales, build_weekly_sales, build_monthly_sales

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
"""),
        md("## 1. Load Raw Transactional Sales Data & Inspect Schema"),
        code("""
raw_df = load_raw_data()
print(f"Raw shape: {raw_df.shape[0]:,} rows × {raw_df.shape[1]} columns")
raw_df.head(5)
"""),
        md("## 2. Data Quality Audit & Chronological Cleaning\n\nWe standardize column names, trim strings, remove exact/business-key duplicate records (excluding `row_id`), parse `order_date` and `ship_date` strictly, verify `ship_date >= order_date`, validate positive sales/quantity and valid discount bounds `[0, 1]`, and sort chronologically."),
        code("""
orders_df, order_summary = clean_orders(raw_df)
audit_items = {
    "Raw Rows": order_summary["raw_rows"],
    "Cleaned Rows": order_summary["cleaned_rows"],
    "Exact Duplicates": order_summary["exact_duplicate_rows"],
    "Business-Key Duplicates Removed": order_summary["business_duplicate_rows_removed"],
    "Invalid Dates Removed": order_summary["invalid_order_dates"] + order_summary["invalid_ship_dates"],
    "Negative Ship Days Removed": order_summary["negative_ship_days_removed"],
    "Date Range": f"{order_summary['date_min']} to {order_summary['date_max']}",
    "Unique Orders": order_summary["unique_orders"],
    "Unique Customers": order_summary["unique_customers"],
    "Total Sales (USD)": f"${order_summary['total_sales']:,.2f}",
    "Total Profit (USD)": f"${order_summary['total_profit']:,.2f}",
}
pd.Series(audit_items, name="Value").to_frame()
"""),
        md("## 3. Multi-Granularity Time-Series Construction (Daily, Weekly, Monthly)\n\nMissing calendar days (days with zero orders) are explicitly filled with `$0` so lags and rolling windows represent real elapsed calendar time. Partial edge weeks (< 7 days) are trimmed when constructing the complete weekly series (`W-SUN`)."),
        code("""
daily_df, daily_stats = build_daily_sales(orders_df)
weekly_df, weekly_stats = build_weekly_sales(daily_df)
monthly_df, monthly_stats = build_monthly_sales(daily_df)

pd.DataFrame([
    {"Granularity": "Daily (D)", "Periods": daily_stats["total_calendar_days"], "Mean Sales": daily_stats["daily_sales_mean"], "Median": daily_stats["daily_sales_median"], "Std Dev": daily_stats["daily_sales_std"], "Min": daily_stats["daily_sales_min"], "Max": daily_stats["daily_sales_max"]},
    {"Granularity": "Weekly (W-SUN)", "Periods": weekly_stats["complete_weeks"], "Mean Sales": weekly_stats["weekly_sales_mean"], "Median": weekly_stats["weekly_sales_median"], "Std Dev": weekly_stats["weekly_sales_std"], "Min": weekly_stats["weekly_sales_min"], "Max": weekly_stats["weekly_sales_max"]},
    {"Granularity": "Monthly (MS)", "Periods": monthly_stats["total_months"], "Mean Sales": monthly_stats["monthly_sales_mean"], "Median": monthly_stats["monthly_sales_median"], "Std Dev": monthly_stats["monthly_sales_std"], "Min": monthly_stats["monthly_sales_min"], "Max": monthly_stats["monthly_sales_max"]},
])
"""),
        md("### Daily Sales Overview & Zero-Order Days"),
        code('display(Image(filename=str(config.VIZ_DIR / "01_raw_overview_and_daily_sales.png")))'),
        md("## 4. Trends, Seasonality & Yearly Growth Profile"),
        code("""
results = json.loads(config.RESULTS_JSON_PATH.read_text(encoding="utf-8"))
pd.DataFrame(results["eda"]["yearly_summary"]).T
"""),
        code('display(Image(filename=str(config.VIZ_DIR / "02_weekly_monthly_trend_seasonality.png")))'),
        md("### Robust STL Decomposition (Weekly, Period = 52 Weeks)"),
        code("""
print("STL Summary:", json.dumps(results["eda"]["stl"], indent=2))
display(Image(filename=str(config.VIZ_DIR / "03_stl_decomposition.png")))
"""),
        md("### Calendar Patterns (Day-of-Week, Monthly Profile & Heatmap)"),
        code("""
print("Seasonality Summary:", json.dumps(results["eda"]["seasonality_summary"], indent=2))
display(Image(filename=str(config.VIZ_DIR / "04_calendar_patterns_and_heatmap.png")))
"""),
        md("### Trends by Category, Region & Customer Segment"),
        code('display(Image(filename=str(config.VIZ_DIR / "05_category_region_segment_trends.png")))'),
        md("## 5. Unusual Observations & Anomaly Detection\n\nWe flag anomalous weeks using three complementary methods: **IQR fences**, **raw Z-score** (`|z| > 2.5`), and **standardized Z-score on smoothed STL residuals** (`|z_resid| > 2.5`), and trace each spike to the largest underlying order line."),
        code("""
anomalies_df = pd.read_csv(config.ANOMALIES_PATH, parse_dates=["date"], index_col="date")
print(f"Total flagged weeks: {len(anomalies_df)} | Consensus (>=2 methods): {(anomalies_df['methods_triggered'] >= 2).sum()}")
anomalies_df[["sales", "z_score_raw", "stl_resid_z", "methods_triggered", "anomaly_type", "top_driver_order"]].head(10)
"""),
        code('display(Image(filename=str(config.VIZ_DIR / "06_anomaly_detection.png")))'),
        md("## 6. Autocorrelation (ACF/PACF) & Stationarity Tests (ADF & KPSS)"),
        code("""
stat_df = pd.DataFrame(results["eda"]["stationarity"]).T
stat_df[["series", "adf_stat", "adf_pvalue", "kpss_stat", "kpss_pvalue", "verdict"]]
"""),
        code('display(Image(filename=str(config.VIZ_DIR / "07_acf_pacf_stationarity.png")))'),
        md("""
## Key EDA Takeaways

1. **Strong Annual Retail Seasonality:** Sales surge sharply every Q4 (especially September, November, and December) and dip in January–February.
2. **Steady Underlying Growth:** Annual revenue recovers from a slight 2015 pause and expands strongly in 2016 and 2017.
3. **High Daily Sparsity vs. Clean Weekly/Monthly Signal:** Aggregating to weekly and monthly levels eliminates zero-sales days and enables reliable forecasting metrics (including MAPE).
4. **Spike Drivers:** Most extreme positive weekly anomalies correspond to large institutional/corporate **Technology (Copiers/Machines)** and **Office Supplies (Binders)** orders rather than data errors, so we retain them in modeling rather than blindly clipping genuine revenue events.
"""),
    ]
    out_path = NOTEBOOKS_DIR / "01_eda_and_cleaning.ipynb"
    nbf.write(nb, out_path)
    return out_path


def build_modeling_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("""
# Task 2 — Part 2: Feature Engineering, Forecasting Models & Future Outlook

**Project:** Time Series Sales Forecasting (US Superstore Retail Sales, 2014–2017)  
**Objective:** Engineer leakage-free time-based, lag, rolling-window, and Fourier features; enforce a strict chronological train-test split; compare statistical and ML forecasting models using MAE, RMSE, MAPE, sMAPE, and WAPE; inspect residuals and feature importances; and forecast future weekly and monthly sales with prediction intervals.
"""),
        code("""
import json
import sys
from pathlib import Path

import pandas as pd
import seaborn as sns
from IPython.display import Image, display

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.feature_engineering import build_weekly_feature_matrix

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")

results = json.loads(config.RESULTS_JSON_PATH.read_text(encoding="utf-8"))
weekly_df = pd.read_csv(config.WEEKLY_SALES_PATH, parse_dates=["date"], index_col="date")
"""),
        md("## 1. Leakage-Free Feature Engineering & Chronological Split\n\nAll lag features use `shift(k)` for `k >= 1`, and all rolling/EWM/expanding statistics are computed on `shift(1)`. Contemporaneous order counts, quantities, and discounts are intentionally excluded so the model works identically on future unknown dates."),
        code("""
X_all, y_all, feature_cols = build_weekly_feature_matrix(weekly_df, drop_na=True)
print(f"Supervised matrix shape: {X_all.shape} ({len(feature_cols)} engineered features)")
print(f"Chronological split date: {results['weekly_modeling']['split_date']} | Train: {results['weekly_modeling']['train_weeks']} weeks | Test: {results['weekly_modeling']['test_weeks']} weeks")
X_all[["time_idx", "month", "week_of_year", "fourier_sin_1", "lag_1", "lag_4", "lag_52", "roll_mean_4", "roll_mean_12", "ewm_mean_4"]].head(5)
"""),
        code('display(Image(filename=str(config.VIZ_DIR / "08_train_test_split_and_features.png")))'),
        md("## 2. Weekly 52-Week Out-of-Sample Model Comparison\n\nTree-based ML models are evaluated **recursively** (feeding their own prior predictions back into lag/rolling features, with zero peeking at test actuals). Ridge uses direct calendar + Fourier + trend features. Statistical models (`Holt-Winters ETS`, `Fourier-SARIMAX`) forecast the entire 52-week horizon directly."),
        code("""
comp_df = pd.read_csv(config.MODEL_COMPARISON_PATH)
comp_df
"""),
        code('display(Image(filename=str(config.VIZ_DIR / "09_model_comparison_metrics.png")))'),
        md("### Diagnostic Check: Multi-Step Recursive vs. 1-Step-Ahead ML Errors\n\nComparing 1-step-ahead accuracy (when actual previous week sales are known) vs. the headline 52-week multi-step evaluation confirms zero test leakage and quantifies horizon error accumulation."),
        code("""
pd.DataFrame(results["weekly_modeling"]["one_step_ml_diagnostics"]).T
"""),
        md("## 3. Actual vs. Predicted Sales Visualizations"),
        code('display(Image(filename=str(config.VIZ_DIR / "10_actual_vs_predicted_weekly.png")))'),
        md("### Monthly-Level 12-Month Benchmark (2017 Holdout)"),
        code("""
m_comp_df = pd.read_csv(config.MONTHLY_MODEL_COMPARISON_PATH)
m_comp_df
"""),
        code('display(Image(filename=str(config.VIZ_DIR / "11_actual_vs_predicted_monthly.png")))'),
        md("## 4. Residual Diagnostics & Feature Importance"),
        code("""
print("Best weekly model:", results["weekly_modeling"]["best_model"])
print("Residual diagnostics:", json.dumps(results["weekly_modeling"]["best_model_residual_diagnostics"], indent=2))
display(Image(filename=str(config.VIZ_DIR / "12_residual_diagnostics.png")))
"""),
        code("""
print(f"Feature importances from best train-CV tree model: {results['weekly_modeling']['best_tree_for_importance']}")
display(Image(filename=str(config.VIZ_DIR / "13_feature_importance.png")))
"""),
        md("## 5. Future Sales Forecast (Next 26 Weeks & Full Next Year 2018)"),
        code("""
print("26-Week Forecast Summary:", json.dumps(results["future_forecast"]["weekly_26w"], indent=2))
w_fc = pd.read_csv(config.FUTURE_WEEKLY_PATH, parse_dates=["date"], index_col="date")
w_fc.head(10)
"""),
        code("""
m_fc = pd.read_csv(config.FUTURE_MONTHLY_PATH, parse_dates=["date"], index_col="date")
m_fc
"""),
        code('display(Image(filename=str(config.VIZ_DIR / "14_future_sales_forecast.png")))'),
        md("""
## Business Observations & Recommendations

- **Inventory & Capacity Planning:** Front-load procurement and warehouse staffing in **August** ahead of the recurring **September** back-to-business spike and **November–December** holiday peak.
- **Cash-Flow & Promotions:** Plan targeted promotions or clearance campaigns during the predictable **January–February** post-holiday lull to smooth utilization and sustain momentum.
- **Model Governance:** Re-train the forecasting pipeline monthly as actual sales arrive, and track weekly forecast bias alongside WAPE so sudden shifts in corporate B2B deals are detected early.
"""),
    ]
    out_path = NOTEBOOKS_DIR / "02_modeling_and_forecasting.ipynb"
    nbf.write(nb, out_path)
    return out_path


def execute_notebook(nb_path: Path) -> None:
    print(f"Executing {nb_path.name}...")
    nb = nbf.read(nb_path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
    )
    client.execute()
    nbf.write(nb, nb_path)
    print(f"Executed & saved {nb_path.name}")


def main() -> None:
    p1 = build_eda_notebook()
    p2 = build_modeling_notebook()
    if "--execute" in sys.argv:
        execute_notebook(p1)
        execute_notebook(p2)


if __name__ == "__main__":
    main()
