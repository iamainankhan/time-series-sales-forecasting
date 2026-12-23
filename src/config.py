"""Central configuration for the Time Series Sales Forecasting pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VIZ_DIR = PROJECT_ROOT / "visualizations"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Data paths
RAW_DATA_PATH = DATA_DIR / "raw_superstore_sales.csv"
CLEANED_ORDERS_PATH = DATA_DIR / "cleaned_orders.csv"
DAILY_SALES_PATH = DATA_DIR / "daily_sales.csv"
WEEKLY_SALES_PATH = DATA_DIR / "weekly_sales.csv"
MONTHLY_SALES_PATH = DATA_DIR / "monthly_sales.csv"
ANOMALIES_PATH = DATA_DIR / "anomalies.csv"
MODEL_COMPARISON_PATH = DATA_DIR / "model_comparison.csv"
MONTHLY_MODEL_COMPARISON_PATH = DATA_DIR / "monthly_model_comparison.csv"
FUTURE_WEEKLY_PATH = DATA_DIR / "future_forecast_weekly.csv"
FUTURE_MONTHLY_PATH = DATA_DIR / "future_forecast_monthly.csv"
FEATURE_DICT_PATH = DATA_DIR / "feature_dictionary.md"
RESULTS_JSON_PATH = DATA_DIR / "pipeline_results.json"
BEST_MODEL_PATH = DATA_DIR / "best_forecasting_model.joblib"

# Dataset source metadata
DATASET_NAME = "Sample Superstore Sales Dataset (US Retail, 2014-2017)"
DATASET_SOURCE_URL = (
    "https://huggingface.co/s-a-n-08/superstoredataset1/resolve/main/"
    "Sample%20-%20Superstore.csv"
)

# Reproducibility & forecasting configuration
RANDOM_STATE = 42
WEEKLY_FREQ = "W-SUN"  # ISO-like calendar weeks ending Sunday
MONTHLY_FREQ = "MS"    # Month start

# Chronological holdout split: final 52 weeks (~1 year) for weekly, final 12 months for monthly
WEEKLY_TEST_HORIZON = 52
MONTHLY_TEST_HORIZON = 12

# Future forecast horizon beyond the last historical observation
FUTURE_WEEKS = 26      # 6 months ahead at weekly granularity
FUTURE_MONTHS = 12     # 12 months ahead at monthly granularity

# Time-series feature engineering (weekly)
WEEKLY_LAGS = [1, 2, 3, 4, 8, 12, 13, 26, 52]
WEEKLY_ROLLING_WINDOWS = [4, 8, 12, 26]
WEEKLY_EWM_SPANS = [4, 12]
WEEKLY_SEASONAL_PERIOD = 52
FOURIER_ORDERS = [1, 2, 3]

# Anomaly detection thresholds
IQR_MULTIPLIER = 1.5
ZSCORE_THRESHOLD = 2.5

# Consistent visual theme
PALETTE = {
    "primary": "#1B4F72",      # Deep navy blue
    "secondary": "#2E86C1",    # Steel blue
    "accent": "#D35400",       # Burnt orange
    "positive": "#1E8449",     # Forest green
    "warning": "#B7950B",      # Ochre
    "danger": "#C0392B",       # Crimson
    "purple": "#6C3483",       # Muted purple
    "muted": "#7F8C8D",        # Neutral slate gray
    "light": "#D5DBDB",        # Light gray
    "bg_band": "#EAF2F8",      # Soft ice blue shading
    "forecast_band": "#FDEBD0",# Soft amber shading
}

MODEL_COLORS = {
    "Seasonal Naive": "#7F8C8D",
    "Holt-Winters ETS": "#1E8449",
    "SARIMA": "#6C3483",
    "Ridge Regression": "#2E86C1",
    "Random Forest": "#16A085",
    "LightGBM": "#D35400",
    "XGBoost": "#C0392B",
    "Ensemble (Top 3)": "#1B4F72",
}

for _dir in (DATA_DIR, VIZ_DIR, NOTEBOOKS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
