"""Leakage-free time-based, lag, rolling-window, and Fourier feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

FEATURE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "time_idx": ("Time/Trend", "Monotonic week index from series start (captures linear trend)"),
    "year": ("Calendar", "Calendar year of week ending date"),
    "month": ("Calendar", "Calendar month (1-12)"),
    "quarter": ("Calendar", "Calendar quarter (1-4)"),
    "week_of_year": ("Calendar", "ISO-like week of year (1-53)"),
    "day_of_year": ("Calendar", "Day of year (1-366)"),
    "sin_month": ("Cyclical", "Sine encoding of month (period 12)"),
    "cos_month": ("Cyclical", "Cosine encoding of month (period 12)"),
    "sin_woy": ("Cyclical", "Sine encoding of week of year (period 52.18)"),
    "cos_woy": ("Cyclical", "Cosine encoding of week of year (period 52.18)"),
    "fourier_sin_1": ("Fourier", "1st harmonic sine term (annual cycle, 52.18 weeks)"),
    "fourier_cos_1": ("Fourier", "1st harmonic cosine term (annual cycle, 52.18 weeks)"),
    "fourier_sin_2": ("Fourier", "2nd harmonic sine term (semi-annual cycle)"),
    "fourier_cos_2": ("Fourier", "2nd harmonic cosine term (semi-annual cycle)"),
    "fourier_sin_3": ("Fourier", "3rd harmonic sine term (4-month / retail pulse cycle)"),
    "fourier_cos_3": ("Fourier", "3rd harmonic cosine term (4-month / retail pulse cycle)"),
    "is_q4": ("Calendar Flag", "1 if Oct-Dec (peak retail quarter), else 0"),
    "is_nov_dec": ("Calendar Flag", "1 if Nov-Dec (holiday shopping surge), else 0"),
    "is_jan_feb": ("Calendar Flag", "1 if Jan-Feb (post-holiday lull), else 0"),
    "is_month_start_week": ("Calendar Flag", "1 if week ends in first 7 days of a month"),
    "is_month_end_week": ("Calendar Flag", "1 if week ends in last 7 days of a month"),
    "is_holiday_peak_week": ("Calendar Flag", "1 if week of year in [46, 51] (Black Friday to pre-Christmas)"),
    "lag_1": ("Lag", "Weekly sales 1 week prior"),
    "lag_2": ("Lag", "Weekly sales 2 weeks prior"),
    "lag_3": ("Lag", "Weekly sales 3 weeks prior"),
    "lag_4": ("Lag", "Weekly sales 4 weeks prior (~1 month)"),
    "lag_8": ("Lag", "Weekly sales 8 weeks prior (~2 months)"),
    "lag_12": ("Lag", "Weekly sales 12 weeks prior (~1 quarter)"),
    "lag_13": ("Lag", "Weekly sales 13 weeks prior (exact quarter)"),
    "lag_26": ("Lag", "Weekly sales 26 weeks prior (~6 months)"),
    "lag_52": ("Lag", "Weekly sales 52 weeks prior (exact same week last year)"),
    "lag_1_minus_52": ("Lag Interaction", "Year-over-year delta using strictly known lags: lag_1 - lag_52"),
    "lag_1_div_52": ("Lag Interaction", "Year-over-year ratio using strictly known lags: lag_1 / lag_52"),
    "roll_mean_4": ("Rolling", "Trailing 4-week moving average (shifted by 1 week)"),
    "roll_std_4": ("Rolling", "Trailing 4-week rolling std dev (shifted by 1 week)"),
    "roll_min_4": ("Rolling", "Trailing 4-week rolling minimum (shifted by 1 week)"),
    "roll_max_4": ("Rolling", "Trailing 4-week rolling maximum (shifted by 1 week)"),
    "roll_mean_8": ("Rolling", "Trailing 8-week moving average (shifted by 1 week)"),
    "roll_std_8": ("Rolling", "Trailing 8-week rolling std dev (shifted by 1 week)"),
    "roll_mean_12": ("Rolling", "Trailing 12-week moving average (shifted by 1 week)"),
    "roll_std_12": ("Rolling", "Trailing 12-week rolling std dev (shifted by 1 week)"),
    "roll_median_12": ("Rolling", "Trailing 12-week rolling median (shifted by 1 week)"),
    "roll_mean_26": ("Rolling", "Trailing 26-week moving average (shifted by 1 week)"),
    "roll_std_26": ("Rolling", "Trailing 26-week rolling std dev (shifted by 1 week)"),
    "ewm_mean_4": ("EWM", "Exponentially weighted moving average (span=4, shifted by 1 week)"),
    "ewm_mean_12": ("EWM", "Exponentially weighted moving average (span=12, shifted by 1 week)"),
    "expanding_mean": ("Expanding", "Cumulative expanding historical mean (shifted by 1 week)"),
    "momentum_4_12": ("Momentum", "Short- vs medium-term trend spread: roll_mean_4 - roll_mean_12"),
    "momentum_4_26": ("Momentum", "Short- vs long-term trend ratio: roll_mean_4 / roll_mean_26"),
}


def build_calendar_features(
    index: pd.DatetimeIndex,
    origin_date: pd.Timestamp,
) -> pd.DataFrame:
    """Build purely calendar/time-based features known in advance for any date."""
    df = pd.DataFrame(index=index)
    df.index.name = "date"

    # Continuous week index anchored to origin_date
    df["time_idx"] = ((index - origin_date).days / 7.0).round().astype(int)
    df["year"] = index.year
    df["month"] = index.month
    df["quarter"] = index.quarter
    df["week_of_year"] = index.isocalendar().week.astype(int).values
    df["day_of_year"] = index.dayofyear

    # Cyclical encodings
    df["sin_month"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["cos_month"] = np.cos(2 * np.pi * df["month"] / 12.0)
    df["sin_woy"] = np.sin(2 * np.pi * df["week_of_year"] / 52.1775)
    df["cos_woy"] = np.cos(2 * np.pi * df["week_of_year"] / 52.1775)

    # Multi-harmonic Fourier terms driven by continuous time_idx
    period = 52.1775
    for k in config.FOURIER_ORDERS:
        df[f"fourier_sin_{k}"] = np.sin(2 * np.pi * k * df["time_idx"] / period)
        df[f"fourier_cos_{k}"] = np.cos(2 * np.pi * k * df["time_idx"] / period)

    # Retail calendar regime flags
    df["is_q4"] = (df["quarter"] == 4).astype(int)
    df["is_nov_dec"] = df["month"].isin([11, 12]).astype(int)
    df["is_jan_feb"] = df["month"].isin([1, 2]).astype(int)
    df["is_month_start_week"] = (index.day <= 7).astype(int)
    df["is_month_end_week"] = (index.days_in_month - index.day < 7).astype(int)
    df["is_holiday_peak_week"] = df["week_of_year"].between(46, 51).astype(int)

    return df


def build_lag_and_rolling_features(sales_series: pd.Series) -> pd.DataFrame:
    """Create strictly backward-looking lag, rolling, EWM, and expanding features.

    All rolling, EWM, and expanding aggregations operate on `sales_series.shift(1)`
    so the observation at time `t` never leaks into its own feature vector.
    """
    feats = pd.DataFrame(index=sales_series.index)
    feats.index.name = "date"
    shifted = sales_series.shift(1)

    for lag in config.WEEKLY_LAGS:
        feats[f"lag_{lag}"] = sales_series.shift(lag)

    # YoY lag momentum
    feats["lag_1_minus_52"] = feats["lag_1"] - feats["lag_52"]
    feats["lag_1_div_52"] = feats["lag_1"] / feats["lag_52"].replace(0, np.nan)

    # Rolling windows on shifted(1)
    for w in config.WEEKLY_ROLLING_WINDOWS:
        roll = shifted.rolling(window=w, min_periods=w)
        feats[f"roll_mean_{w}"] = roll.mean()
        feats[f"roll_std_{w}"] = roll.std()
        if w == 4:
            feats[f"roll_min_{w}"] = roll.min()
            feats[f"roll_max_{w}"] = roll.max()
        if w == 12:
            feats[f"roll_median_{w}"] = roll.median()

    # Exponentially weighted moving averages (shifted)
    for span in config.WEEKLY_EWM_SPANS:
        feats[f"ewm_mean_{span}"] = shifted.ewm(span=span, adjust=False).mean()

    # Expanding mean (shifted)
    feats["expanding_mean"] = shifted.expanding(min_periods=4).mean()

    # Momentum indicators
    feats["momentum_4_12"] = feats["roll_mean_4"] - feats["roll_mean_12"]
    feats["momentum_4_26"] = feats["roll_mean_4"] / feats["roll_mean_26"].replace(0, np.nan)

    return feats


def build_weekly_feature_matrix(
    weekly_df: pd.DataFrame,
    target_col: str = "sales",
    origin_date: pd.Timestamp | None = None,
    drop_na: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Construct complete supervised learning dataset (X, y) for weekly sales."""
    if origin_date is None:
        origin_date = weekly_df.index.min()

    cal = build_calendar_features(weekly_df.index, origin_date=origin_date)
    hist = build_lag_and_rolling_features(weekly_df[target_col])
    full = pd.concat([cal, hist], axis=1)
    y = weekly_df[target_col].copy()

    feature_cols = list(full.columns)
    if drop_na:
        valid_mask = full.notna().all(axis=1)
        full = full.loc[valid_mask]
        y = y.loc[valid_mask]

    return full, y, feature_cols


def build_single_step_features(
    history: pd.Series,
    target_date: pd.Timestamp,
    origin_date: pd.Timestamp,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Construct the exact feature row for `target_date` using ONLY `history` (< target_date).

    Used during recursive multi-step out-of-sample forecasting so zero future
    actual values ever leak into lags or rolling windows.
    """
    extended = pd.concat([history, pd.Series([np.nan], index=[target_date])])
    extended.index.name = "date"
    cal_row = build_calendar_features(pd.DatetimeIndex([target_date]), origin_date=origin_date)
    hist_all = build_lag_and_rolling_features(extended)
    hist_row = hist_all.loc[[target_date]]
    row = pd.concat([cal_row, hist_row], axis=1)
    return row[feature_cols]


def get_calendar_only_cols(feature_cols: list[str]) -> list[str]:
    """Return subset of columns known strictly from the calendar (for direct/linear models)."""
    return [
        c for c in feature_cols
        if not c.startswith(("lag_", "roll_", "ewm_", "expanding_", "momentum_"))
    ]


def write_feature_dictionary(feature_cols: list[str], path=config.FEATURE_DICT_PATH) -> None:
    """Save markdown feature dictionary documenting leakage prevention."""
    lines = [
        "# Feature Dictionary — Weekly Sales Forecasting",
        "",
        "All engineered features are strictly **forecast-time safe**:",
        "- **Calendar, cyclical, and Fourier features** depend only on the target week's date.",
        "- **Lag features** use `sales.shift(k)` for `k >= 1`.",
        "- **Rolling, EWM, and expanding features** are computed on `sales.shift(1)` so the target week is never inside its own window.",
        "- Contemporaneous transactional columns (`order_lines`, `unique_orders`, `quantity`, `discount`, `profit`) are **intentionally excluded** to prevent target leakage.",
        "",
        f"Total engineered features: **{len(feature_cols)}**",
        "",
        "| Feature | Category | Description |",
        "|---|---|---|",
    ]
    for col in feature_cols:
        cat, desc = FEATURE_DESCRIPTIONS.get(col, ("Engineered", "Derived time-series feature"))
        lines.append(f"| `{col}` | {cat} | {desc} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
