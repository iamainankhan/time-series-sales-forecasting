"""Data loading, auditing, cleaning, and time-series aggregation."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src import config


def _to_snake_case(name: str) -> str:
    """Convert raw column names to clean snake_case."""
    name = name.strip()
    name = re.sub(r"[\s\-/]+", "_", name)
    name = re.sub(r"[^0-9a-zA-Z_]", "", name)
    return name.lower()


def load_raw_data(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw Superstore CSV handling Windows-1252 / Latin-1 encoding."""
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin1")


def clean_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audit and clean transactional order-line records."""
    summary: dict[str, Any] = {
        "raw_rows": int(len(raw_df)),
        "raw_cols": int(raw_df.shape[1]),
        "raw_columns": list(raw_df.columns),
    }

    df = raw_df.copy()
    df.columns = [_to_snake_case(c) for c in df.columns]

    # Drop row_id only for duplicate checking (keep record count traceable)
    null_counts_raw = {k: int(v) for k, v in df.isna().sum().items() if v > 0}
    summary["raw_null_counts"] = null_counts_raw

    # Trim whitespace in string columns
    str_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    # Exact duplicates (all columns)
    exact_dups = int(df.duplicated().sum())
    summary["exact_duplicate_rows"] = exact_dups
    if exact_dups > 0:
        df = df.drop_duplicates()

    # Business-key duplicates (excluding row_id)
    non_id_cols = [c for c in df.columns if c != "row_id"]
    biz_dups_mask = df.duplicated(subset=non_id_cols, keep="first")
    biz_dups = int(biz_dups_mask.sum())
    summary["business_duplicate_rows_removed"] = biz_dups
    summary["duplicate_examples"] = (
        df.loc[biz_dups_mask, ["order_id", "order_date", "product_id", "sales", "quantity"]]
        .head(5)
        .to_dict(orient="records")
    )
    if biz_dups > 0:
        df = df.loc[~biz_dups_mask].copy()

    # Parse dates strictly
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["ship_date"] = pd.to_datetime(df["ship_date"], errors="coerce")
    invalid_order_dates = int(df["order_date"].isna().sum())
    invalid_ship_dates = int(df["ship_date"].isna().sum())
    summary["invalid_order_dates"] = invalid_order_dates
    summary["invalid_ship_dates"] = invalid_ship_dates
    df = df.dropna(subset=["order_date", "ship_date"]).copy()

    # Validate chronological order of shipping vs ordering
    df["ship_days"] = (df["ship_date"] - df["order_date"]).dt.days
    neg_ship_days = int((df["ship_days"] < 0).sum())
    summary["negative_ship_days_removed"] = neg_ship_days
    if neg_ship_days > 0:
        df = df.loc[df["ship_days"] >= 0].copy()

    # Convert numeric columns explicitly
    for col in ("sales", "quantity", "discount", "profit"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["postal_code"] = df["postal_code"].astype(str).str.zfill(5)

    # Sanity checks on sales, quantity, discount
    invalid_sales = int((df["sales"].isna() | (df["sales"] <= 0)).sum())
    invalid_qty = int((df["quantity"].isna() | (df["quantity"] <= 0)).sum())
    invalid_disc = int((df["discount"].isna() | (df["discount"] < 0) | (df["discount"] > 1)).sum())
    summary["invalid_sales_rows"] = invalid_sales
    summary["invalid_quantity_rows"] = invalid_qty
    summary["invalid_discount_rows"] = invalid_disc

    df = df.loc[
        df["sales"].notna()
        & (df["sales"] > 0)
        & df["quantity"].notna()
        & (df["quantity"] > 0)
        & df["discount"].between(0, 1)
    ].copy()

    # Sort chronologically for reproducible time-series ordering
    df = df.sort_values(["order_date", "order_id", "product_id"]).reset_index(drop=True)

    # Enrich with calendar fields
    df["order_year"] = df["order_date"].dt.year
    df["order_quarter"] = df["order_date"].dt.quarter
    df["order_month"] = df["order_date"].dt.month
    df["order_month_name"] = df["order_date"].dt.strftime("%b")
    df["order_dow"] = df["order_date"].dt.dayofweek
    df["order_dow_name"] = df["order_date"].dt.day_name()
    df["order_week_iso"] = df["order_date"].dt.isocalendar().week.astype(int)
    df["profit_margin"] = np.where(df["sales"] > 0, df["profit"] / df["sales"], 0.0)

    summary["cleaned_rows"] = int(len(df))
    summary["rows_removed_total"] = summary["raw_rows"] - summary["cleaned_rows"]
    summary["date_min"] = df["order_date"].min().strftime("%Y-%m-%d")
    summary["date_max"] = df["order_date"].max().strftime("%Y-%m-%d")
    summary["unique_orders"] = int(df["order_id"].nunique())
    summary["unique_customers"] = int(df["customer_id"].nunique())
    summary["unique_products"] = int(df["product_id"].nunique())
    summary["total_sales"] = round(float(df["sales"].sum()), 2)
    summary["total_profit"] = round(float(df["profit"].sum()), 2)
    summary["total_quantity"] = int(df["quantity"].sum())
    summary["avg_order_line_sales"] = round(float(df["sales"].mean()), 2)
    summary["avg_discount"] = round(float(df["discount"].mean()), 4)
    summary["categories"] = sorted(df["category"].unique().tolist())
    summary["regions"] = sorted(df["region"].unique().tolist())
    summary["segments"] = sorted(df["segment"].unique().tolist())

    return df, summary


def build_daily_sales(orders_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate order lines to a continuous daily calendar series."""
    daily_agg = (
        orders_df.groupby("order_date", as_index=True)
        .agg(
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            quantity=("quantity", "sum"),
            order_lines=("order_id", "size"),
            unique_orders=("order_id", "nunique"),
            avg_discount=("discount", "mean"),
        )
        .sort_index()
    )

    full_idx = pd.date_range(
        start=daily_agg.index.min(),
        end=daily_agg.index.max(),
        freq="D",
        name="date",
    )
    missing_days = int(len(full_idx.difference(daily_agg.index)))

    daily = daily_agg.reindex(full_idx)
    daily["had_orders"] = daily["sales"].notna().astype(int)
    for col in ("sales", "profit", "quantity", "order_lines", "unique_orders"):
        daily[col] = daily[col].fillna(0.0)
    daily["quantity"] = daily["quantity"].astype(int)
    daily["order_lines"] = daily["order_lines"].astype(int)
    daily["unique_orders"] = daily["unique_orders"].astype(int)
    daily["avg_discount"] = daily["avg_discount"].fillna(0.0)

    daily["year"] = daily.index.year
    daily["quarter"] = daily.index.quarter
    daily["month"] = daily.index.month
    daily["dow"] = daily.index.dayofweek
    daily["dow_name"] = daily.index.day_name()
    daily["is_weekend"] = (daily["dow"] >= 5).astype(int)

    stats = {
        "total_calendar_days": int(len(daily)),
        "active_order_days": int(daily["had_orders"].sum()),
        "zero_sales_days_filled": missing_days,
        "pct_zero_sales_days": round(100.0 * missing_days / len(daily), 2),
        "daily_sales_mean": round(float(daily["sales"].mean()), 2),
        "daily_sales_median": round(float(daily["sales"].median()), 2),
        "daily_sales_std": round(float(daily["sales"].std()), 2),
        "daily_sales_min": round(float(daily["sales"].min()), 2),
        "daily_sales_max": round(float(daily["sales"].max()), 2),
    }
    return daily, stats


def build_weekly_sales(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate continuous daily sales to complete weekly periods (W-SUN).

    Edge weeks are inspected; partial leading/trailing weeks (< 7 calendar days
    present in the raw daily span) are trimmed so weekly totals stay comparable.
    """
    agg_raw = daily_df.resample(config.WEEKLY_FREQ).agg(
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        quantity=("quantity", "sum"),
        order_lines=("order_lines", "sum"),
        unique_orders=("unique_orders", "sum"),
        active_days=("had_orders", "sum"),
        calendar_days=("had_orders", "size"),
    )
    agg_raw.index.name = "date"

    trimmed_leading = int(agg_raw.iloc[0]["calendar_days"] < 7)
    trimmed_trailing = int(agg_raw.iloc[-1]["calendar_days"] < 7)
    weekly = agg_raw.loc[agg_raw["calendar_days"] == 7].copy()

    # Handle rare zero-sales week explicitly if any (none expected in Superstore)
    zero_weeks = int((weekly["sales"] == 0).sum())
    weekly["avg_order_value"] = np.where(
        weekly["unique_orders"] > 0,
        weekly["sales"] / weekly["unique_orders"],
        0.0,
    )
    weekly["profit_margin"] = np.where(
        weekly["sales"] > 0,
        weekly["profit"] / weekly["sales"],
        0.0,
    )

    stats = {
        "raw_week_bins": int(len(agg_raw)),
        "trimmed_partial_leading_week": bool(trimmed_leading),
        "trimmed_partial_trailing_week": bool(trimmed_trailing),
        "trimmed_leading_days": int(agg_raw.iloc[0]["calendar_days"]) if trimmed_leading else 0,
        "trimmed_trailing_days": int(agg_raw.iloc[-1]["calendar_days"]) if trimmed_trailing else 0,
        "complete_weeks": int(len(weekly)),
        "date_min": weekly.index.min().strftime("%Y-%m-%d"),
        "date_max": weekly.index.max().strftime("%Y-%m-%d"),
        "zero_sales_weeks": zero_weeks,
        "weekly_sales_mean": round(float(weekly["sales"].mean()), 2),
        "weekly_sales_median": round(float(weekly["sales"].median()), 2),
        "weekly_sales_std": round(float(weekly["sales"].std()), 2),
        "weekly_sales_min": round(float(weekly["sales"].min()), 2),
        "weekly_sales_max": round(float(weekly["sales"].max()), 2),
    }
    return weekly, stats


def build_monthly_sales(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate continuous daily sales to monthly totals (MS)."""
    monthly = daily_df.resample(config.MONTHLY_FREQ).agg(
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        quantity=("quantity", "sum"),
        order_lines=("order_lines", "sum"),
        unique_orders=("unique_orders", "sum"),
        active_days=("had_orders", "sum"),
        calendar_days=("had_orders", "size"),
    )
    monthly.index.name = "date"
    monthly["avg_daily_sales"] = monthly["sales"] / monthly["calendar_days"]
    monthly["avg_order_value"] = np.where(
        monthly["unique_orders"] > 0,
        monthly["sales"] / monthly["unique_orders"],
        0.0,
    )
    monthly["profit_margin"] = np.where(
        monthly["sales"] > 0,
        monthly["profit"] / monthly["sales"],
        0.0,
    )
    monthly["mom_growth_pct"] = monthly["sales"].pct_change() * 100.0
    monthly["yoy_growth_pct"] = monthly["sales"].pct_change(12) * 100.0

    stats = {
        "total_months": int(len(monthly)),
        "date_min": monthly.index.min().strftime("%Y-%m-%d"),
        "date_max": monthly.index.max().strftime("%Y-%m-%d"),
        "zero_sales_months": int((monthly["sales"] == 0).sum()),
        "monthly_sales_mean": round(float(monthly["sales"].mean()), 2),
        "monthly_sales_median": round(float(monthly["sales"].median()), 2),
        "monthly_sales_std": round(float(monthly["sales"].std()), 2),
        "monthly_sales_min": round(float(monthly["sales"].min()), 2),
        "monthly_sales_max": round(float(monthly["sales"].max()), 2),
    }
    return monthly, stats


def run_cleaning_pipeline(save: bool = True) -> dict[str, Any]:
    """Execute full load, audit, clean, and multi-granularity aggregation."""
    raw_df = load_raw_data()
    cleaned_orders, order_summary = clean_orders(raw_df)
    daily_df, daily_stats = build_daily_sales(cleaned_orders)
    weekly_df, weekly_stats = build_weekly_sales(daily_df)
    monthly_df, monthly_stats = build_monthly_sales(daily_df)

    if save:
        cleaned_orders.to_csv(config.CLEANED_ORDERS_PATH, index=False)
        daily_df.to_csv(config.DAILY_SALES_PATH, index=True)
        weekly_df.to_csv(config.WEEKLY_SALES_PATH, index=True)
        monthly_df.to_csv(config.MONTHLY_SALES_PATH, index=True)

    return {
        "orders": cleaned_orders,
        "daily": daily_df,
        "weekly": weekly_df,
        "monthly": monthly_df,
        "summary": {
            "orders": order_summary,
            "daily": daily_stats,
            "weekly": weekly_stats,
            "monthly": monthly_stats,
        },
    }
