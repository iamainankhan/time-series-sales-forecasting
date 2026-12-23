"""Refit winning models on full history and generate future sales forecasts with intervals."""

from __future__ import annotations

import warnings
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src import config
from src.feature_engineering import build_calendar_features, build_weekly_feature_matrix
from src.modeling import (
    _fourier_exog,
    fit_predict_holtwinters,
    fit_predict_weekly_sarimax,
    recursive_ml_forecast,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")


def _fmt_k(ax) -> None:
    from matplotlib.ticker import FuncFormatter

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"${v/1000:,.0f}k" if abs(v) >= 1000 else f"${v:,.0f}"))


def generate_weekly_future_forecast(
    weekly_df: pd.DataFrame,
    modeling_out: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Refit ensemble/best weekly models on ALL historical weeks and forecast 26 weeks ahead."""
    full_sales = weekly_df["sales"].copy()
    origin_date = modeling_out["origin_date"]
    feature_cols = modeling_out["feature_cols"]
    cal_cols = modeling_out["cal_cols"]

    future_idx = pd.date_range(
        start=full_sales.index.max() + pd.Timedelta(weeks=1),
        periods=config.FUTURE_WEEKS,
        freq=config.WEEKLY_FREQ,
        name="date",
    )

    # Refit component models on full historical series
    hw_fc, _, _ = fit_predict_holtwinters(
        full_sales, horizon=config.FUTURE_WEEKS, future_index=future_idx, seasonal_periods=52
    )
    sx_fc, _, _ = fit_predict_weekly_sarimax(full_sales, future_idx, origin_date)

    # Refit best train-CV ML model on full history
    best_ml_name = modeling_out["best_ml_cv_name"]
    ml_est = clone(modeling_out["fitted_models"][best_ml_name])

    if best_ml_name == "Ridge Regression":
        cal_full = build_calendar_features(full_sales.index, origin_date=origin_date)
        cal_future = build_calendar_features(future_idx, origin_date=origin_date)
        ml_est.fit(cal_full[cal_cols], full_sales)
        ml_fc = pd.Series(np.maximum(ml_est.predict(cal_future[cal_cols]), 0.0), index=future_idx)
    else:
        X_full, y_full, _ = build_weekly_feature_matrix(weekly_df, origin_date=origin_date, drop_na=True)
        ml_est.fit(X_full, y_full)
        ml_fc = recursive_ml_forecast(ml_est, full_sales, future_idx, origin_date, feature_cols)

    comp_map = {
        "Holt-Winters ETS": hw_fc,
        "SARIMA": sx_fc,
        best_ml_name: ml_fc,
    }
    best_overall = modeling_out["best_model_name"]
    if best_overall == "Ensemble (Top 3)":
        members = modeling_out["ensemble_members"]
        point_fc = pd.Series(
            np.mean([comp_map[m].values for m in members], axis=0),
            index=future_idx,
            name="forecast_sales",
        )
    elif best_overall in comp_map:
        point_fc = comp_map[best_overall].rename("forecast_sales")
    else:
        # Fallback if a non-member tree model ranked first
        est_other = clone(modeling_out["fitted_models"][best_overall])
        X_full, y_full, _ = build_weekly_feature_matrix(weekly_df, origin_date=origin_date, drop_na=True)
        est_other.fit(X_full, y_full)
        point_fc = recursive_ml_forecast(est_other, full_sales, future_idx, origin_date, feature_cols)
        point_fc.name = "forecast_sales"

    # Empirical prediction intervals anchored to out-of-sample holdout RMSE (mildly widening with horizon)
    comp_df = modeling_out["comparison_df"]
    best_rmse = float(comp_df.loc[comp_df["Model"] == best_overall, "RMSE"].iloc[0])
    horizon_scale = 1.0 + 0.008 * np.arange(1, config.FUTURE_WEEKS + 1)
    sigma_h = best_rmse * horizon_scale

    out = pd.DataFrame(
        {
            "forecast_sales": point_fc.round(2),
            "lower_80": np.maximum(point_fc - 1.2816 * sigma_h, 0.0).round(2),
            "upper_80": (point_fc + 1.2816 * sigma_h).round(2),
            "lower_95": np.maximum(point_fc - 1.9600 * sigma_h, 0.0).round(2),
            "upper_95": (point_fc + 1.9600 * sigma_h).round(2),
            "sarima_fc": sx_fc.round(2),
            "holtwinters_fc": hw_fc.round(2),
            "best_ml_fc": ml_fc.round(2),
        },
        index=future_idx,
    )
    out.index.name = "date"
    out.to_csv(config.FUTURE_WEEKLY_PATH, index=True)

    # Compute YoY comparison strictly on matching 2018 H1 calendar weeks (exclude late-Dec 2017 week)
    h1_2018 = out.loc[out.index >= "2018-01-01", "forecast_sales"]
    prior_match = full_sales.loc[
        (full_sales.index >= h1_2018.index.min() - pd.Timedelta(weeks=52))
        & (full_sales.index <= h1_2018.index.max() - pd.Timedelta(weeks=52))
    ]
    prior_total = float(prior_match.sum()) if len(prior_match) > 0 else np.nan
    h1_total = float(h1_2018.sum())
    fc_total = float(out["forecast_sales"].sum())
    yoy_delta_pct = (h1_total - prior_total) / prior_total * 100.0 if prior_total > 0 else np.nan

    summary = {
        "model_used": best_overall,
        "horizon_weeks": config.FUTURE_WEEKS,
        "start_date": future_idx.min().strftime("%Y-%m-%d"),
        "end_date": future_idx.max().strftime("%Y-%m-%d"),
        "total_forecast_sales": round(fc_total, 2),
        "avg_weekly_forecast": round(float(out["forecast_sales"].mean()), 2),
        "peak_week_date": out["forecast_sales"].idxmax().strftime("%Y-%m-%d"),
        "peak_week_sales": round(float(out["forecast_sales"].max()), 2),
        "trough_week_date": out["forecast_sales"].idxmin().strftime("%Y-%m-%d"),
        "trough_week_sales": round(float(out["forecast_sales"].min()), 2),
        "h1_2018_matched_weeks": int(len(h1_2018)),
        "h1_2018_matched_forecast": round(h1_total, 2),
        "prior_year_same_weeks_sales": round(prior_total, 2) if np.isfinite(prior_total) else None,
        "projected_yoy_growth_pct": round(yoy_delta_pct, 2) if np.isfinite(yoy_delta_pct) else None,
        "interval_base_rmse": round(best_rmse, 2),
    }
    return out, summary


def generate_monthly_future_forecast(
    monthly_df: pd.DataFrame,
    monthly_bench: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Refit monthly statistical models on all 48 months and forecast 12 months ahead (full next year)."""
    full_m = monthly_df["sales"].copy()
    future_idx = pd.date_range(
        start=full_m.index.max() + pd.offsets.MonthBegin(1),
        periods=config.FUTURE_MONTHS,
        freq=config.MONTHLY_FREQ,
        name="date",
    )

    hw_m, _, _ = fit_predict_holtwinters(full_m, horizon=config.FUTURE_MONTHS, future_index=future_idx, seasonal_periods=12)

    s_meta = monthly_bench["meta"]["SARIMA (m=12)"]
    order = tuple(s_meta["order"])
    sorder = tuple(s_meta["seasonal_order"])
    sx_fit = SARIMAX(
        full_m,
        order=order,
        seasonal_order=sorder,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False, maxiter=200)
    sx_fc = pd.Series(np.maximum(sx_fit.forecast(steps=config.FUTURE_MONTHS).values, 0.0), index=future_idx)

    # Robust 50/50 blend of monthly Holt-Winters ETS + SARIMA
    blend_fc = 0.5 * hw_m + 0.5 * sx_fc

    # Pick whichever single model or blend wins, use empirical test RMSE of best native monthly model
    m_comp = monthly_bench["comparison_df"]
    native_rows = m_comp.loc[~m_comp["Model"].str.startswith("Aggregated")]
    best_native_rmse = float(native_rows.iloc[0]["RMSE"])
    horizon_scale = 1.0 + 0.015 * np.arange(1, config.FUTURE_MONTHS + 1)
    sigma_h = best_native_rmse * horizon_scale

    out = pd.DataFrame(
        {
            "forecast_sales": blend_fc.round(2),
            "holtwinters_fc": hw_m.round(2),
            "sarima_fc": sx_fc.round(2),
            "lower_80": np.maximum(blend_fc - 1.2816 * sigma_h, 0.0).round(2),
            "upper_80": (blend_fc + 1.2816 * sigma_h).round(2),
            "lower_95": np.maximum(blend_fc - 1.9600 * sigma_h, 0.0).round(2),
            "upper_95": (blend_fc + 1.9600 * sigma_h).round(2),
        },
        index=future_idx,
    )
    out.index.name = "date"
    out.to_csv(config.FUTURE_MONTHLY_PATH, index=True)

    last_12_actual = float(full_m.tail(12).sum())
    fc_12_total = float(out["forecast_sales"].sum())
    yoy_pct = (fc_12_total - last_12_actual) / last_12_actual * 100.0

    summary = {
        "model_used": "Monthly Blend (50% Holt-Winters ETS + 50% SARIMA)",
        "horizon_months": config.FUTURE_MONTHS,
        "start_date": future_idx.min().strftime("%Y-%m-%d"),
        "end_date": future_idx.max().strftime("%Y-%m-%d"),
        "total_forecast_sales": round(fc_12_total, 2),
        "prior_12m_actual_sales": round(last_12_actual, 2),
        "projected_annual_growth_pct": round(yoy_pct, 2),
        "peak_month_date": out["forecast_sales"].idxmax().strftime("%Y-%m"),
        "peak_month_sales": round(float(out["forecast_sales"].max()), 2),
        "trough_month_date": out["forecast_sales"].idxmin().strftime("%Y-%m"),
        "trough_month_sales": round(float(out["forecast_sales"].min()), 2),
        "q4_forecast_share_pct": round(
            float(out.loc[out.index.quarter == 4, "forecast_sales"].sum() / fc_12_total * 100.0), 2
        ),
        "monthly_table": [
            {
                "month": dt.strftime("%Y-%m"),
                "forecast_sales": round(float(r["forecast_sales"]), 2),
                "lower_80": round(float(r["lower_80"]), 2),
                "upper_80": round(float(r["upper_80"]), 2),
            }
            for dt, r in out.iterrows()
        ],
    }
    return out, summary


def plot_future_forecasts(
    weekly_df: pd.DataFrame,
    weekly_fc: pd.DataFrame,
    monthly_df: pd.DataFrame,
    monthly_fc: pd.DataFrame,
    best_weekly_name: str,
) -> None:
    """Dual-panel publication chart: 26-week forecast & 12-month forecast with 80%/95% intervals."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9.0))

    # Weekly panel
    ax = axes[0]
    hist_w = weekly_df["sales"].tail(78)
    ax.plot(hist_w.index, hist_w.values, color=config.PALETTE["primary"], lw=1.7, label="Historical Weekly Sales")
    ax.plot(
        weekly_fc.index,
        weekly_fc["forecast_sales"],
        color=config.PALETTE["accent"],
        lw=2.2,
        label=f"26-Week Forecast ({best_weekly_name})",
    )
    ax.fill_between(
        weekly_fc.index,
        weekly_fc["lower_95"],
        weekly_fc["upper_95"],
        color=config.PALETTE["accent"],
        alpha=0.14,
        label="95% Prediction Interval",
    )
    ax.fill_between(
        weekly_fc.index,
        weekly_fc["lower_80"],
        weekly_fc["upper_80"],
        color=config.PALETTE["accent"],
        alpha=0.26,
        label="80% Prediction Interval",
    )
    ax.axvline(hist_w.index.max(), color=config.PALETTE["danger"], ls="--", lw=1.2)
    ax.set_title("Future Weekly Sales Forecast — Next 26 Weeks (H1 2018)")
    ax.set_ylabel("Weekly Sales (USD)")
    _fmt_k(ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="upper left", frameon=True, ncol=2)

    # Monthly panel
    ax2 = axes[1]
    hist_m = monthly_df["sales"]
    ax2.plot(hist_m.index, hist_m.values, color=config.PALETTE["primary"], lw=1.9, marker="o", ms=3.8, label="Historical Monthly Sales (2014–2017)")
    ax2.plot(
        monthly_fc.index,
        monthly_fc["forecast_sales"],
        color=config.PALETTE["positive"],
        lw=2.3,
        marker="s",
        ms=4.5,
        label="12-Month Forecast (2018 ETS+SARIMA Blend)",
    )
    ax2.fill_between(
        monthly_fc.index,
        monthly_fc["lower_95"],
        monthly_fc["upper_95"],
        color=config.PALETTE["positive"],
        alpha=0.13,
        label="95% Prediction Interval",
    )
    ax2.fill_between(
        monthly_fc.index,
        monthly_fc["lower_80"],
        monthly_fc["upper_80"],
        color=config.PALETTE["positive"],
        alpha=0.25,
        label="80% Prediction Interval",
    )
    ax2.axvline(hist_m.index.max(), color=config.PALETTE["danger"], ls="--", lw=1.2)
    # Annotate projected peak month
    pk_dt = monthly_fc["forecast_sales"].idxmax()
    pk_val = monthly_fc["forecast_sales"].max()
    ax2.annotate(
        f"Projected Peak\n{pk_dt.strftime('%b %Y')}: ${pk_val:,.0f}",
        xy=(pk_dt, pk_val),
        xytext=(-40, 14),
        textcoords="offset points",
        ha="center",
        fontsize=8.2,
        color=config.PALETTE["positive"],
        arrowprops={"arrowstyle": "->", "color": config.PALETTE["positive"], "lw": 1.0},
    )
    ax2.set_title("Future Monthly Sales Forecast — Full Next Year (Jan–Dec 2018)")
    ax2.set_ylabel("Monthly Sales (USD)")
    _fmt_k(ax2)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax2.get_xticklabels(), rotation=20)
    ax2.legend(loc="upper left", frameon=True, ncol=2)

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "14_future_sales_forecast.png", bbox_inches="tight")
    plt.close(fig)
