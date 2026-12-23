"""Forecasting evaluation metrics, diagnostics, and comparison visualizations."""

from __future__ import annotations

from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox

from src import config

sns.set_theme(style="whitegrid", context="notebook")


def _fmt_k(ax, axis: str = "y") -> None:
    from matplotlib.ticker import FuncFormatter

    def _f(v, _p):
        return f"${v/1000:,.0f}k" if abs(v) >= 1000 else f"${v:,.0f}"

    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(_f))


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute regression and forecasting accuracy metrics cleanly."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    errors = yt - yp
    abs_err = np.abs(errors)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(yp - yt))  # positive => over-forecasting

    # MAPE computed safely on non-zero actuals
    nz = yt != 0
    mape = float(np.mean(np.abs((yt[nz] - yp[nz]) / yt[nz])) * 100.0) if np.any(nz) else np.nan

    # Symmetric MAPE (robust when actuals approach zero)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    nz_s = denom != 0
    smape = float(np.mean(abs_err[nz_s] / denom[nz_s]) * 100.0) if np.any(nz_s) else np.nan

    # WAPE = sum(|err|) / sum(|actual|) (business revenue accuracy)
    total_abs = np.sum(np.abs(yt))
    wape = float(np.sum(abs_err) / total_abs * 100.0) if total_abs > 0 else np.nan

    # R²
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan

    # Total period revenue error %
    total_err_pct = float((np.sum(yp) - np.sum(yt)) / np.sum(yt) * 100.0) if np.sum(yt) != 0 else np.nan

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE_pct": round(mape, 2),
        "sMAPE_pct": round(smape, 2),
        "WAPE_pct": round(wape, 2),
        "R2": round(r2, 4),
        "Bias_USD": round(bias, 2),
        "Total_Rev_Err_pct": round(total_err_pct, 2),
    }


def residual_diagnostics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
    """Run residual autocorrelation and normality diagnostics on test predictions."""
    resid = (y_true - y_pred).dropna()
    lb = acorr_ljungbox(resid, lags=[min(10, max(1, len(resid) // 4))], return_df=True)
    lb_stat = float(lb["lb_stat"].iloc[0])
    lb_p = float(lb["lb_pvalue"].iloc[0])

    sw_stat, sw_p = stats.shapiro(resid)
    return {
        "mean_error": round(float(resid.mean()), 2),
        "std_error": round(float(resid.std()), 2),
        "skewness": round(float(resid.skew()), 3),
        "ljung_box_stat": round(lb_stat, 3),
        "ljung_box_pvalue": round(lb_p, 4),
        "shapiro_stat": round(float(sw_stat), 4),
        "shapiro_pvalue": round(float(sw_p), 4),
        "white_noise_pass": bool(lb_p >= 0.05),
    }


def plot_split_and_features(
    weekly_df: pd.DataFrame,
    split_date: pd.Timestamp,
    X_features: pd.DataFrame,
) -> None:
    """Visualize chronological train-test split and key engineered lag/rolling features."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=False)

    ax = axes[0]
    train = weekly_df.loc[weekly_df.index < split_date, "sales"]
    test = weekly_df.loc[weekly_df.index >= split_date, "sales"]
    ax.plot(train.index, train.values, color=config.PALETTE["primary"], lw=1.6, label=f"Train ({len(train)} weeks: {train.index.min().strftime('%b %Y')}–{train.index.max().strftime('%b %Y')})")
    ax.plot(test.index, test.values, color=config.PALETTE["accent"], lw=1.8, label=f"Test Holdout ({len(test)} weeks: {test.index.min().strftime('%b %Y')}–{test.index.max().strftime('%b %Y')})")
    ax.axvline(split_date, color=config.PALETTE["danger"], ls="--", lw=1.5)
    ax.axvspan(test.index.min(), test.index.max(), color=config.PALETTE["forecast_band"], alpha=0.45)
    ax.set_title("Chronological Train–Test Split (No Random Shuffling, Zero Future Leakage)")
    ax.set_ylabel("Weekly Sales (USD)")
    _fmt_k(ax)
    ax.legend(loc="upper left", frameon=True)

    ax2 = axes[1]
    feat_slice = X_features.loc[X_features.index < split_date]
    actual_slice = weekly_df.loc[feat_slice.index, "sales"]
    ax2.plot(actual_slice.index, actual_slice.values, color=config.PALETTE["light"], lw=1.3, label="Actual Weekly Sales")
    ax2.plot(feat_slice.index, feat_slice["lag_52"], color=config.PALETTE["purple"], lw=1.4, ls="--", label="lag_52 (Same Week Last Year)")
    ax2.plot(feat_slice.index, feat_slice["roll_mean_12"], color=config.PALETTE["positive"], lw=1.9, label="roll_mean_12 (Shifted by 1 Wk)")
    ax2.plot(feat_slice.index, feat_slice["ewm_mean_4"], color=config.PALETTE["secondary"], lw=1.6, label="ewm_mean_4 (Shifted by 1 Wk)")
    ax2.set_title("Engineered Backward-Looking Features (Strictly Shifted Training Window)")
    ax2.set_ylabel("USD")
    _fmt_k(ax2)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "08_train_test_split_and_features.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(comparison_df: pd.DataFrame, monthly_comp_df: pd.DataFrame) -> None:
    """Side-by-side comparison bar charts of MAE, RMSE, MAPE, and WAPE."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.6))
    metrics_cfg = [
        ("MAE", "Weekly Test MAE (USD — Lower Better)", axes[0, 0], True),
        ("RMSE", "Weekly Test RMSE (USD — Lower Better)", axes[0, 1], True),
        ("MAPE_pct", "Weekly Test MAPE (% — Lower Better)", axes[1, 0], False),
        ("WAPE_pct", "Weekly Test WAPE (% — Revenue-Weighted Error)", axes[1, 1], False),
    ]
    df_plot = comparison_df.sort_values("RMSE", ascending=True)
    colors = [config.MODEL_COLORS.get(m, config.PALETTE["primary"]) for m in df_plot["Model"]]

    for col, title, ax, is_usd in metrics_cfg:
        vals = df_plot[col].values
        bars = ax.barh(df_plot["Model"], vals, color=colors, alpha=0.92, edgecolor="white")
        ax.invert_yaxis()
        ax.set_title(title)
        for bar, val in zip(bars, vals):
            lbl = f"${val:,.0f}" if is_usd else f"{val:.1f}%"
            ax.text(val + vals.max() * 0.015, bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=8.5)
        ax.set_xlim(0, vals.max() * 1.18)
        if is_usd:
            _fmt_k(ax, axis="x")

    fig.suptitle("Chronological 52-Week Out-of-Sample Forecast Accuracy Comparison", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "09_model_comparison_metrics.png", bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted_weekly(
    weekly_df: pd.DataFrame,
    split_date: pd.Timestamp,
    preds_dict: dict[str, pd.Series],
    top_models: list[str],
) -> None:
    """Plot actual weekly sales vs top model forecasts over the 52-week holdout."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8.6), gridspec_kw={"height_ratios": [1.5, 1.0]})
    test_actual = weekly_df.loc[weekly_df.index >= split_date, "sales"]
    train_tail = weekly_df.loc[(weekly_df.index < split_date) & (weekly_df.index >= split_date - pd.Timedelta(weeks=32)), "sales"]

    ax = axes[0]
    ax.plot(train_tail.index, train_tail.values, color=config.PALETTE["muted"], lw=1.4, label="Recent Train History")
    ax.plot(test_actual.index, test_actual.values, color="#17202A", lw=2.1, label="Actual Test Sales (2017)", zorder=5)
    ax.axvline(split_date, color=config.PALETTE["danger"], ls="--", lw=1.2)
    for m in top_models:
        if m in preds_dict:
            ax.plot(
                preds_dict[m].index,
                preds_dict[m].values,
                lw=1.7,
                ls="-" if m == top_models[0] else "--",
                color=config.MODEL_COLORS.get(m, config.PALETTE["secondary"]),
                label=m,
                alpha=0.9,
            )
    ax.set_title("Actual vs. Predicted Weekly Sales — 52-Week Chronological Test Holdout")
    ax.set_ylabel("Weekly Sales (USD)")
    _fmt_k(ax)
    ax.legend(loc="upper left", frameon=True, ncol=2)

    # Zoomed test-only panel comparing best model + Seasonal Naive + actuals
    ax2 = axes[1]
    best_name = top_models[0]
    best_pred = preds_dict[best_name]
    ax2.bar(test_actual.index, test_actual.values, width=5.0, color=config.PALETTE["light"], label="Actual (2017)")
    ax2.plot(best_pred.index, best_pred.values, color=config.PALETTE["primary"], lw=2.1, marker="o", ms=3.5, label=f"Best: {best_name}")
    if "Seasonal Naive" in preds_dict and best_name != "Seasonal Naive":
        sn = preds_dict["Seasonal Naive"]
        ax2.plot(sn.index, sn.values, color=config.PALETTE["muted"], lw=1.3, ls=":", label="Baseline: Seasonal Naive")
    ax2.set_title(f"Test Window Detail: Actual vs. {best_name} & Seasonal Naive Baseline")
    ax2.set_ylabel("Weekly Sales (USD)")
    _fmt_k(ax2)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax2.get_xticklabels(), rotation=25)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "10_actual_vs_predicted_weekly.png", bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted_monthly(
    monthly_df: pd.DataFrame,
    monthly_preds: dict[str, pd.Series],
    best_monthly_name: str,
) -> None:
    """Plot monthly-level actual vs predicted values (2017 holdout)."""
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    test_idx = monthly_preds[best_monthly_name].index
    train_tail = monthly_df.loc[monthly_df.index < test_idx.min()].tail(18)["sales"]
    test_actual = monthly_df.loc[test_idx, "sales"]

    ax.plot(train_tail.index, train_tail.values, color=config.PALETTE["muted"], lw=1.5, marker="o", ms=4, label="Train History (2015–2016)")
    ax.plot(test_actual.index, test_actual.values, color="#17202A", lw=2.3, marker="o", ms=6, label="Actual Monthly Sales (2017)", zorder=5)
    ax.axvline(test_idx.min(), color=config.PALETTE["danger"], ls="--", lw=1.2)

    palette_list = [config.PALETTE["primary"], config.PALETTE["accent"], config.PALETTE["positive"], config.PALETTE["purple"], config.PALETTE["secondary"]]
    for i, (m, series) in enumerate(monthly_preds.items()):
        ax.plot(
            series.index,
            series.values,
            lw=2.0 if m == best_monthly_name else 1.4,
            ls="-" if m == best_monthly_name else "--",
            marker="s" if m == best_monthly_name else None,
            ms=4.5,
            color=palette_list[i % len(palette_list)],
            label=m,
            alpha=0.9,
        )
    ax.set_title("Monthly-Level Actual vs. Predicted Sales (12-Month Holdout, 2017)")
    ax.set_ylabel("Monthly Sales (USD)")
    _fmt_k(ax)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=25)
    ax.legend(loc="upper left", frameon=True, ncol=2)

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "11_actual_vs_predicted_monthly.png", bbox_inches="tight")
    plt.close(fig)


def plot_residual_diagnostics(
    y_true: pd.Series,
    y_pred: pd.Series,
    model_name: str,
    diag: dict[str, Any],
) -> None:
    """4-panel residual diagnostic chart for the best weekly forecasting model."""
    resid = y_true - y_pred
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))

    # Residuals over time
    ax = axes[0, 0]
    ax.axhline(0, color=config.PALETTE["danger"], ls="--", lw=1.0)
    ax.plot(resid.index, resid.values, color=config.PALETTE["primary"], lw=1.4, marker="o", ms=3.5)
    ax.set_title(f"Residuals Over Time — {model_name}\n(Mean={diag['mean_error']:+,.0f}, SD=${diag['std_error']:,.0f})")
    _fmt_k(ax)

    # Actual vs Predicted scatter
    ax = axes[0, 1]
    lims = [min(y_true.min(), y_pred.min()) * 0.9, max(y_true.max(), y_pred.max()) * 1.05]
    ax.scatter(y_true, y_pred, color=config.PALETTE["secondary"], alpha=0.8, s=42, edgecolor="white")
    ax.plot(lims, lims, color=config.PALETTE["danger"], ls="--", lw=1.2, label="Perfect Forecast (y = x)")
    ax.set_title("Actual vs. Predicted Scatter (52 Test Weeks)")
    ax.set_xlabel("Actual Weekly Sales (USD)")
    ax.set_ylabel("Predicted Weekly Sales (USD)")
    _fmt_k(ax, "x")
    _fmt_k(ax, "y")
    ax.legend(loc="upper left")

    # Residual distribution
    ax = axes[1, 0]
    sns.histplot(resid, kde=True, color=config.PALETTE["primary"], ax=ax, bins=16, alpha=0.75)
    ax.axvline(0, color=config.PALETTE["danger"], ls="--", lw=1.0)
    ax.set_title(f"Residual Distribution (Shapiro p={diag['shapiro_pvalue']:.3f}, Skew={diag['skewness']:.2f})")
    ax.set_xlabel("Residual (Actual − Predicted, USD)")
    _fmt_k(ax, "x")

    # Residual ACF
    ax = axes[1, 1]
    plot_acf(resid, lags=min(20, len(resid) // 2 - 1), ax=ax, color=config.PALETTE["positive"])
    wn_txt = "Pass (White Noise)" if diag["white_noise_pass"] else "Residual Structure Remains"
    ax.set_title(f"Residual ACF (Ljung-Box p={diag['ljung_box_pvalue']:.3f} — {wn_txt})")

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "12_residual_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(importances: pd.Series, model_label: str) -> None:
    """Plot top 18 most influential time-series features."""
    top = importances.sort_values(ascending=False).head(18)
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    bars = ax.barh(top.index[::-1], top.values[::-1], color=config.PALETTE["primary"], alpha=0.9)
    # Highlight category by color
    for bar, name in zip(bars, top.index[::-1]):
        if name.startswith("lag_"):
            bar.set_color(config.PALETTE["accent"])
        elif name.startswith(("roll_", "ewm_", "expanding_", "momentum_")):
            bar.set_color(config.PALETTE["positive"])
        elif name.startswith("fourier_"):
            bar.set_color(config.PALETTE["purple"])
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(color=config.PALETTE["accent"], label="Lag Features"),
        Patch(color=config.PALETTE["positive"], label="Rolling / EWM / Momentum"),
        Patch(color=config.PALETTE["purple"], label="Fourier Harmonics"),
        Patch(color=config.PALETTE["primary"], label="Calendar / Trend"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True)
    ax.set_title(f"Top Feature Importances — {model_label}")
    ax.set_xlabel("Relative Importance Score")
    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "13_feature_importance.png", bbox_inches="tight")
    plt.close(fig)
