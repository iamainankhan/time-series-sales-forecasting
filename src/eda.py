"""Exploratory Time Series Analysis, decomposition, stationarity, and anomaly detection."""

from __future__ import annotations

from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

from src import config

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 180,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
    }
)


def _format_currency_axis(ax, axis: str = "y") -> None:
    """Format ticks as compact USD currency."""
    from matplotlib.ticker import FuncFormatter

    def _fmt(val, _pos):
        if abs(val) >= 10000:
            return f"${val/1000:,.0f}k"
        return f"${val:,.0f}"

    if axis == "y":
        ax.yaxis.set_major_formatter(FuncFormatter(_fmt))
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(_fmt))


def run_stationarity_tests(series: pd.Series, name: str) -> dict[str, Any]:
    """Run both ADF (null: unit root) and KPSS (null: stationary) tests."""
    clean = series.dropna()
    adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(clean, autolag="AIC")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(clean, regression="c", nlags="auto")

    if adf_p < 0.05 and kpss_p >= 0.05:
        verdict = "Stationary"
    elif adf_p >= 0.05 and kpss_p < 0.05:
        verdict = "Non-stationary"
    elif adf_p < 0.05 and kpss_p < 0.05:
        verdict = "Trend-stationary / difference-stationary borderline"
    else:
        verdict = "Inconclusive (low power)"

    return {
        "series": name,
        "adf_stat": round(float(adf_stat), 4),
        "adf_pvalue": round(float(adf_p), 5),
        "adf_lags": int(adf_lags),
        "adf_nobs": int(adf_nobs),
        "adf_crit_5pct": round(float(adf_crit["5%"]), 4),
        "kpss_stat": round(float(kpss_stat), 4),
        "kpss_pvalue": round(float(kpss_p), 4),
        "kpss_lags": int(kpss_lags),
        "kpss_crit_5pct": round(float(kpss_crit["5%"]), 4),
        "verdict": verdict,
    }


def detect_anomalies(
    weekly_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    stl_resid: pd.Series,
) -> pd.DataFrame:
    """Detect unusual weekly sales observations using IQR, Z-score, and STL residual Z-score."""
    s = weekly_df["sales"].copy()

    # 1. IQR bounds
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    iqr_low = q1 - config.IQR_MULTIPLIER * iqr
    iqr_high = q3 + config.IQR_MULTIPLIER * iqr
    flag_iqr = (s < iqr_low) | (s > iqr_high)

    # 2. Raw Z-score
    z_raw = (s - s.mean()) / s.std()
    flag_z = z_raw.abs() > config.ZSCORE_THRESHOLD

    # 3. STL residual Z-score (standardized residuals from smoothed seasonal fit)
    resid = stl_resid.reindex(s.index)
    resid_z = (resid - resid.mean()) / resid.std()
    flag_stl = resid_z.abs() > config.ZSCORE_THRESHOLD

    out = weekly_df[["sales", "profit", "quantity", "unique_orders", "active_days"]].copy()
    out["z_score_raw"] = z_raw.round(2)
    out["stl_residual"] = resid.round(2)
    out["stl_resid_z"] = resid_z.round(2)
    out["flag_iqr"] = flag_iqr.astype(int)
    out["flag_zscore"] = flag_z.astype(int)
    out["flag_stl_resid"] = flag_stl.astype(int)
    out["methods_triggered"] = out["flag_iqr"] + out["flag_zscore"] + out["flag_stl_resid"]
    # Classify spike vs drop based on whether weekly sales exceed the median baseline
    # (prevents extreme holiday spikes with small negative STL residuals from being mislabeled)
    med_sales = float(s.median())
    out["anomaly_type"] = np.where(
        (out["sales"] >= med_sales) & (out["z_score_raw"] >= 0),
        "Positive Spike",
        np.where(out["stl_residual"] >= 0, "Positive Spike", "Unusual Drop"),
    )

    anomalies = out.loc[out["methods_triggered"] >= 1].copy()

    # Attach the single largest order line occurring within each flagged week
    drivers = []
    for week_end in anomalies.index:
        week_start = week_end - pd.Timedelta(days=6)
        sub = orders_df.loc[
            (orders_df["order_date"] >= week_start) & (orders_df["order_date"] <= week_end)
        ]
        if len(sub) > 0:
            top = sub.sort_values("sales", ascending=False).iloc[0]
            drivers.append(
                f"{top['order_date'].strftime('%Y-%m-%d')} | {top['category']} ({top['sub_category']}) | "
                f"${top['sales']:,.0f} ({top['customer_name']})"
            )
        else:
            drivers.append("No orders")
    anomalies["top_driver_order"] = drivers
    anomalies = anomalies.sort_values("sales", ascending=False)
    anomalies.to_csv(config.ANOMALIES_PATH, index=True)
    return anomalies


def plot_daily_overview(daily_df: pd.DataFrame) -> None:
    """Plot continuous daily sales with rolling averages and zero-order days."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.5), gridspec_kw={"height_ratios": [2.2, 1]})

    ax = axes[0]
    ax.plot(daily_df.index, daily_df["sales"], color=config.PALETTE["light"], lw=0.8, label="Daily Sales")
    ax.plot(
        daily_df.index,
        daily_df["sales"].rolling(7).mean(),
        color=config.PALETTE["secondary"],
        lw=1.3,
        label="7-Day Rolling Mean",
    )
    ax.plot(
        daily_df.index,
        daily_df["sales"].rolling(30).mean(),
        color=config.PALETTE["primary"],
        lw=2.1,
        label="30-Day Rolling Mean",
    )
    top_days = daily_df.nlargest(5, "sales")
    ax.scatter(
        top_days.index,
        top_days["sales"],
        color=config.PALETTE["accent"],
        s=42,
        zorder=5,
        label="Top 5 Peak Days",
    )
    for dt, row in top_days.head(3).iterrows():
        ax.annotate(
            f"{dt.strftime('%Y-%m-%d')}\n${row['sales']:,.0f}",
            xy=(dt, row["sales"]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color=config.PALETTE["accent"],
        )
    ax.set_title("Daily Historical Sales (Continuous Calendar Series, Zero-Order Days Filled)")
    ax.set_ylabel("Sales (USD)")
    _format_currency_axis(ax)
    ax.legend(loc="upper left", frameon=True)

    ax2 = axes[1]
    zero_days_monthly = (daily_df["had_orders"] == 0).resample("MS").sum()
    ax2.bar(
        zero_days_monthly.index,
        zero_days_monthly.values,
        width=22,
        color=config.PALETTE["muted"],
        alpha=0.8,
        edgecolor="white",
    )
    ax2.set_title("Zero-Order Calendar Days per Month (Missing Dates Filled with $0)")
    ax2.set_ylabel("Days with $0 Sales")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "01_raw_overview_and_daily_sales.png", bbox_inches="tight")
    plt.close(fig)


def plot_weekly_monthly_trends(weekly_df: pd.DataFrame, monthly_df: pd.DataFrame) -> None:
    """Plot weekly trend/volatility and monthly year-over-year seasonality overlay."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.2))

    ax = axes[0]
    ax.plot(weekly_df.index, weekly_df["sales"], color=config.PALETTE["secondary"], alpha=0.65, lw=1.2, label="Weekly Sales")
    roll13 = weekly_df["sales"].rolling(13, center=False).mean()
    roll26 = weekly_df["sales"].rolling(26, center=False).mean()
    ax.plot(weekly_df.index, roll13, color=config.PALETTE["primary"], lw=2.2, label="13-Week (Quarterly) Mean")
    ax.plot(weekly_df.index, roll26, color=config.PALETTE["accent"], lw=2.0, ls="--", label="26-Week (Semi-Annual) Mean")
    ax.set_title("Weekly Sales Trend & Smoothed Moving Averages (Complete Weeks, W-SUN)")
    ax.set_ylabel("Weekly Sales (USD)")
    _format_currency_axis(ax)
    ax.legend(loc="upper left", frameon=True)

    ax2 = axes[1]
    year_colors = {2014: "#95A5A6", 2015: "#2E86C1", 2016: "#1E8449", 2017: "#D35400"}
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for yr, grp in monthly_df.groupby(monthly_df.index.year):
        ax2.plot(
            grp.index.month,
            grp["sales"],
            marker="o",
            lw=2.2 if yr == 2017 else 1.7,
            color=year_colors.get(yr, "#1B4F72"),
            label=str(yr),
        )
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(month_labels)
    ax2.set_title("Monthly Sales Seasonality Overlay by Year (2014–2017)")
    ax2.set_ylabel("Monthly Sales (USD)")
    ax2.set_xlabel("Month")
    _format_currency_axis(ax2)
    ax2.legend(title="Year", loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "02_weekly_monthly_trend_seasonality.png", bbox_inches="tight")
    plt.close(fig)


def plot_stl_decomposition(weekly_df: pd.DataFrame) -> tuple[Any, dict[str, float]]:
    """Run STL decomposition on weekly sales with smoothed seasonality and plot all components."""
    # seasonal=13 prevents single-year spikes from being absorbed into the seasonal wave
    # when only 4 annual cycles are available.
    stl = STL(weekly_df["sales"], period=52, seasonal=13, robust=True).fit()

    var_resid = float(np.var(stl.resid))
    var_tr = float(np.var(stl.trend + stl.resid))
    var_sr = float(np.var(stl.seasonal + stl.resid))
    trend_strength = max(0.0, 1.0 - var_resid / var_tr) if var_tr > 0 else 0.0
    seasonal_strength = max(0.0, 1.0 - var_resid / var_sr) if var_sr > 0 else 0.0

    fig, axes = plt.subplots(4, 1, figsize=(13.5, 9.2), sharex=True)
    components = [
        ("Observed Weekly Sales", weekly_df["sales"], config.PALETTE["primary"]),
        (f"Trend Component (Strength = {trend_strength:.2f})", stl.trend, config.PALETTE["positive"]),
        (f"Seasonal Component (Strength = {seasonal_strength:.2f})", stl.seasonal, config.PALETTE["secondary"]),
        ("Remainder / Residual (Irregular)", stl.resid, config.PALETTE["accent"]),
    ]
    for ax, (title, vals, col) in zip(axes, components):
        if "Remainder" in title:
            ax.axhline(0, color=config.PALETTE["muted"], lw=0.8, ls="--")
            ax.vlines(vals.index, 0, vals.values, color=col, alpha=0.8, lw=1.2)
            ax.scatter(vals.index, vals.values, color=col, s=12, alpha=0.85)
        else:
            ax.plot(vals.index, vals.values, color=col, lw=1.6)
        ax.set_title(title, fontsize=10.5)
        _format_currency_axis(ax)

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Robust STL Decomposition — Weekly Sales (Period = 52 Weeks)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "03_stl_decomposition.png", bbox_inches="tight")
    plt.close(fig)

    return stl, {
        "trend_strength": round(trend_strength, 4),
        "seasonal_strength": round(seasonal_strength, 4),
        "seasonal_amplitude_usd": round(float(stl.seasonal.max() - stl.seasonal.min()), 2),
        "residual_std_usd": round(float(stl.resid.std()), 2),
    }


def plot_calendar_patterns(daily_df: pd.DataFrame, monthly_df: pd.DataFrame) -> None:
    """Plot day-of-week profile, monthly seasonal index bar chart, and Year × Month heatmap."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw={"width_ratios": [1.0, 1.15, 1.3]})

    # Day of week average sales
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_stats = daily_df.groupby("dow_name")["sales"].agg(["mean", "std"]).reindex(dow_order)
    colors_dow = [config.PALETTE["accent"] if x == dow_stats["mean"].max() else config.PALETTE["secondary"] for x in dow_stats["mean"]]
    axes[0].bar(range(7), dow_stats["mean"], color=colors_dow, alpha=0.9)
    axes[0].set_xticks(range(7))
    axes[0].set_xticklabels([d[:3] for d in dow_order])
    axes[0].set_title("Avg Daily Sales by Day of Week")
    axes[0].set_ylabel("Mean Sales (USD)")
    _format_currency_axis(axes[0])

    # Monthly average sales with std error bar
    m_stats = monthly_df.groupby(monthly_df.index.month)["sales"].agg(["mean", "std"])
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    colors_m = [
        config.PALETTE["accent"] if m in (9, 11, 12) else config.PALETTE["primary"]
        for m in m_stats.index
    ]
    axes[1].bar(range(12), m_stats["mean"], yerr=m_stats["std"], capsize=3, color=colors_m, alpha=0.88, ecolor="#566573")
    axes[1].set_xticks(range(12))
    axes[1].set_xticklabels(month_labels, rotation=30)
    axes[1].set_title("Avg Monthly Sales (±1 SD)")
    axes[1].set_ylabel("Mean Monthly Sales (USD)")
    _format_currency_axis(axes[1])

    # Year × Month heatmap
    pivot = monthly_df.copy()
    pivot["year"] = pivot.index.year
    pivot["month"] = pivot.index.month
    heat = pivot.pivot(index="year", columns="month", values="sales") / 1000.0
    heat.columns = month_labels
    sns.heatmap(
        heat,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        ax=axes[2],
        cbar_kws={"label": "Sales ($k)"},
        linewidths=0.5,
    )
    axes[2].set_title("Sales Heatmap ($ Thousands): Year × Month")
    axes[2].set_ylabel("Year")
    axes[2].set_xlabel("Month")

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "04_calendar_patterns_and_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_segment_trends(orders_df: pd.DataFrame) -> dict[str, Any]:
    """Plot monthly sales trajectories across Category, Region, and Segment."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    dims = [
        ("category", "Monthly Sales by Product Category"),
        ("region", "Monthly Sales by US Region"),
        ("segment", "Monthly Sales by Customer Segment"),
    ]
    summary = {}
    for ax, (col, title) in zip(axes, dims):
        grp = (
            orders_df.set_index("order_date")
            .groupby([pd.Grouper(freq="MS"), col])["sales"]
            .sum()
            .unstack(fill_value=0)
        )
        # 3-month rolling average for readability
        grp_smooth = grp.rolling(3, min_periods=1).mean()
        for name in grp_smooth.columns:
            ax.plot(grp_smooth.index, grp_smooth[name], lw=1.9, label=name)
        ax.set_title(title + "\n(3-Month Moving Avg)")
        ax.set_ylabel("Monthly Sales (USD)")
        _format_currency_axis(ax)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(frameon=True, fontsize=8.5)

        totals = orders_df.groupby(col)["sales"].sum().sort_values(ascending=False)
        shares = (totals / totals.sum() * 100.0).round(2)
        summary[col] = {
            k: {"total_sales": round(float(totals[k]), 2), "share_pct": float(shares[k])}
            for k in totals.index
        }

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "05_category_region_segment_trends.png", bbox_inches="tight")
    plt.close(fig)
    return summary


def plot_anomalies(weekly_df: pd.DataFrame, anomalies_df: pd.DataFrame) -> None:
    """Visualize detected weekly anomalies across IQR, Z-score, and STL residual rules."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.8, 1]})

    ax = axes[0]
    ax.plot(weekly_df.index, weekly_df["sales"], color=config.PALETTE["primary"], lw=1.3, label="Weekly Sales")
    q1, q3 = weekly_df["sales"].quantile(0.25), weekly_df["sales"].quantile(0.75)
    iqr_high = q3 + config.IQR_MULTIPLIER * (q3 - q1)
    ax.axhline(iqr_high, color=config.PALETTE["warning"], ls="--", lw=1.2, label=f"IQR Upper Fence (${iqr_high:,.0f})")

    high_conf = anomalies_df.loc[anomalies_df["methods_triggered"] >= 2]
    single_conf = anomalies_df.loc[anomalies_df["methods_triggered"] == 1]

    if len(single_conf) > 0:
        ax.scatter(single_conf.index, single_conf["sales"], color=config.PALETTE["warning"], s=42, zorder=4, label="Flagged (1 method)")
    if len(high_conf) > 0:
        ax.scatter(high_conf.index, high_conf["sales"], color=config.PALETTE["danger"], s=70, marker="D", zorder=5, label="Consensus Anomaly (≥2 methods)")
        # Stagger offsets so clustered Q4 2017 and Sep 2014 labels never collide
        label_offsets = [
            (0, 8),       # 2014-03-23
            (-24, 14),    # 2017-11-19
            (12, -26),    # 2017-12-03
            (28, 6),      # 2014-09-14
            (-42, -16),   # 2017-11-05
        ]
        for (dt, row), offset in zip(high_conf.head(5).iterrows(), label_offsets):
            ax.annotate(
                f"{dt.strftime('%Y-%m-%d')}\n${row['sales']:,.0f}",
                xy=(dt, row["sales"]),
                xytext=offset,
                textcoords="offset points",
                ha="center",
                fontsize=7.3,
                color=config.PALETTE["danger"],
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78},
            )
    ax.set_ylim(0, weekly_df["sales"].max() * 1.18)
    ax.set_title("Anomaly Detection on Weekly Sales (IQR, Raw Z-Score & Standardized STL Residual Z-Score)")
    ax.set_ylabel("Weekly Sales (USD)")
    _format_currency_axis(ax)
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=8.4)

    ax2 = axes[1]
    ax2.axhline(config.ZSCORE_THRESHOLD, color=config.PALETTE["danger"], ls="--", lw=1.0, label=f"±{config.ZSCORE_THRESHOLD} Threshold")
    ax2.axhline(-config.ZSCORE_THRESHOLD, color=config.PALETTE["danger"], ls="--", lw=1.0)
    ax2.axhline(0, color=config.PALETTE["muted"], lw=0.7)
    ax2.scatter(anomalies_df.index, anomalies_df["stl_resid_z"], color=config.PALETTE["accent"], s=42, label="Flagged STL Residual Z-Score")
    ax2.set_title("Standardized STL Residual Z-Scores for Flagged Weeks")
    ax2.set_ylabel("Residual Z-Score")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "06_anomaly_detection.png", bbox_inches="tight")
    plt.close(fig)


def plot_acf_pacf(weekly_df: pd.DataFrame, monthly_df: pd.DataFrame, stationarity: dict[str, Any]) -> None:
    """Plot ACF/PACF diagnostics for weekly and seasonally differenced weekly sales."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8))

    plot_acf(weekly_df["sales"], lags=60, ax=axes[0, 0], color=config.PALETTE["primary"])
    w_stat = stationarity["weekly_raw"]
    axes[0, 0].set_title(
        f"Weekly Sales ACF\nADF p={w_stat['adf_pvalue']:.4f} | KPSS p={w_stat['kpss_pvalue']:.4f} ({w_stat['verdict']})"
    )

    plot_pacf(weekly_df["sales"], lags=40, method="ywm", ax=axes[0, 1], color=config.PALETTE["secondary"])
    axes[0, 1].set_title("Weekly Sales PACF (Yule-Walker)")

    diff52 = weekly_df["sales"].diff(52).dropna()
    d_stat = stationarity["weekly_seasonal_diff_52"]
    plot_acf(diff52, lags=40, ax=axes[1, 0], color=config.PALETTE["positive"])
    axes[1, 0].set_title(
        f"Seasonally Differenced (lag=52) Weekly ACF\nADF p={d_stat['adf_pvalue']:.4f} | KPSS p={d_stat['kpss_pvalue']:.4f}"
    )

    m_stat = stationarity["monthly_raw"]
    plot_acf(monthly_df["sales"], lags=20, ax=axes[1, 1], color=config.PALETTE["purple"])
    axes[1, 1].set_title(
        f"Monthly Sales ACF\nADF p={m_stat['adf_pvalue']:.4f} | KPSS p={m_stat['kpss_pvalue']:.4f}"
    )

    plt.tight_layout()
    fig.savefig(config.VIZ_DIR / "07_acf_pacf_stationarity.png", bbox_inches="tight")
    plt.close(fig)


def run_eda_pipeline(
    orders_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
) -> dict[str, Any]:
    """Execute complete EDA, statistical testing, anomaly detection, and plotting."""
    plot_daily_overview(daily_df)
    plot_weekly_monthly_trends(weekly_df, monthly_df)
    stl_fit, stl_stats = plot_stl_decomposition(weekly_df)
    plot_calendar_patterns(daily_df, monthly_df)
    segment_summary = plot_segment_trends(orders_df)

    anomalies_df = detect_anomalies(weekly_df, orders_df, stl_fit.resid)
    plot_anomalies(weekly_df, anomalies_df)

    stationarity = {
        "weekly_raw": run_stationarity_tests(weekly_df["sales"], "Weekly Sales (raw)"),
        "weekly_diff_1": run_stationarity_tests(weekly_df["sales"].diff(1), "Weekly Sales (diff=1)"),
        "weekly_seasonal_diff_52": run_stationarity_tests(
            weekly_df["sales"].diff(52), "Weekly Sales (seasonal diff=52)"
        ),
        "monthly_raw": run_stationarity_tests(monthly_df["sales"], "Monthly Sales (raw)"),
        "monthly_diff_12": run_stationarity_tests(monthly_df["sales"].diff(12), "Monthly Sales (seasonal diff=12)"),
    }
    plot_acf_pacf(weekly_df, monthly_df, stationarity)

    # Yearly growth summary
    yearly = (
        orders_df.groupby("order_year")
        .agg(
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            orders=("order_id", "nunique"),
            quantity=("quantity", "sum"),
        )
        .sort_index()
    )
    yearly["yoy_sales_growth_pct"] = yearly["sales"].pct_change() * 100.0
    yearly["profit_margin_pct"] = yearly["profit"] / yearly["sales"] * 100.0

    # Seasonal concentration metrics
    monthly_avg = monthly_df.groupby(monthly_df.index.month)["sales"].mean()
    q4_share = float(orders_df.loc[orders_df["order_quarter"] == 4, "sales"].sum() / orders_df["sales"].sum() * 100.0)
    nov_dec_share = float(orders_df.loc[orders_df["order_month"].isin([11, 12]), "sales"].sum() / orders_df["sales"].sum() * 100.0)
    dow_avg = daily_df.groupby("dow_name")["sales"].mean()

    return {
        "stl": stl_stats,
        "stationarity": stationarity,
        "anomalies": {
            "total_flagged_weeks": int(len(anomalies_df)),
            "consensus_anomalies_ge2": int((anomalies_df["methods_triggered"] >= 2).sum()),
            "positive_spikes": int((anomalies_df["anomaly_type"] == "Positive Spike").sum()),
            "unusual_drops": int((anomalies_df["anomaly_type"] == "Unusual Drop").sum()),
            "top_5_anomalies": [
                {
                    "week_ending": dt.strftime("%Y-%m-%d"),
                    "sales": round(float(r["sales"]), 2),
                    "z_score_raw": float(r["z_score_raw"]),
                    "stl_resid_z": float(r["stl_resid_z"]),
                    "methods_triggered": int(r["methods_triggered"]),
                    "type": str(r["anomaly_type"]),
                    "top_driver_order": str(r["top_driver_order"]),
                }
                for dt, r in anomalies_df.head(5).iterrows()
            ],
        },
        "yearly_summary": {
            str(int(yr)): {
                "sales": round(float(row["sales"]), 2),
                "profit": round(float(row["profit"]), 2),
                "orders": int(row["orders"]),
                "quantity": int(row["quantity"]),
                "yoy_growth_pct": None if pd.isna(row["yoy_sales_growth_pct"]) else round(float(row["yoy_sales_growth_pct"]), 2),
                "profit_margin_pct": round(float(row["profit_margin_pct"]), 2),
            }
            for yr, row in yearly.iterrows()
        },
        "seasonality_summary": {
            "peak_month": int(monthly_avg.idxmax()),
            "peak_month_avg_sales": round(float(monthly_avg.max()), 2),
            "trough_month": int(monthly_avg.idxmin()),
            "trough_month_avg_sales": round(float(monthly_avg.min()), 2),
            "peak_to_trough_ratio": round(float(monthly_avg.max() / monthly_avg.min()), 2),
            "q4_revenue_share_pct": round(q4_share, 2),
            "nov_dec_revenue_share_pct": round(nov_dec_share, 2),
            "best_dow": str(dow_avg.idxmax()),
            "best_dow_avg_sales": round(float(dow_avg.max()), 2),
            "worst_dow": str(dow_avg.idxmin()),
            "worst_dow_avg_sales": round(float(dow_avg.min()), 2),
        },
        "segments": segment_summary,
    }
