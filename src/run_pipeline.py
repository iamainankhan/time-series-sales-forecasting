"""End-to-end runner for the Time Series Sales Forecasting pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow running directly as `python src/run_pipeline.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.data_cleaning import run_cleaning_pipeline
from src.eda import run_eda_pipeline
from src.evaluation import (
    plot_actual_vs_predicted_monthly,
    plot_actual_vs_predicted_weekly,
    plot_feature_importance,
    plot_model_comparison,
    plot_residual_diagnostics,
    plot_split_and_features,
    residual_diagnostics,
)
from src.feature_engineering import write_feature_dictionary
from src.forecasting import (
    generate_monthly_future_forecast,
    generate_weekly_future_forecast,
    plot_future_forecasts,
)
from src.modeling import run_monthly_benchmark, run_weekly_modeling


def main() -> None:
    print("=" * 72)
    print("TASK 2 — TIME SERIES SALES FORECASTING PIPELINE")
    print("=" * 72)

    # 1. Data cleaning & aggregation
    print("[1/5] Loading, auditing, cleaning, and aggregating sales data...")
    clean_out = run_cleaning_pipeline(save=True)
    orders_df = clean_out["orders"]
    daily_df = clean_out["daily"]
    weekly_df = clean_out["weekly"]
    monthly_df = clean_out["monthly"]
    s_ord = clean_out["summary"]["orders"]
    s_wk = clean_out["summary"]["weekly"]
    print(
        f"      Cleaned {s_ord['cleaned_rows']:,} order lines "
        f"({s_ord['date_min']} to {s_ord['date_max']}), "
        f"total sales = ${s_ord['total_sales']:,.2f}"
    )
    print(
        f"      Daily: {len(daily_df)} days ({clean_out['summary']['daily']['zero_sales_days_filled']} zero-order filled) | "
        f"Weekly: {s_wk['complete_weeks']} complete weeks | "
        f"Monthly: {len(monthly_df)} months"
    )

    # 2. Exploratory analysis, STL decomposition, stationarity & anomaly detection
    print("[2/5] Running EDA, STL decomposition, ADF/KPSS tests, and anomaly detection...")
    eda_summary = run_eda_pipeline(orders_df, daily_df, weekly_df, monthly_df)
    print(
        f"      STL trend strength={eda_summary['stl']['trend_strength']:.3f}, "
        f"seasonal strength={eda_summary['stl']['seasonal_strength']:.3f}"
    )
    print(
        f"      Flagged anomalous weeks: {eda_summary['anomalies']['total_flagged_weeks']} "
        f"({eda_summary['anomalies']['consensus_anomalies_ge2']} consensus >=2 methods)"
    )

    # 3. Chronological weekly modeling & feature engineering
    print("[3/5] Engineering features and training forecasting models chronologically...")
    mod_out = run_weekly_modeling(weekly_df)
    write_feature_dictionary(mod_out["feature_cols"])
    plot_split_and_features(weekly_df, mod_out["split_date"], mod_out["X_all"])

    print(
        f"      Train: {mod_out['train_weeks']} weeks | Test: {mod_out['test_weeks']} weeks "
        f"(split = {mod_out['split_date'].strftime('%Y-%m-%d')})"
    )
    print(f"      Engineered features: {len(mod_out['feature_cols'])} | ML train rows (post-lag): {mod_out['ml_train_rows']}")
    print("\n      Weekly 52-Week Out-of-Sample Leaderboard:")
    print(mod_out["comparison_df"][["Model", "Type", "MAE", "RMSE", "MAPE_pct", "WAPE_pct", "Total_Rev_Err_pct"]].to_string(index=False))

    # 4. Monthly native benchmark + diagnostics + comparison plots
    print("\n[4/5] Running monthly benchmark and generating evaluation visuals...")
    monthly_bench = run_monthly_benchmark(monthly_df, mod_out["predictions"], mod_out["best_model_name"])
    print("\n      Monthly 12-Month Out-of-Sample Leaderboard:")
    print(monthly_bench["comparison_df"][["Model", "Type", "MAE", "RMSE", "MAPE_pct", "WAPE_pct"]].to_string(index=False))

    top_weekly = mod_out["comparison_df"]["Model"].head(4).tolist()
    plot_model_comparison(mod_out["comparison_df"], monthly_bench["comparison_df"])
    plot_actual_vs_predicted_weekly(weekly_df, mod_out["split_date"], mod_out["predictions"], top_weekly)
    plot_actual_vs_predicted_monthly(monthly_df, monthly_bench["predictions"], monthly_bench["best_monthly_name"])

    best_name = mod_out["best_model_name"]
    diag = residual_diagnostics(mod_out["test_series"], mod_out["predictions"][best_name])
    plot_residual_diagnostics(mod_out["test_series"], mod_out["predictions"][best_name], best_name, diag)
    plot_feature_importance(mod_out["feature_importances"], mod_out["best_tree_name"])

    # 5. Future sales forecasts (26 weeks + 12 months)
    print("\n[5/5] Refitting on full history and generating future sales forecasts...")
    w_fc, w_fc_summary = generate_weekly_future_forecast(weekly_df, mod_out)
    m_fc, m_fc_summary = generate_monthly_future_forecast(monthly_df, monthly_bench)
    plot_future_forecasts(weekly_df, w_fc, monthly_df, m_fc, best_name)

    print(
        f"      26-week forecast ({w_fc_summary['start_date']} to {w_fc_summary['end_date']}): "
        f"${w_fc_summary['total_forecast_sales']:,.2f} (YoY: {w_fc_summary['projected_yoy_growth_pct']:+.2f}%)"
    )
    print(
        f"      12-month forecast ({m_fc_summary['start_date']} to {m_fc_summary['end_date']}): "
        f"${m_fc_summary['total_forecast_sales']:,.2f} (YoY: {m_fc_summary['projected_annual_growth_pct']:+.2f}%)"
    )

    # Save structured JSON artifact for notebooks & report
    results = {
        "dataset": {
            "name": config.DATASET_NAME,
            "source_url": config.DATASET_SOURCE_URL,
        },
        "cleaning": clean_out["summary"],
        "eda": eda_summary,
        "weekly_modeling": {
            "split_date": mod_out["split_date"].strftime("%Y-%m-%d"),
            "train_weeks": mod_out["train_weeks"],
            "test_weeks": mod_out["test_weeks"],
            "ml_train_rows": mod_out["ml_train_rows"],
            "n_features": len(mod_out["feature_cols"]),
            "best_model": best_name,
            "best_ml_cv_model": mod_out["best_ml_cv_name"],
            "ensemble_members": mod_out["ensemble_members"],
            "best_tree_for_importance": mod_out["best_tree_name"],
            "top_10_features": [
                {"feature": str(k), "importance": round(float(v), 5)}
                for k, v in mod_out["feature_importances"].head(10).items()
            ],
            "leaderboard": mod_out["comparison_df"].to_dict(orient="records"),
            "model_metadata": mod_out["model_meta"],
            "one_step_ml_diagnostics": mod_out["predictions_1step_metrics"],
            "best_model_residual_diagnostics": diag,
        },
        "monthly_benchmark": {
            "train_months": monthly_bench["train_months"],
            "test_months": monthly_bench["test_months"],
            "best_model": monthly_bench["best_monthly_name"],
            "leaderboard": monthly_bench["comparison_df"].to_dict(orient="records"),
            "model_metadata": monthly_bench["meta"],
        },
        "future_forecast": {
            "weekly_26w": w_fc_summary,
            "monthly_12m": m_fc_summary,
        },
    }
    config.RESULTS_JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    viz_files = sorted(p.name for p in config.VIZ_DIR.glob("*.png"))
    print(f"\nDone! Saved {len(viz_files)} visualizations and pipeline_results.json.")


if __name__ == "__main__":
    main()
