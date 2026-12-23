"""Chronological model training, tuning, recursive multi-step prediction, and comparison."""

from __future__ import annotations

import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from src import config
from src.evaluation import compute_metrics
from src.feature_engineering import (
    build_calendar_features,
    build_single_step_features,
    build_weekly_feature_matrix,
    get_calendar_only_cols,
)

warnings.filterwarnings("ignore")


def _fourier_exog(index: pd.DatetimeIndex, origin_date: pd.Timestamp, k_max: int = 3) -> pd.DataFrame:
    """Create Fourier seasonal regressors for weekly SARIMAX."""
    t = ((index - origin_date).days / 7.0).values
    period = 52.1775
    data = {}
    for k in range(1, k_max + 1):
        data[f"sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        data[f"cos_{k}"] = np.cos(2 * np.pi * k * t / period)
    return pd.DataFrame(data, index=index)


def forecast_seasonal_naive(train: pd.Series, test_index: pd.DatetimeIndex, period: int = 52) -> pd.Series:
    """Repeat values from `period` steps earlier (wrapping if horizon > period)."""
    vals = []
    hist = train.values
    for i in range(len(test_index)):
        idx = len(hist) - period + (i % period)
        vals.append(float(hist[idx]) if idx >= 0 else float(np.mean(hist)))
    return pd.Series(vals, index=test_index, name="Seasonal Naive")


def fit_predict_holtwinters(
    train: pd.Series,
    horizon: int,
    future_index: pd.DatetimeIndex,
    seasonal_periods: int = 52,
) -> tuple[pd.Series, Any, dict[str, Any]]:
    """Select best Holt-Winters ETS configuration on train AICc and forecast ahead."""
    candidates = [
        {"trend": "add", "damped_trend": True, "seasonal": "add"},
        {"trend": "add", "damped_trend": False, "seasonal": "add"},
        {"trend": "add", "damped_trend": True, "seasonal": "mul"},
        {"trend": None, "damped_trend": False, "seasonal": "add"},
    ]
    best_aicc = np.inf
    best_fit = None
    best_cfg = candidates[0]

    for cfg in candidates:
        try:
            model = ExponentialSmoothing(
                train,
                seasonal_periods=seasonal_periods,
                trend=cfg["trend"],
                damped_trend=cfg["damped_trend"],
                seasonal=cfg["seasonal"],
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True, use_brute=False)
            score = float(fit.aicc) if np.isfinite(fit.aicc) else float(fit.aic)
            if score < best_aicc:
                best_aicc = score
                best_fit = fit
                best_cfg = cfg
        except Exception:
            continue

    if best_fit is None:
        best_fit = ExponentialSmoothing(
            train,
            seasonal_periods=seasonal_periods,
            trend="add",
            seasonal="add",
        ).fit(optimized=True)

    fc = np.maximum(best_fit.forecast(horizon).values, 0.0)
    return pd.Series(fc, index=future_index, name="Holt-Winters ETS"), best_fit, {
        "params": best_cfg,
        "aicc": round(float(best_aicc), 2) if np.isfinite(best_aicc) else None,
    }


def fit_predict_weekly_sarimax(
    train: pd.Series,
    future_index: pd.DatetimeIndex,
    origin_date: pd.Timestamp,
) -> tuple[pd.Series, Any, dict[str, Any]]:
    """Fit Fourier-ARIMAX on weekly sales selecting order (p,d,q) by train AICc."""
    exog_train = _fourier_exog(train.index, origin_date, k_max=3)
    exog_future = _fourier_exog(future_index, origin_date, k_max=3)

    orders = [
        (0, 0, 1),
        (1, 0, 0),
        (1, 0, 1),
        (2, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
        (2, 1, 1),
    ]
    best_aicc = np.inf
    best_fit = None
    best_order = (1, 0, 1)

    for order in orders:
        try:
            model = SARIMAX(
                train,
                exog=exog_train,
                order=order,
                trend="c" if order[1] == 0 else "n",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = model.fit(disp=False, maxiter=200)
            score = float(fit.aicc) if np.isfinite(fit.aicc) else float(fit.aic)
            if score < best_aicc:
                best_aicc = score
                best_fit = fit
                best_order = order
        except Exception:
            continue

    fc = np.maximum(best_fit.forecast(steps=len(future_index), exog=exog_future).values, 0.0)
    return pd.Series(fc, index=future_index, name="SARIMA"), best_fit, {
        "order": list(best_order),
        "fourier_k": 3,
        "aicc": round(float(best_aicc), 2) if np.isfinite(best_aicc) else None,
    }


def recursive_ml_forecast(
    model: Any,
    history_series: pd.Series,
    future_index: pd.DatetimeIndex,
    origin_date: pd.Timestamp,
    feature_cols: list[str],
    clip_min: float = 0.0,
) -> pd.Series:
    """Strictly leakage-free recursive multi-step forecast.

    At every step `t` in `future_index`, lags and rolling statistics are computed
    ONLY from `history_series` containing training actuals and the model's own
    earlier predictions.
    """
    hist = history_series.copy()
    preds = []
    for dt in future_index:
        x_row = build_single_step_features(hist, dt, origin_date, feature_cols)
        y_hat = float(model.predict(x_row)[0])
        y_hat = max(clip_min, y_hat)
        preds.append(y_hat)
        hist.loc[dt] = y_hat
    return pd.Series(preds, index=future_index)


def one_step_ml_forecast(
    model: Any,
    X_test: pd.DataFrame,
    clip_min: float = 0.0,
) -> pd.Series:
    """Diagnostic 1-step-ahead prediction using observed actuals up to t-1."""
    preds = np.maximum(model.predict(X_test), clip_min)
    return pd.Series(preds, index=X_test.index)


def _cv_tune_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    candidates: list[tuple[dict[str, Any], Any]],
    n_splits: int = 4,
) -> tuple[Any, dict[str, Any], float]:
    """Select best hyperparameters using chronological expanding-window CV."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    best_rmse = np.inf
    best_params = candidates[0][0]
    best_factory = candidates[0][1]

    for params, estimator_fn in candidates:
        fold_rmses = []
        for tr_idx, va_idx in tscv.split(X_train):
            est = estimator_fn()
            est.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            pred = np.maximum(est.predict(X_train.iloc[va_idx]), 0.0)
            fold_rmses.append(float(np.sqrt(np.mean((y_train.iloc[va_idx].values - pred) ** 2))))
        mean_rmse = float(np.mean(fold_rmses))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_params = params
            best_factory = estimator_fn

    final_est = best_factory()
    final_est.fit(X_train, y_train)
    return final_est, best_params, round(best_rmse, 2)


def run_weekly_modeling(weekly_df: pd.DataFrame) -> dict[str, Any]:
    """Train and compare statistical + ML models on a strict chronological split."""
    origin_date = weekly_df.index.min()
    split_pos = len(weekly_df) - config.WEEKLY_TEST_HORIZON
    split_date = weekly_df.index[split_pos]

    train_series = weekly_df.iloc[:split_pos]["sales"].copy()
    test_series = weekly_df.iloc[split_pos:]["sales"].copy()
    test_index = test_series.index

    # Supervised feature matrix (all rows with complete lags/rolling windows)
    X_all, y_all, feature_cols = build_weekly_feature_matrix(weekly_df, origin_date=origin_date, drop_na=True)
    X_train = X_all.loc[X_all.index < split_date]
    y_train = y_all.loc[y_all.index < split_date]
    X_test = X_all.loc[X_all.index >= split_date]
    y_test_aligned = y_all.loc[y_all.index >= split_date]

    # Also build calendar+Fourier-only Ridge baseline (immune to recursive error drift!)
    cal_cols = get_calendar_only_cols(feature_cols)
    cal_train_all = build_calendar_features(train_series.index, origin_date=origin_date)
    cal_test_all = build_calendar_features(test_index, origin_date=origin_date)

    predictions: dict[str, pd.Series] = {}
    predictions_1step: dict[str, dict[str, float]] = {}
    cv_scores: dict[str, float | None] = {}
    model_meta: dict[str, Any] = {}
    fitted_models: dict[str, Any] = {}

    # 1. Seasonal Naive Baseline
    sn_pred = forecast_seasonal_naive(train_series, test_index, period=config.WEEKLY_SEASONAL_PERIOD)
    predictions["Seasonal Naive"] = sn_pred
    cv_scores["Seasonal Naive"] = None
    model_meta["Seasonal Naive"] = {"type": "Baseline", "params": {"period": 52}}

    # 2. Holt-Winters Exponential Smoothing
    hw_pred, hw_fit, hw_info = fit_predict_holtwinters(
        train_series, horizon=len(test_index), future_index=test_index, seasonal_periods=52
    )
    predictions["Holt-Winters ETS"] = hw_pred
    fitted_models["Holt-Winters ETS"] = hw_fit
    cv_scores["Holt-Winters ETS"] = None
    model_meta["Holt-Winters ETS"] = {"type": "Statistical", **hw_info}

    # 3. Fourier-SARIMAX
    sx_pred, sx_fit, sx_info = fit_predict_weekly_sarimax(train_series, test_index, origin_date)
    predictions["SARIMA"] = sx_pred
    fitted_models["SARIMA"] = sx_fit
    cv_scores["SARIMA"] = None
    model_meta["SARIMA"] = {"type": "Statistical", **sx_info}

    # 4. Ridge Regression (Direct Calendar + Fourier + Trend — zero recursive drift!)
    ridge_candidates = [
        ({"alpha": a}, lambda a=a: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=a))]))
        for a in [0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    ]
    ridge_fit, ridge_params, ridge_cv = _cv_tune_model(cal_train_all[cal_cols], train_series, ridge_candidates, n_splits=5)
    ridge_pred = pd.Series(np.maximum(ridge_fit.predict(cal_test_all[cal_cols]), 0.0), index=test_index, name="Ridge Regression")
    predictions["Ridge Regression"] = ridge_pred
    fitted_models["Ridge Regression"] = ridge_fit
    cv_scores["Ridge Regression"] = ridge_cv
    model_meta["Ridge Regression"] = {"type": "Linear ML (Direct)", "features": "Calendar+Fourier+Trend", "params": ridge_params}

    # 5. Random Forest Regressor (Recursive multi-step with full lag/rolling/calendar features)
    rf_candidates = [
        (
            {"n_estimators": 250, "max_depth": md, "min_samples_leaf": msl},
            lambda md=md, msl=msl: RandomForestRegressor(
                n_estimators=250, max_depth=md, min_samples_leaf=msl, random_state=config.RANDOM_STATE, n_jobs=-1
            ),
        )
        for md in [4, 6, 8]
        for msl in [2, 4]
    ]
    rf_fit, rf_params, rf_cv = _cv_tune_model(X_train, y_train, rf_candidates, n_splits=4)
    rf_pred = recursive_ml_forecast(rf_fit, train_series, test_index, origin_date, feature_cols)
    rf_pred.name = "Random Forest"
    predictions["Random Forest"] = rf_pred
    predictions_1step["Random Forest"] = compute_metrics(y_test_aligned, one_step_ml_forecast(rf_fit, X_test))
    fitted_models["Random Forest"] = rf_fit
    cv_scores["Random Forest"] = rf_cv
    model_meta["Random Forest"] = {"type": "Tree ML (Recursive)", "params": rf_params}

    # 6. LightGBM Regressor (Recursive multi-step)
    lgb_candidates = [
        (
            {"n_estimators": n, "learning_rate": lr, "num_leaves": nl, "min_child_samples": mcs},
            lambda n=n, lr=lr, nl=nl, mcs=mcs: LGBMRegressor(
                n_estimators=n,
                learning_rate=lr,
                num_leaves=nl,
                min_child_samples=mcs,
                subsample_for_bin=200,
                colsample_bytree=0.8,
                random_state=config.RANDOM_STATE,
                verbose=-1,
            ),
        )
        for (n, lr, nl, mcs) in [
            (80, 0.05, 7, 5),
            (150, 0.03, 7, 5),
            (120, 0.05, 15, 8),
            (200, 0.03, 15, 10),
        ]
    ]
    lgb_fit, lgb_params, lgb_cv = _cv_tune_model(X_train, y_train, lgb_candidates, n_splits=4)
    lgb_pred = recursive_ml_forecast(lgb_fit, train_series, test_index, origin_date, feature_cols)
    lgb_pred.name = "LightGBM"
    predictions["LightGBM"] = lgb_pred
    predictions_1step["LightGBM"] = compute_metrics(y_test_aligned, one_step_ml_forecast(lgb_fit, X_test))
    fitted_models["LightGBM"] = lgb_fit
    cv_scores["LightGBM"] = lgb_cv
    model_meta["LightGBM"] = {"type": "Gradient Boosting (Recursive)", "params": lgb_params}

    # 7. XGBoost Regressor (Recursive multi-step)
    xgb_candidates = [
        (
            {"n_estimators": n, "learning_rate": lr, "max_depth": md, "subsample": 0.85, "colsample_bytree": 0.8},
            lambda n=n, lr=lr, md=md: XGBRegressor(
                n_estimators=n,
                learning_rate=lr,
                max_depth=md,
                subsample=0.85,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=config.RANDOM_STATE,
                verbosity=0,
            ),
        )
        for (n, lr, md) in [
            (80, 0.05, 2),
            (150, 0.03, 3),
            (120, 0.05, 3),
            (200, 0.03, 4),
        ]
    ]
    xgb_fit, xgb_params, xgb_cv = _cv_tune_model(X_train, y_train, xgb_candidates, n_splits=4)
    xgb_pred = recursive_ml_forecast(xgb_fit, train_series, test_index, origin_date, feature_cols)
    xgb_pred.name = "XGBoost"
    predictions["XGBoost"] = xgb_pred
    predictions_1step["XGBoost"] = compute_metrics(y_test_aligned, one_step_ml_forecast(xgb_fit, X_test))
    fitted_models["XGBoost"] = xgb_fit
    cv_scores["XGBoost"] = xgb_cv
    model_meta["XGBoost"] = {"type": "Gradient Boosting (Recursive)", "params": xgb_params}

    # 8. Diverse Blend Ensemble: average of SARIMA + Holt-Winters ETS + best ML model (by train CV RMSE!)
    ml_cv_ranked = sorted(
        [(m, cv_scores[m]) for m in ("Ridge Regression", "Random Forest", "LightGBM", "XGBoost")],
        key=lambda x: x[1],
    )
    best_ml_cv_name = ml_cv_ranked[0][0]
    ensemble_members = ["SARIMA", "Holt-Winters ETS", best_ml_cv_name]
    ens_pred = pd.Series(
        np.mean([predictions[m].values for m in ensemble_members], axis=0),
        index=test_index,
        name="Ensemble (Top 3)",
    )
    predictions["Ensemble (Top 3)"] = ens_pred
    cv_scores["Ensemble (Top 3)"] = None
    model_meta["Ensemble (Top 3)"] = {
        "type": "Blend Ensemble",
        "members": ensemble_members,
        "selection_rule": "Statistical pair (SARIMA + Holt-Winters ETS) + best train-CV ML model",
    }

    # Build comparison table
    rows = []
    for name, pred in predictions.items():
        m = compute_metrics(test_series, pred)
        rows.append(
            {
                "Model": name,
                "Type": model_meta[name]["type"],
                "CV_RMSE": cv_scores[name],
                **m,
            }
        )
    comparison_df = pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    comparison_df.to_csv(config.MODEL_COMPARISON_PATH, index=False)

    # Extract feature importances from best tree model (by CV RMSE)
    tree_cv = sorted(
        [(m, cv_scores[m]) for m in ("Random Forest", "LightGBM", "XGBoost")],
        key=lambda x: x[1],
    )
    best_tree_name = tree_cv[0][0]
    best_tree_model = fitted_models[best_tree_name]
    feat_imp = pd.Series(best_tree_model.feature_importances_, index=feature_cols).sort_values(ascending=False)

    # Save best model bundle for reproducibility
    best_model_name = str(comparison_df.iloc[0]["Model"])
    joblib.dump(
        {
            "best_model_name": best_model_name,
            "best_ml_cv_name": best_ml_cv_name,
            "feature_cols": feature_cols,
            "cal_cols": cal_cols,
            "origin_date": origin_date,
            "ensemble_members": ensemble_members,
            "models": {k: fitted_models[k] for k in ("Ridge Regression", "Random Forest", "LightGBM", "XGBoost")},
        },
        config.BEST_MODEL_PATH,
    )

    return {
        "origin_date": origin_date,
        "split_date": split_date,
        "train_weeks": int(len(train_series)),
        "test_weeks": int(len(test_series)),
        "ml_train_rows": int(len(X_train)),
        "feature_cols": feature_cols,
        "cal_cols": cal_cols,
        "X_all": X_all,
        "train_series": train_series,
        "test_series": test_series,
        "predictions": predictions,
        "predictions_1step_metrics": predictions_1step,
        "comparison_df": comparison_df,
        "model_meta": model_meta,
        "fitted_models": fitted_models,
        "best_model_name": best_model_name,
        "best_ml_cv_name": best_ml_cv_name,
        "ensemble_members": ensemble_members,
        "best_tree_name": best_tree_name,
        "feature_importances": feat_imp,
    }


def run_monthly_benchmark(
    monthly_df: pd.DataFrame,
    weekly_preds: dict[str, pd.Series],
    best_weekly_name: str,
) -> dict[str, Any]:
    """Evaluate native monthly statistical models (12-month holdout) + aggregated weekly forecast."""
    split_pos = len(monthly_df) - config.MONTHLY_TEST_HORIZON
    train_m = monthly_df.iloc[:split_pos]["sales"].copy()
    test_m = monthly_df.iloc[split_pos:]["sales"].copy()
    test_idx = test_m.index

    preds_m: dict[str, pd.Series] = {}
    meta_m: dict[str, Any] = {}

    # 1. Monthly Seasonal Naive
    preds_m["Seasonal Naive (m=12)"] = forecast_seasonal_naive(train_m, test_idx, period=12)
    meta_m["Seasonal Naive (m=12)"] = {"type": "Baseline"}

    # 2. Monthly Holt-Winters ETS
    hw_m, _, hw_info = fit_predict_holtwinters(train_m, horizon=12, future_index=test_idx, seasonal_periods=12)
    preds_m["Holt-Winters ETS (m=12)"] = hw_m
    meta_m["Holt-Winters ETS (m=12)"] = {"type": "Statistical", **hw_info}

    # 3. Monthly SARIMA grid search (AICc on 36 train months)
    best_aicc = np.inf
    best_fit_s = None
    best_cfg = ((1, 0, 0), (1, 1, 0, 12))
    sarima_grid = [
        ((0, 0, 1), (0, 1, 0, 12)),
        ((1, 0, 0), (0, 1, 0, 12)),
        ((0, 1, 1), (0, 1, 0, 12)),
        ((1, 1, 0), (0, 1, 0, 12)),
        ((1, 0, 0), (1, 1, 0, 12)),
        ((0, 1, 1), (0, 1, 1, 12)),
        ((1, 0, 1), (0, 1, 0, 12)),
    ]
    for order, sorder in sarima_grid:
        try:
            fit = SARIMAX(
                train_m,
                order=order,
                seasonal_order=sorder,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=200)
            score = float(fit.aicc) if np.isfinite(fit.aicc) else float(fit.aic)
            if score < best_aicc:
                best_aicc = score
                best_fit_s = fit
                best_cfg = (order, sorder)
        except Exception:
            continue
    preds_m["SARIMA (m=12)"] = pd.Series(
        np.maximum(best_fit_s.forecast(steps=12).values, 0.0),
        index=test_idx,
        name="SARIMA (m=12)",
    )
    meta_m["SARIMA (m=12)"] = {
        "type": "Statistical",
        "order": list(best_cfg[0]),
        "seasonal_order": list(best_cfg[1]),
        "aicc": round(float(best_aicc), 2) if np.isfinite(best_aicc) else None,
    }

    # 4. Weekly best model aggregated to monthly totals (aligned on 2017 months)
    agg_w = weekly_preds[best_weekly_name].resample(config.MONTHLY_FREQ).sum()
    agg_w = agg_w.reindex(test_idx).fillna(agg_w.mean())
    preds_m[f"Aggregated Weekly ({best_weekly_name})"] = agg_w
    meta_m[f"Aggregated Weekly ({best_weekly_name})"] = {"type": "Bottom-Up Weekly"}

    rows = []
    for name, pred in preds_m.items():
        rows.append({"Model": name, "Type": meta_m[name]["type"], **compute_metrics(test_m, pred)})
    comp_m = pd.DataFrame(rows).sort_values("RMSE", ascending=True).reset_index(drop=True)
    comp_m.to_csv(config.MONTHLY_MODEL_COMPARISON_PATH, index=False)

    return {
        "train_months": int(len(train_m)),
        "test_months": int(len(test_m)),
        "comparison_df": comp_m,
        "predictions": preds_m,
        "meta": meta_m,
        "best_monthly_name": str(comp_m.iloc[0]["Model"]),
    }
