"""Point forecast models and data loading for the real-data empirical study."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

ForecastFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset-specific experiment configuration."""

    name: str
    display_name: str
    daily_period: int
    weekly_period: int
    fit_window: int
    refit_every: int
    proportional_window: int
    aggregation_horizon: int
    bq_warmup_length: int
    adaptive_calibration_window: int
    evaluation_window: int
    evaluation_burn_in: int


@dataclass(frozen=True)
class SeriesData:
    """Loaded univariate time series."""

    name: str
    timestamps: np.ndarray
    y: np.ndarray
    source_path: Path
    raw_rows: int
    selected_rows: int


ENERGY_CONFIG = DatasetConfig(
    name="energy",
    display_name="Energy last 100 days",
    daily_period=96,
    weekly_period=672,
    fit_window=2688,
    refit_every=96,
    proportional_window=672,
    aggregation_horizon=672,
    bq_warmup_length=672,
    adaptive_calibration_window=672,
    evaluation_window=672,
    evaluation_burn_in=672,
)

BIKESHARE_CONFIG = DatasetConfig(
    name="bikeshare",
    display_name="Bikeshare 2025-2026",
    daily_period=24,
    weekly_period=168,
    fit_window=672,
    refit_every=24,
    proportional_window=168,
    aggregation_horizon=168,
    bq_warmup_length=168,
    adaptive_calibration_window=168,
    evaluation_window=168,
    evaluation_burn_in=168,
)

ENERGY_START = "2025-09-24 00:00:00"
ENERGY_END = "2026-01-01 23:45:00"
BIKESHARE_START = "2025-01-01 00:00:00"
BIKESHARE_END = "2026-05-31 23:00:00"


def parse_datetime_column(values: pd.Series) -> pd.Series:
    """Parse a datetime column and fail clearly on bad values."""

    parsed = pd.to_datetime(values, errors="coerce")
    return parsed


def load_energy_series(path: Path) -> SeriesData:
    """Load the energy series used in the empirical experiments."""

    df = pd.read_csv(path)
    raw_rows = len(df)
    df = df.copy()
    df["DATE"] = parse_datetime_column(df["DATE"])
    df["Value(kWh)"] = pd.to_numeric(df["Value(kWh)"], errors="coerce")
    mask = (df["DATE"] >= pd.Timestamp(ENERGY_START)) & (df["DATE"] <= pd.Timestamp(ENERGY_END))
    sub = df.loc[mask, ["DATE", "Value(kWh)"]].dropna().sort_values("DATE")
    return SeriesData(
        name="energy",
        timestamps=sub["DATE"].to_numpy(dtype="datetime64[ns]"),
        y=sub["Value(kWh)"].to_numpy(dtype=float),
        source_path=path,
        raw_rows=raw_rows,
        selected_rows=len(sub),
    )


def load_bikeshare_series(path: Path) -> SeriesData:
    """Load the bikeshare series used in the empirical experiments."""

    df = pd.read_csv(path)
    raw_rows = len(df)
    df = df.copy()
    df["time_hour"] = parse_datetime_column(df["time_hour"])
    df["usage_count"] = pd.to_numeric(df["usage_count"], errors="coerce")
    mask = (df["time_hour"] >= pd.Timestamp(BIKESHARE_START)) & (df["time_hour"] <= pd.Timestamp(BIKESHARE_END))
    sub = df.loc[mask, ["time_hour", "usage_count"]].dropna().sort_values("time_hour")
    return SeriesData(
        name="bikeshare",
        timestamps=sub["time_hour"].to_numpy(dtype="datetime64[ns]"),
        y=sub["usage_count"].to_numpy(dtype=float),
        source_path=path,
        raw_rows=raw_rows,
        selected_rows=len(sub),
    )


def finite_start(forecast: np.ndarray) -> int:
    """Return the first finite forecast index."""

    finite = np.isfinite(forecast)
    return int(np.argmax(finite))


def last_value_forecast(y: np.ndarray) -> np.ndarray:
    forecast = np.full(y.size, np.nan, dtype=float)
    forecast[1:] = y[:-1]
    return forecast


def seasonal_shift_forecast(y: np.ndarray, period: int) -> np.ndarray:
    forecast = np.full(y.size, np.nan, dtype=float)
    forecast[period:] = y[:-period]
    return forecast


def seasonal_aggregate_forecast(y: np.ndarray, *, period: int, n_seasons: int, agg: str) -> np.ndarray:
    forecast = np.full(y.size, np.nan, dtype=float)
    for t in range(period * n_seasons, y.size):
        values = np.asarray([y[t - k * period] for k in range(1, n_seasons + 1)], dtype=float)
        if agg == "mean":
            forecast[t] = float(np.mean(values))
        elif agg == "median":
            forecast[t] = float(np.median(values))
    return forecast


def daily_weekly_blend_forecast(y: np.ndarray, config: DatasetConfig) -> np.ndarray:
    forecast = np.full(y.size, np.nan, dtype=float)
    for t in range(config.weekly_period, y.size):
        forecast[t] = 0.5 * y[t - config.daily_period] + 0.5 * y[t - config.weekly_period]
    return forecast


def lag_feature_matrix(y: np.ndarray, indices: np.ndarray, *, daily_period: int, weekly_period: int) -> np.ndarray:
    idx = np.asarray(indices, dtype=int)
    daily_angle = 2.0 * np.pi * (idx % daily_period) / float(daily_period)
    weekly_angle = 2.0 * np.pi * (idx % weekly_period) / float(weekly_period)
    return np.column_stack(
        [
            y[idx - 1],
            y[idx - 2],
            y[idx - daily_period],
            y[idx - weekly_period],
            np.sin(daily_angle),
            np.cos(daily_angle),
            np.sin(weekly_angle),
            np.cos(weekly_angle),
        ]
    )


def fit_standardized_ridge(X: np.ndarray, y: np.ndarray, ridge_alpha: float) -> dict[str, np.ndarray | float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    x_mean = np.mean(X, axis=0)
    x_std = np.where(np.std(X, axis=0) > 1e-12, np.std(X, axis=0), 1.0)
    y_mean = float(np.mean(y))
    y_std = float(np.std(y)) if float(np.std(y)) > 1e-12 else 1.0
    Xs = (X - x_mean) / x_std
    ys = (y - y_mean) / y_std
    gram = Xs.T @ Xs + float(ridge_alpha) * np.eye(Xs.shape[1])
    rhs = Xs.T @ ys
    coef = np.linalg.solve(gram, rhs)
    return {"coef": coef, "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std}


def predict_standardized_ridge(model: dict[str, np.ndarray | float], X: np.ndarray) -> np.ndarray:
    Xs = (np.asarray(X, dtype=float) - np.asarray(model["x_mean"], dtype=float)) / np.asarray(model["x_std"], dtype=float)
    return float(model["y_mean"]) + float(model["y_std"]) * (Xs @ np.asarray(model["coef"], dtype=float))


def rolling_lag_ridge_forecast(
    y: np.ndarray,
    *,
    daily_period: int,
    weekly_period: int,
    fit_window: int,
    refit_every: int,
    ridge_alpha: float = 1.0,
    clip_nonnegative: bool = True,
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    first_target = weekly_period + fit_window
    forecasts = np.full(y.size, np.nan, dtype=float)
    model: dict[str, np.ndarray | float] | None = None
    for t in range(first_target, y.size):
        if model is None or (t - first_target) % refit_every == 0:
            train_idx = np.arange(t - fit_window, t, dtype=int)
            X_train = lag_feature_matrix(y, train_idx, daily_period=daily_period, weekly_period=weekly_period)
            model = fit_standardized_ridge(X_train, y[train_idx], ridge_alpha)
        X_pred = lag_feature_matrix(y, np.asarray([t], dtype=int), daily_period=daily_period, weekly_period=weekly_period)
        pred = float(predict_standardized_ridge(model, X_pred)[0])
        forecasts[t] = max(pred, 0.0) if clip_nonnegative else pred
    return forecasts


def lag_ridge_forecast(y: np.ndarray, *, config: DatasetConfig, fit_window: int, log_scale: bool) -> np.ndarray:
    local_config = replace(config, fit_window=fit_window)
    if log_scale:
        y_model = np.log1p(np.maximum(y, 0.0))
        forecast_log = rolling_lag_ridge_forecast(
            y_model,
            daily_period=local_config.daily_period,
            weekly_period=local_config.weekly_period,
            fit_window=local_config.fit_window,
            refit_every=local_config.refit_every,
            clip_nonnegative=False,
        )
        return np.maximum(np.expm1(forecast_log), 0.0)
    return rolling_lag_ridge_forecast(
        y,
        daily_period=local_config.daily_period,
        weekly_period=local_config.weekly_period,
        fit_window=local_config.fit_window,
        refit_every=local_config.refit_every,
        clip_nonnegative=True,
    )


def sarimax_online_forecast(
    y: np.ndarray,
    *,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    fit_window: int,
    refit_every: int,
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    forecast = np.full(y.size, np.nan, dtype=float)
    for block_start in range(fit_window, y.size, refit_every):
        history = y[block_start - fit_window : block_start]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = SARIMAX(
                history,
                order=order,
                seasonal_order=seasonal_order,
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=80)
        current = result
        for t in range(block_start, min(block_start + refit_every, y.size)):
            forecast[t] = float(np.asarray(current.forecast(steps=1)).reshape(-1)[0])
            current = current.append([y[t]], refit=False)
    return np.maximum(forecast, 0.0)


def ets_block_forecast(
    y: np.ndarray,
    *,
    seasonal_periods: int,
    fit_window: int,
    refit_every: int,
    trend: str | None = "add",
    seasonal: str | None = "add",
) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    forecast = np.full(y.size, np.nan, dtype=float)
    for block_start in range(fit_window, y.size, refit_every):
        history = y[block_start - fit_window : block_start]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ExponentialSmoothing(
                history,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=False)
            steps = min(refit_every, y.size - block_start)
            path = np.asarray(fitted.forecast(steps), dtype=float)
        forecast[block_start : block_start + path.size] = path
    return np.maximum(forecast, 0.0)


def ewma_trend_forecast(y: np.ndarray, config: DatasetConfig) -> np.ndarray:
    """EWMA-smoothed local trend forecast with a seasonal anchor."""
    y = np.asarray(y, dtype=float)
    forecast = np.full(y.size, np.nan, dtype=float)
    first_target = int(config.weekly_period)
    if y.size <= first_target:
        return forecast
    lam = 0.94
    initial_history = y[:first_target]
    var = float(np.var(np.diff(initial_history)))
    scale_floor = max(float(np.std(initial_history)), 1.0)
    for t in range(first_target, y.size):
        delta = y[t - 1] - y[t - 2]
        if t > first_target:
            var = lam * var + (1.0 - lam) * delta * delta
        vol = float(np.sqrt(max(var, 1e-12)))
        shrink = 1.0 / (1.0 + vol / scale_floor)
        seasonal_anchor = y[t - config.weekly_period]
        local_trend_pred = y[t - 1] + shrink * delta
        forecast[t] = 0.75 * local_trend_pred + 0.25 * seasonal_anchor
    return np.maximum(forecast, 0.0)

def mlp_calendar_forecast(
    y: np.ndarray,
    timestamps: np.ndarray,
    *,
    config: DatasetConfig,
    fit_window: int,
    refit_every: int,
    include_calendar: bool = True,
) -> np.ndarray:
    """Rolling one-step MLP autoregression with optional calendar features."""
    y = np.asarray(y, dtype=float)
    ts = pd.to_datetime(timestamps)
    forecast = np.full(y.size, np.nan, dtype=float)
    first_target = max(fit_window, 2)

    def build_features(indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=int)
        cols = [y[idx - 1], y[idx - 2]]
        if include_calendar:
            minute_of_day = ts[idx].hour.to_numpy(dtype=float) * 60.0 + ts[idx].minute.to_numpy(dtype=float)
            day_slot = minute_of_day / (24.0 * 60.0)
            week_slot = (ts[idx].dayofweek.to_numpy(dtype=float) + day_slot) / 7.0
            cols.extend([
                np.sin(2.0 * np.pi * day_slot),
                np.cos(2.0 * np.pi * day_slot),
                np.sin(2.0 * np.pi * week_slot),
                np.cos(2.0 * np.pi * week_slot),
            ])
        return np.column_stack(cols)

    for block_start in range(first_target, y.size, refit_every):
        train_start = max(2, block_start - fit_window)
        train_idx = np.arange(train_start, block_start, dtype=int)
        if train_idx.size < 20:
            continue
        X_train = build_features(train_idx)
        hidden_size = max(3, min(10, (X_train.shape[1] + 1) // 2 + 3))
        model = TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(
                    hidden_layer_sizes=(hidden_size,),
                    activation="logistic",
                    solver="lbfgs",
                    alpha=0.01,
                    max_iter=300,
                    random_state=123,
                ),
            ),
            transformer=StandardScaler(),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            model.fit(X_train, y[train_idx])
            block_end = min(block_start + refit_every, y.size)
            X_pred = build_features(np.arange(block_start, block_end, dtype=int))
            forecast[block_start:block_end] = model.predict(X_pred)
    return np.maximum(forecast, 0.0)


def forecast_models(config: DatasetConfig) -> dict[str, ForecastFn]:
    """Return the forecast models for one dataset."""

    models: dict[str, ForecastFn] = {
        "last_value": lambda y, ts: last_value_forecast(y),
        "daily_naive": lambda y, ts: seasonal_shift_forecast(y, config.daily_period),
        "weekly_naive": lambda y, ts: seasonal_shift_forecast(y, config.weekly_period),
        "daily_weekly_blend": lambda y, ts: daily_weekly_blend_forecast(y, config),
        "weekly_mean_4": lambda y, ts: seasonal_aggregate_forecast(y, period=config.weekly_period, n_seasons=4, agg="mean"),
        "weekly_median_4": lambda y, ts: seasonal_aggregate_forecast(y, period=config.weekly_period, n_seasons=4, agg="median"),
        "arima_201": lambda y, ts: sarimax_online_forecast(
            y,
            order=(2, 0, 1),
            seasonal_order=(0, 0, 0, 0),
            fit_window=config.fit_window,
            refit_every=config.weekly_period,
        ),
        "ets_daily": lambda y, ts: ets_block_forecast(
            y,
            seasonal_periods=config.daily_period,
            fit_window=config.fit_window,
            refit_every=config.weekly_period,
        ),
        "ewma_trend": lambda y, ts: ewma_trend_forecast(y, config),
        "mlp_calendar": lambda y, ts: mlp_calendar_forecast(
            y,
            ts,
            config=config,
            fit_window=config.fit_window,
            refit_every=config.weekly_period,
            include_calendar=True,
        ),
    }
    if config.name == "energy":
        models.update(
            {
                "lag_ridge_2688": lambda y, ts: lag_ridge_forecast(y, config=config, fit_window=2688, log_scale=False),
                "log_lag_ridge_1344": lambda y, ts: lag_ridge_forecast(y, config=config, fit_window=1344, log_scale=True),
                "log_lag_ridge_2688": lambda y, ts: lag_ridge_forecast(y, config=config, fit_window=2688, log_scale=True),
            }
        )
    else:
        models.update(
            {
                "lag_ridge_672": lambda y, ts: lag_ridge_forecast(y, config=config, fit_window=672, log_scale=False),
                "log_lag_ridge_336": lambda y, ts: lag_ridge_forecast(y, config=config, fit_window=336, log_scale=True),
                "log_lag_ridge_672": lambda y, ts: lag_ridge_forecast(y, config=config, fit_window=672, log_scale=True),
            }
        )
    return models





