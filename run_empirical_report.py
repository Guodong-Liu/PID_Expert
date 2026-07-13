"""Generate real-data empirical CSV results and figures for PID-expert."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment_utils import METHOD_ORDER, run_empirical_calibration_methods, trailing_mean, write_csv
from forecast_models import (
    BIKESHARE_CONFIG,
    ENERGY_CONFIG,
    DatasetConfig,
    SeriesData,
    finite_start,
    forecast_models,
    load_energy_series,
    parse_datetime_column,
)

ALPHA = 0.1
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / "data_raw"
RESULT_DIR = CODE_DIR / "results"
DEFAULT_OUTPUT_DIR = RESULT_DIR / "empirical"
DEFAULT_RESULT_FILE = "empirical_all_methods.csv"

COLORS = {
    "Original PID": "#1f77b4",
    "PID-expert": "#d62728",
    "DtACI": "#2ca02c",
    "AgACI": "#9467bd",
}
MARKERS = {"Original PID": "o", "PID-expert": "s", "DtACI": "^", "AgACI": "D"}

DEFAULT_SINGLE_FORECASTS = ("last_value", "daily_naive", "ewma_trend")
DEFAULT_FORECASTS = (
    "last_value",
    "daily_naive",
    "ewma_trend",
    "all_models_average",
)
MODEL_LABELS = {
    "last_value": "Last value",
    "daily_naive": "Daily naive",
    "ewma_trend": "EWMA trend",
    "all_models_average": "Average: all models",
}

BIKE_ONE_YEAR_START = "2025-05-31 00:00:00"
BIKE_ONE_YEAR_END = "2026-05-31 23:00:00"
BIKE_ONE_YEAR_EVAL_BURN_IN = 168

NUMERIC_COLUMNS = {
    "coverage",
    "mean_width",
    "median_width",
    "min_rolling_coverage",
    "max_rolling_coverage",
    "winkler",
    "msis",
    "msis_scale",
    "eval_n",
    "score_n",
    "rolling_window",
    "eval_burn_in",
    "KI_rule",
    "pid_expert_M",
    "dtaci_agaci_gamma_count",
    "dtaci_eta",
    "dtaci_sigma",
    "dtaci_V_pin",
    "selected_rows",
    "raw_rows",
    "first_forecast_index",
}


def result_errors(result: dict[str, Any]) -> np.ndarray:

    if "aggregate_errors" in result:
        return np.asarray(result["aggregate_errors"], dtype=float)
    return np.asarray(result["errors"], dtype=float)


def load_bikeshare_period_series(path: Path, start: str, end: str) -> SeriesData:

    df = pd.read_csv(path)
    raw_rows = len(df)
    df = df.copy()
    df["time_hour"] = parse_datetime_column(df["time_hour"])
    df["usage_count"] = pd.to_numeric(df["usage_count"], errors="coerce")
    mask = (df["time_hour"] >= pd.Timestamp(start)) & (df["time_hour"] <= pd.Timestamp(end))
    sub = df.loc[mask, ["time_hour", "usage_count"]].dropna().sort_values("time_hour")
    return SeriesData(
        name="bikeshare",
        timestamps=sub["time_hour"].to_numpy(dtype="datetime64[ns]"),
        y=sub["usage_count"].to_numpy(dtype=float),
        source_path=path,
        raw_rows=raw_rows,
        selected_rows=len(sub),
    )


def seasonal_naive_mae_scale(y: np.ndarray, seasonal_period: int) -> float:

    y_arr = np.asarray(y, dtype=float)
    period = int(seasonal_period)
    if y_arr.size > period:
        diffs = np.abs(y_arr[period:] - y_arr[:-period])
    elif y_arr.size > 1:
        diffs = np.abs(np.diff(y_arr))
    else:
        diffs = np.asarray([1.0], dtype=float)
    finite = diffs[np.isfinite(diffs)]
    if finite.size == 0:
        return 1.0
    return max(float(np.mean(finite)), 1e-12)


def average_forecasts(forecasts: list[np.ndarray]) -> np.ndarray:

    stack = np.vstack([np.asarray(item, dtype=float) for item in forecasts])
    finite = np.all(np.isfinite(stack), axis=0)
    out = np.full(stack.shape[1], np.nan, dtype=float)
    out[finite] = np.mean(stack[:, finite], axis=0)
    return out


def build_forecast_cache(series: SeriesData, config: DatasetConfig) -> dict[str, np.ndarray]:

    available = forecast_models(config)
    cache: dict[str, np.ndarray] = {}
    for model_name, fn in available.items():
        print(f"[{series.name}] creating base forecast: {model_name}")
        forecast = np.asarray(fn(series.y, series.timestamps), dtype=float)
        cache[model_name] = forecast
    return cache


def default_forecast_choices(cache: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, str]]:

    outputs: dict[str, tuple[np.ndarray, str]] = {
        name: (cache[name], name) for name in DEFAULT_SINGLE_FORECASTS
    }
    all_names = sorted(cache)
    outputs["all_models_average"] = (
        average_forecasts([cache[name] for name in all_names]),
        "+".join(all_names),
    )
    return outputs


def calibration_method_metrics(
    dataset: str,
    model_name: str,
    method: str,
    result: dict[str, Any],
    scores: np.ndarray,
    config: DatasetConfig,
    msis_scale: float,
) -> dict[str, Any]:

    q = np.maximum(np.asarray(result["q"], dtype=float), 0.0)
    errors = result_errors(result)

    eval_start = min(config.eval_burn_in, scores.size - 1)
    display_start = min(config.eval_burn_in + config.rolling_window, scores.size - 1)
    widths = 2.0 * q
    cover = 1.0 - errors
    rolling_coverage = trailing_mean(cover, config.rolling_window)
    excess = np.maximum(scores - q, 0.0)
    interval_score = widths + (2.0 / ALPHA) * excess
    winkler_mean = float(np.mean(interval_score[eval_start:]))
    return {
        "dataset": dataset,
        "forecast_model": model_name,
        "family": MODEL_LABELS[model_name],
        "method": method,
        "coverage": float(np.mean(cover[eval_start:])),
        "mean_width": float(np.mean(widths[eval_start:])),
        "median_width": float(np.median(widths[eval_start:])),
        "min_rolling_coverage": float(np.min(rolling_coverage[display_start:])),
        "max_rolling_coverage": float(np.max(rolling_coverage[display_start:])),
        "winkler": winkler_mean,
        "msis": float(winkler_mean / msis_scale),
        "msis_scale": float(msis_scale),
        "eval_n": int(scores.size - eval_start),
        "score_n": int(scores.size),
        "rolling_window": int(config.rolling_window),
        "eval_burn_in": int(config.eval_burn_in),
    }


def run_dataset_experiment(dataset: str, series: SeriesData, config: DatasetConfig) -> list[dict[str, Any]]:

    msis_scale = seasonal_naive_mae_scale(series.y, config.daily_period)
    cache = build_forecast_cache(series, config)
    forecasts = default_forecast_choices(cache)
    rows: list[dict[str, Any]] = []

    for model_name in DEFAULT_FORECASTS:
        forecast, underlying = forecasts[model_name]
        print(f"[{dataset}] calibrating forecast choice: {model_name}")
        start = finite_start(forecast)
        y_aligned = series.y[start:]
        forecast_aligned = forecast[start:]
        mask = np.isfinite(forecast_aligned)
        if not np.all(mask):
            first_bad = int(np.argmax(~mask))
            y_aligned = y_aligned[:first_bad]
            forecast_aligned = forecast_aligned[:first_bad]
        scores = np.abs(y_aligned - forecast_aligned)

        methods, diag = run_empirical_calibration_methods(
            scores,
            alpha=ALPHA,
            window_length=config.rolling_window,
            warmup_length=config.rolling_window,
            q0=0.0,
            clip_q_min=0.0,
        )
        for method, result in methods.items():
            row = calibration_method_metrics(dataset, model_name, method, result, scores, config, msis_scale)
            row.update(
                {
                    "underlying_models": underlying,
                    "selected_rows": int(series.selected_rows),
                    "raw_rows": int(series.raw_rows),
                    "first_forecast_index": int(start),
                    "KI_rule": float(diag["KI_rule"]),
                    "pid_expert_M": int(diag["M_ki_rule"]),
                    "dtaci_agaci_gamma_count": 9,
                    "dtaci_agaci_gamma_grid": "0.001,0.002,0.004,0.008,0.016,0.032,0.064,0.128,0.256",
                    "dtaci_eta": diag.get("dtaci_eta"),
                    "dtaci_sigma": diag.get("dtaci_sigma"),
                    "dtaci_V_pin": diag.get("dtaci_V_pin"),
                    "forecast_selection_rule": "coverage_priority_common_names",
                }
            )
            rows.append(row)
        pid = next(row for row in rows if row["forecast_model"] == model_name and row["method"] == "PID-expert")
        print(f"  PID-expert {model_name}: coverage={pid['coverage']:.4f}, mean_width={pid['mean_width']:.3f}, MSIS={pid['msis']:.3f}")
    return rows


def ordered_result_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:

    model_idx = {name: i for i, name in enumerate(DEFAULT_FORECASTS)}
    return sorted(
        rows,
        key=lambda r: (
            str(r["dataset"]),
            model_idx.get(str(r["forecast_model"]), 999),
            METHOD_ORDER.index(str(r["method"])),
        ),
    )


def write_results_csv(rows: list[dict[str, Any]], path: Path) -> Path:

    fields = [
        "dataset", "forecast_model", "family", "method", "coverage", "mean_width", "median_width",
        "min_rolling_coverage", "max_rolling_coverage", "winkler", "msis", "msis_scale", "eval_n",
        "score_n", "rolling_window", "eval_burn_in", "KI_rule", "pid_expert_M", "dtaci_agaci_gamma_count",
        "dtaci_agaci_gamma_grid", "dtaci_eta", "dtaci_sigma", "dtaci_V_pin", "forecast_selection_rule",
        "underlying_models", "selected_rows", "raw_rows", "first_forecast_index",
    ]
    clean = [{field: row.get(field, "") for field in fields} for row in ordered_result_rows(rows)]
    return write_csv(clean, path)


def read_cached_results(path: Path, dataset: str) -> list[dict[str, Any]]:

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            if dataset != "all" and raw.get("dataset") != dataset:
                continue
            if raw.get("forecast_model") not in DEFAULT_FORECASTS:
                continue
            row: dict[str, Any] = dict(raw)
            for col in NUMERIC_COLUMNS:
                if row.get(col, "") != "":
                    row[col] = float(row[col])
            rows.append(row)
    return rows


def plot_dataset_results(rows: list[dict[str, Any]], dataset: str, outfile: Path) -> Path:

    model_names = [name for name in DEFAULT_FORECASTS if any(row["forecast_model"] == name for row in rows)]
    labels = [MODEL_LABELS[name] for name in model_names]
    x = np.arange(len(model_names))
    metrics = [("coverage", "Coverage"), ("mean_width", "Mean width"), ("median_width", "Median width"), ("msis", "MSIS")]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(15, 13), sharex=True)
    for ax, (metric, ylabel) in zip(axes, metrics):
        for method in METHOD_ORDER:
            values = []
            for model_name in model_names:
                match = [row for row in rows if row["forecast_model"] == model_name and row["method"] == method]
                values.append(float(match[0][metric]) if match else np.nan)
            ax.plot(x, values, marker=MARKERS[method], linewidth=1.8, markersize=5.5, color=COLORS[method], label=method)
        if metric == "coverage":
            ax.axhline(1.0 - ALPHA, color="black", linestyle="--", linewidth=1.0)
            vals = [float(row["coverage"]) for row in rows]
            ax.set_ylim(min(vals + [0.9]) - 0.01, max(vals + [0.9]) + 0.01)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.25)
        ax.set_title(f"{dataset}: {ylabel}")
    axes[0].legend(loc="best", fontsize=8, ncol=5)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels, rotation=25, ha="right")
    fig.tight_layout()
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outfile, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return outfile


def write_plots(rows: list[dict[str, Any]], output_dir: Path, skip_plots: bool) -> None:


    if skip_plots:
        return
    for dataset in ("energy", "bikeshare"):
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        if dataset_rows:
            plot_path = plot_dataset_results(dataset_rows, dataset, output_dir / f"{dataset}_empirical.png")
            print(f"plot: {plot_path}")


def run_default_experiment(args: argparse.Namespace) -> list[dict[str, Any]]:


    all_rows: list[dict[str, Any]] = []
    if args.dataset in {"all", "energy"}:
        energy_series = load_energy_series(DATA_DIR / "energy_data_sum_by_date.csv")
        all_rows.extend(run_dataset_experiment("energy", energy_series, ENERGY_CONFIG))

    if args.dataset in {"all", "bikeshare"}:
        bike_series = load_bikeshare_period_series(
            DATA_DIR / "capital_bikeshare_hourly_usage.csv",
            args.bike_start,
            args.bike_end,
        )
        bike_config = replace(
            BIKESHARE_CONFIG,
            display_name=f"Bikeshare {args.bike_start} to {args.bike_end}",
            eval_burn_in=int(args.bike_eval_burn_in),
        )
        all_rows.extend(run_dataset_experiment("bikeshare", bike_series, bike_config))
    return all_rows


def parse_args() -> argparse.Namespace:


    parser = argparse.ArgumentParser(description="Recompute Energy/Bikeshare empirical CSV results and figures.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--recompute",
        dest="recompute",
        action="store_true",
        help="rerun forecasts and calibration from data_raw (default)",
    )
    mode.add_argument(
        "--from-cache",
        dest="recompute",
        action="store_false",
        help="reuse the existing empirical result CSV instead of recomputing",
    )
    parser.set_defaults(recompute=True)
    parser.add_argument("--dataset", choices=["all", "energy", "bikeshare"], default="all")
    parser.add_argument("--output-dir", default=None, help="optional output directory")
    parser.add_argument("--skip-plots", action="store_true", help="skip figure generation")
    parser.add_argument("--bike-start", default=BIKE_ONE_YEAR_START, help="bikeshare start date")
    parser.add_argument("--bike-end", default=BIKE_ONE_YEAR_END, help="bikeshare end date")
    parser.add_argument("--bike-eval-burn-in", type=int, default=BIKE_ONE_YEAR_EVAL_BURN_IN, help="bikeshare burn-in excluded from evaluation")
    return parser.parse_args()


def main() -> None:


    args = parse_args()
    output_dir = Path(args.output_dir or DEFAULT_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.recompute:
        rows = run_default_experiment(args)
        csv_path = write_results_csv(rows, output_dir / DEFAULT_RESULT_FILE)
    else:
        rows = read_cached_results(DEFAULT_OUTPUT_DIR / DEFAULT_RESULT_FILE, args.dataset)
        csv_path = write_results_csv(rows, output_dir / DEFAULT_RESULT_FILE)

    print(f"csv: {csv_path}")
    write_plots(rows, output_dir, args.skip_plots)
    print(f"results: {output_dir}")


if __name__ == "__main__":
    main()


