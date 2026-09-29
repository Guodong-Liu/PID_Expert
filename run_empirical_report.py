"""Run the empirical experiments."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd

from experiment_utils import METHOD_ORDER, run_empirical_calibration_methods, trailing_mean
from forecast_models import (
    BIKESHARE_CONFIG,
    ENERGY_CONFIG,
    DISPLAY_MODELS,
    INITIAL_TRAINING_DAYS,
    R_MODELS,
    R_MODEL_LABELS,
    SEED,
    DatasetConfig,
    build_r_forecast_cache,
    load_bikeshare_series,
    load_energy_series,
)

ALPHA = 0.1
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / "data_raw"
DEFAULT_OUTPUT_DIR = CODE_DIR / "results" / "empirical"
PRESENTATION_DATA_DIR = CODE_DIR / "results" / "presentation_assets" / "data"
RESULT_FILE = "empirical_all_methods.csv"
DEFAULT_FORECASTS = DISPLAY_MODELS
MODEL_LABELS = R_MODEL_LABELS

def result_errors(result: dict[str, Any]) -> np.ndarray:

    if "aggregate_errors" in result:
        return np.asarray(result["aggregate_errors"], dtype=float)
    return np.asarray(result["errors"], dtype=float)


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

    eval_start = min(config.evaluation_burn_in, scores.size - 1)
    display_start = min(
        config.evaluation_burn_in + config.evaluation_window,
        scores.size - 1,
    )
    widths = 2.0 * q
    cover = 1.0 - errors
    rolling_coverage = trailing_mean(cover, config.evaluation_window)
    excess = np.maximum(scores - q, 0.0)
    interval_score = widths + (2.0 / ALPHA) * excess
    winkler_mean = float(np.mean(interval_score[eval_start:]))
    return {
        "dataset": dataset,
        "forecast_model": model_name,
        "family": MODEL_LABELS.get(model_name, model_name),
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
        "rolling_window": int(config.evaluation_window),
        "eval_burn_in": int(config.evaluation_burn_in),
    }



def evaluate_forecasts(series, config, predictions, initial_training_length=None):
    start = config.fit_window if initial_training_length is None else initial_training_length
    y = series.y[start:]
    timestamps = series.timestamps[start:]
    scale = seasonal_naive_mae_scale(series.y, config.daily_period)
    choices = {name: predictions[name] for name in DISPLAY_MODELS if name != "all_models_average"}
    choices["all_models_average"] = average_forecasts([predictions[m] for m in R_MODELS])
    all_rows, rolling_parts = [], []
    for model, prediction in choices.items():
        prediction = prediction[start:]
        scores = np.abs(y - prediction)
        print(f"[{series.name}] calibrating {model}", flush=True)
        methods, diag = run_empirical_calibration_methods(
            scores, alpha=ALPHA, proportional_window=config.proportional_window,
            aggregation_horizon=config.aggregation_horizon, bq_warmup_length=config.bq_warmup_length,
            adaptive_calibration_window=config.adaptive_calibration_window, q0=0.0, clip_q_min=0.0)
        for method in METHOD_ORDER:
            result = methods[method]
            q = np.asarray(result["q"])
            errors = result_errors(result)
            row = calibration_method_metrics(series.name, model, method, result, scores, config, scale)
            row.update(diag)
            row.update(family=R_MODEL_LABELS[model], first_forecast_index=start,
                       initial_training_days=start // config.daily_period,
                       forecast_start=str(pd.Timestamp(timestamps[0])),
                       evaluation_start=str(pd.Timestamp(timestamps[config.evaluation_burn_in])),
                       evaluation_end=str(pd.Timestamp(timestamps[-1])),
                       pid_expert_M=diag["M_ki_rule"], dtaci_agaci_gamma_count=9,
                       underlying_models="+".join(R_MODELS) if model == "all_models_average" else model)
            all_rows.append(row)
            if method == "PID-expert":
                pid = row
            roll_start = config.evaluation_burn_in + config.evaluation_window
            rolling_parts.append(pd.DataFrame({
                "dataset": series.name, "forecast_model": model, "method": method,
                "timestamp": timestamps[roll_start:],
                "rolling_coverage": trailing_mean(1 - errors, config.evaluation_window)[roll_start:],
                "rolling_mean_width": trailing_mean(2 * q, config.evaluation_window)[roll_start:]}))
        print(f"  PID-Expert: coverage={pid['coverage']:.4f}, width={pid['mean_width']:.3f}, "
              f"MSIS={pid['msis']:.3f}", flush=True)
    return all_rows, pd.concat(rolling_parts, ignore_index=True)


def remove_legacy_outputs(output_dir: Path) -> None:
    for name in (
        "figures",
        "forecast_cache",
        "trajectories",
        "bikeshare_method_summary.csv",
        "bikeshare_rolling_metrics.csv.gz",
        "empirical_all_method.csv",
        "energy_method_summary.csv",
        "energy_rolling_metrics.csv.gz",
        "forecast_diagnostics.csv",
        "forecast_summary.csv",
        "run_manifest.json",
        "verification.json",
    ):
        path = output_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()



def run_experiment(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    remove_legacy_outputs(output_dir)
    if not args.recompute:
        return

    all_rows = []
    PRESENTATION_DATA_DIR.mkdir(parents=True, exist_ok=True)
    datasets = [
        (load_bikeshare_series(DATA_DIR / "capital_bikeshare_hourly_usage.csv"), BIKESHARE_CONFIG),
    ]
    if args.dataset == "all":
        datasets.insert(0, (load_energy_series(DATA_DIR / "energy_data_sum_by_date_excl2_clean.csv"), ENERGY_CONFIG))
    with TemporaryDirectory(prefix="pid_expert_forecasts_") as temporary_cache:
        for series, config in datasets:
            start = INITIAL_TRAINING_DAYS[series.name] * config.daily_period
            predictions, _, _ = build_r_forecast_cache(
                series, config, Path(temporary_cache), rscript=args.rscript,
                workers=args.workers, seed=SEED, refit_days=1, slow_refit_days=7,
                initial_training_length=start)
            rows, rolling = evaluate_forecasts(series, config, predictions, start)
            all_rows.extend(rows)
            rolling.to_csv(PRESENTATION_DATA_DIR / f"{series.name}_rolling_metrics.csv.gz", index=False)

    pd.DataFrame(all_rows).to_csv(output_dir / RESULT_FILE, index=False)
    print(f"Empirical results: {output_dir / RESULT_FILE}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recompute", dest="recompute", action="store_true",
                      help="recompute point forecasts and calibration (default)")
    mode.add_argument("--from-cache", dest="recompute", action="store_false",
                      help="keep the saved empirical result without recomputing")
    parser.set_defaults(recompute=True)
    parser.add_argument("--dataset", choices=("bikeshare", "all"), default="bikeshare")
    parser.add_argument("--rscript", default=None)
    parser.add_argument("--workers", type=int, default=3, help="concurrent R model jobs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()
