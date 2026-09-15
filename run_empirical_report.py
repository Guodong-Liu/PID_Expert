"""Run the fixed Energy and Bikeshare empirical experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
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



def evaluate_forecasts(series, config, predictions, output_dir, initial_training_length=None):
    start = config.fit_window if initial_training_length is None else initial_training_length
    y = series.y[start:]
    timestamps = series.timestamps[start:]
    scale = seasonal_naive_mae_scale(series.y, config.daily_period)
    choices = {name: predictions[name] for name in DISPLAY_MODELS if name != "all_models_average"}
    choices["all_models_average"] = average_forecasts([predictions[m] for m in R_MODELS])
    all_rows, forecast_rows, rolling_parts = [], [], []
    trace_dir = output_dir / "trajectories" / series.name
    trace_dir.mkdir(parents=True, exist_ok=True)
    for model, prediction in choices.items():
        prediction = prediction[start:]
        scores = np.abs(y - prediction)
        print(f"[{series.name}] calibrating {model}", flush=True)
        methods, diag = run_empirical_calibration_methods(
            scores, alpha=ALPHA, proportional_window=config.proportional_window,
            aggregation_horizon=config.aggregation_horizon, bq_warmup_length=config.bq_warmup_length,
            adaptive_calibration_window=config.adaptive_calibration_window, q0=0.0, clip_q_min=0.0)
        trace_parts = []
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
            roll_start = config.evaluation_burn_in + config.evaluation_window
            trace = pd.DataFrame({"timestamp": timestamps, "y": y, "prediction": prediction,
                                  "score": scores, "q": q, "error": errors,
                                  "lower": prediction - q, "upper": prediction + q,
                                  "method": method, "forecast_model": model,
                                  "dataset": series.name,
                                  "evaluated": np.arange(len(y)) >= config.evaluation_burn_in})
            trace_parts.append(trace)
            rolling_parts.append(pd.DataFrame({
                "dataset": series.name, "forecast_model": model, "method": method,
                "timestamp": timestamps[roll_start:],
                "rolling_coverage": trailing_mean(1 - errors, config.evaluation_window)[roll_start:],
                "rolling_mean_width": trailing_mean(2 * q, config.evaluation_window)[roll_start:]}))
        pd.concat(trace_parts, ignore_index=True).to_csv(trace_dir / f"{model}.csv.gz", index=False)
        burn = config.evaluation_burn_in
        forecast_rows.append({"dataset": series.name, "forecast_model": model,
                              "mae": float(scores[burn:].mean()),
                              "rmse": float(np.sqrt(np.mean((y[burn:] - prediction[burn:]) ** 2))),
                              "warmup_score_max": float(scores[:burn].max()),
                              "warmup_score_q90": float(np.quantile(scores[:burn], .9)),
                              "eval_n": len(y) - burn})
        pd.DataFrame(all_rows).to_csv(output_dir / f"{series.name}_method_summary.csv", index=False)
        pid = all_rows[-1]
        print(f"  PID-Expert: coverage={pid['coverage']:.4f}, width={pid['mean_width']:.3f}, "
              f"MSIS={pid['msis']:.3f}", flush=True)
    rolling = pd.concat(rolling_parts, ignore_index=True)
    rolling.to_csv(output_dir / f"{series.name}_rolling_metrics.csv.gz", index=False)
    return all_rows, forecast_rows



def run_experiment(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.recompute:
        if not args.skip_plots:
            from run_presentation_assets import build_r_empirical_figures
            build_r_empirical_figures(output_dir)
        return

    all_rows, forecast_rows, diagnostics, manifests = [], [], [], {}
    datasets = (
        (load_energy_series(DATA_DIR / "energy_data_sum_by_date.csv"), ENERGY_CONFIG),
        (load_bikeshare_series(DATA_DIR / "capital_bikeshare_hourly_usage.csv"), BIKESHARE_CONFIG),
    )
    for series, config in datasets:
        start = INITIAL_TRAINING_DAYS[series.name] * config.daily_period
        predictions, info, settings = build_r_forecast_cache(
            series, config, output_dir / "forecast_cache", rscript=args.rscript,
            workers=args.workers, seed=SEED, refit_days=1, slow_refit_days=7,
            force=args.force_refit, initial_training_length=start)
        rows, forecast_info = evaluate_forecasts(series, config, predictions, output_dir, start)
        all_rows.extend(rows)
        forecast_rows.extend(forecast_info)
        for item in info:
            item["cache_file"] = Path(item["cache_file"]).resolve().relative_to(output_dir.resolve()).as_posix()
        diagnostics.extend(info)
        manifests[series.name] = settings

    pd.DataFrame(all_rows).to_csv(output_dir / "empirical_all_methods.csv", index=False)
    pd.DataFrame(forecast_rows).to_csv(output_dir / "forecast_summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output_dir / "forecast_diagnostics.csv", index=False)
    manifest = {
        "datasets": manifests, "initial_training_days": INITIAL_TRAINING_DAYS,
        "display_models": DISPLAY_MODELS, "average_models": list(R_MODELS),
        "seed": SEED, "python": platform.python_version(),
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "source_hashes": {name: hashlib.sha256((CODE_DIR / name).read_bytes()).hexdigest()
                          for name in ("baselines.py", "pid_expert.py", "experiment_utils.py",
                                       "forecast_models.py", "run_empirical_report.py")},
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not args.skip_plots:
        from run_presentation_assets import build_r_empirical_figures
        build_r_empirical_figures(output_dir)
    print(f"Empirical results: {output_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--recompute", dest="recompute", action="store_true",
                      help="recompute calibration; reuse matching point forecasts (default)")
    mode.add_argument("--from-cache", dest="recompute", action="store_false",
                      help="rebuild figures from saved empirical results")
    parser.set_defaults(recompute=True)
    parser.add_argument("--rscript", default=None)
    parser.add_argument("--workers", type=int, default=3, help="concurrent R model jobs")
    parser.add_argument("--force-refit", action="store_true",
                        help="regenerate all six R point forecast paths")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    run_experiment(parse_args())


if __name__ == "__main__":
    main()

