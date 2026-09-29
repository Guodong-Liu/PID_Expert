"""Run the one-step Nonlinear simulation experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import original_pid, precompute_theta_scorecasts
from experiment_utils import (
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_LINESTYLES,
    METHOD_ORDER,
    run_dtaci_like_method,
    trailing_mean,
    trailing_median,
    write_csv,
)
from pid_expert import nonlinear_local_expert_grid, pid_expert_aggregation, pid_expert_aggregation_variants


ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = CODE_DIR / "data_simulation"
RESULT_DIR = CODE_DIR / "results" / "simulations"
PRESENTATION_ASSET_DIR = CODE_DIR / "results" / "presentation_assets"
PRESENTATION_DATA_DIR = PRESENTATION_ASSET_DIR / "data"
PRESENTATION_FIG_DIR = PRESENTATION_ASSET_DIR / "figures"

@dataclass(frozen=True)
class TimeSeriesConfig:

    name: str
    forecast_path: Path
    alpha: float
    scorecaster_warmup_length: int
    proportional_window: int
    aggregation_horizon: int
    bq_warmup_length: int
    adaptive_calibration_window: int
    evaluation_burn_in: int
    evaluation_window: int
    lr: float
    KI: float
    Csat: float
    expert_grid: str



def nonlinear_csat(Tg: int = 1000, delta: float = 0.01) -> float:

    log_T = np.log(Tg)
    return float(2.0 / np.pi * (np.ceil(log_T * delta) - 1.0 / log_T))


CONFIGS = (
    TimeSeriesConfig(
        name="Nonlinear",
        forecast_path=DATA_DIR / "nonlinear_onestep_forecasts.npz",
        alpha=0.1,
        scorecaster_warmup_length=500,
        proportional_window=500,
        aggregation_horizon=100,
        bq_warmup_length=500,
        adaptive_calibration_window=100,
        evaluation_burn_in=500,
        evaluation_window=100,
        lr=0.1,
        KI=0.5,
        Csat=nonlinear_csat(),
        expert_grid="nonlinear_local_343",
    ),
)


def load_scores(config: TimeSeriesConfig) -> tuple[np.ndarray, np.ndarray, int]:


    data = np.load(config.forecast_path)
    scores_full = np.asarray(data["scores"], dtype=float)
    y_full = np.asarray(data["y"], dtype=float)
    finite = np.isfinite(scores_full) & np.isfinite(y_full)
    first_valid = int(np.argmax(finite))
    return scores_full[finite], y_full[finite], first_valid


def naive_mae_scale(y: np.ndarray, evaluation_burn_in: int) -> float:

    y_arr = np.asarray(y, dtype=float)
    eval_y = y_arr[evaluation_burn_in:]
    if eval_y.size < 2:
        eval_y = y_arr
    diffs = np.abs(np.diff(eval_y))
    diffs = diffs[np.isfinite(diffs)]
    return float(max(np.mean(diffs), 1e-12))


def method_metrics(
    experiment: str,
    method: str,
    result: dict[str, Any],
    scores: np.ndarray,
    config: TimeSeriesConfig,
    msis_scale: float,
) -> dict[str, Any]:

    q = np.asarray(result["q"], dtype=float)
    if "aggregate_errors" in result:
        errors = np.asarray(result["aggregate_errors"], dtype=float)
    else:
        errors = np.asarray(result["errors"], dtype=float)

    widths = 2.0 * np.maximum(q, 0.0)
    eval_slice = slice(config.evaluation_burn_in, None)
    rolling_coverage = trailing_mean(1.0 - errors, config.evaluation_window)
    display_start = min(
        config.evaluation_burn_in + config.evaluation_window,
        q.size - 1,
    )
    excess = np.maximum(scores[eval_slice] - np.maximum(q[eval_slice], 0.0), 0.0)
    winkler = float(np.mean(widths[eval_slice] + (2.0 / config.alpha) * excess))
    msis = float(winkler / msis_scale)

    return {
        "experiment": experiment,
        "method": method,
        "scorecaster": "theta" if method in {"Original PID", "PID-expert"} else "none",
        "coverage": float(1.0 - np.mean(errors[eval_slice])),
        "mean_width": float(np.mean(widths[eval_slice])),
        "median_width": float(np.median(widths[eval_slice])),
        "min_rolling_coverage": float(np.min(rolling_coverage[display_start:])),
        "max_rolling_coverage": float(np.max(rolling_coverage[display_start:])),
        "winkler": winkler,
        "msis": msis,
        "msis_scale": float(msis_scale),
    }



def result_errors(result: dict[str, Any]) -> np.ndarray:

    key = "aggregate_errors" if "aggregate_errors" in result else "errors"
    return np.asarray(result[key], dtype=float)


def nonlinear_config() -> TimeSeriesConfig:

    for config in CONFIGS:
        if config.name == "Nonlinear":
            return config
    return CONFIGS[0]


def rolling_metric_arrays(result: dict[str, Any], window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    q = np.maximum(np.asarray(result["q"], dtype=float), 0.0)
    widths = 2.0 * q
    errors = result_errors(result)
    return (
        trailing_mean(1.0 - errors, window),
        trailing_mean(widths, window),
        trailing_median(widths, window),
    )


def auto_coverage_ylim(series: list[np.ndarray], start: int, target: float) -> tuple[float, float]:

    observed_parts = [arr[start:] for arr in series if arr.size > start]
    if not observed_parts:
        return max(0.0, target - 0.1), min(1.0, target + 0.1)
    observed = np.concatenate(observed_parts)
    observed = observed[np.isfinite(observed)]
    if observed.size == 0:
        return max(0.0, target - 0.1), min(1.0, target + 0.1)
    low = min(float(np.min(observed)), target) - 0.015
    high = max(float(np.max(observed)), target) + 0.015
    if high - low < 0.05:
        mid = 0.5 * (low + high)
        low, high = mid - 0.025, mid + 0.025
    return max(0.0, low), min(1.0, high)


def run_nonlinear_method_comparison() -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    TimeSeriesConfig,
    int,
]:

    config = nonlinear_config()
    scores, y, first_valid_score_index = load_scores(config)
    scorecasts = precompute_theta_scorecasts(
        scores,
        scorecaster_warmup_length=config.scorecaster_warmup_length,
    )
    msis_scale = naive_mae_scale(y, config.evaluation_burn_in)
    experts = nonlinear_local_expert_grid(config.Csat)

    original = original_pid(
        scores,
        alpha=config.alpha,
        eta=config.lr,
        KI=config.KI,
        Csat=config.Csat,
        proportional_window=config.proportional_window,
        q0=0.0,
        clip_q_min=-np.inf,
        scorecasts=scorecasts,
    )
    expert = pid_expert_aggregation(
        scores,
        alpha=config.alpha,
        aggregation_horizon=config.aggregation_horizon,
        proportional_window=config.proportional_window,
        bq_warmup_length=config.bq_warmup_length,
        q0=0.0,
        clip_q_min=0.0,
        scorecasts=scorecasts,
        experts=experts,
    )
    dtaci = run_dtaci_like_method(
        "DtACI",
        scores,
        alpha=config.alpha,
        adaptive_calibration_window=config.adaptive_calibration_window,
    )
    agaci = run_dtaci_like_method(
        "AgACI",
        scores,
        alpha=config.alpha,
        adaptive_calibration_window=config.adaptive_calibration_window,
    )

    methods = {
        "Original PID": original,
        "PID-expert": expert,
        "DtACI": dtaci,
        "AgACI": agaci,
    }
    methods.update({
        name: result
        for name, result in pid_expert_aggregation_variants(expert, scores).items()
        if name != "PID-expert"
    })
    rows = [
        method_metrics("Nonlinear", name, methods[name], scores, config, msis_scale)
        for name in METHOD_ORDER
    ]
    for row in rows:
        if row["method"] in {"PID-Expert Average", "PID-Expert Selection"}:
            row["scorecaster"] = "theta"
    return rows, methods, config, first_valid_score_index


def plot_nonlinear_method_rolling(
    methods: dict[str, dict[str, Any]],
    config: TimeSeriesConfig,
    first_valid_score_index: int,
    output_path: Path,
    *,
    slide_style: bool = False,
) -> Path:

    rc = {
        "font.size": 15,
        "axes.titlesize": 18,
        "axes.labelsize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
        "lines.linewidth": 2.8,
        "figure.dpi": 140,
        "savefig.dpi": 300,
    } if slide_style else {}

    with plt.rc_context(rc):
        first_result = next(iter(methods.values()))
        q_size = len(first_result["q"])
        start = min(
            config.evaluation_burn_in + config.evaluation_window,
            q_size - 1,
        )
        x = first_valid_score_index + np.arange(start, q_size)
        metric_data = {
            name: rolling_metric_arrays(result, config.evaluation_window)
            for name, result in methods.items()
        }

        fig, axes = plt.subplots(3, 1, figsize=(13.5, 9.2) if slide_style else (12.0, 8.5), sharex=True)
        for name in METHOD_ORDER:
            color = METHOD_COLORS[name]
            linestyle = METHOD_LINESTYLES[name]
            width = 3.4 if name == "PID-expert" else (2.4 if slide_style else 1.5)
            zorder = 4 if name == "PID-expert" else 2
            coverage, mean_width, median_width = metric_data[name]
            label = METHOD_LABELS[name]
            axes[0].plot(
                x,
                coverage[start:],
                color=color,
                linestyle=linestyle,
                linewidth=width,
                label=label,
                zorder=zorder,
            )
            axes[1].plot(
                x,
                mean_width[start:],
                color=color,
                linestyle=linestyle,
                linewidth=width,
                label=label,
                zorder=zorder,
            )
            axes[2].plot(
                x,
                median_width[start:],
                color=color,
                linestyle=linestyle,
                linewidth=width,
                label=label,
                zorder=zorder,
            )

        axes[0].axhline(1.0 - config.alpha, color="#555555", linestyle="--", linewidth=1.4)
        axes[0].set_ylim(auto_coverage_ylim([metric_data[name][0] for name in METHOD_ORDER], start, 1.0 - config.alpha))
        axes[0].set_ylabel("Rolling coverage")
        axes[1].set_ylabel("Rolling mean width")
        axes[2].set_ylabel("Rolling median width")
        axes[2].set_xlabel("Original time index")
        for ax in axes:
            ax.grid(True, alpha=0.22)
        handles, labels = axes[0].get_legend_handles_labels()
        legend_order = (0, 3, 1, 4, 2, 5)
        axes[0].legend(
            [handles[i] for i in legend_order],
            [labels[i] for i in legend_order],
            loc="upper center", bbox_to_anchor=(0.5, 1.27), ncol=3, frameon=False,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
    return output_path


def write_nonlinear_method_outputs() -> dict[str, Path]:

    rows, methods, config, first_valid_score_index = run_nonlinear_method_comparison()
    summary_path = write_csv(rows, RESULT_DIR / "nonlinear_four_method_summary.csv")
    presentation_summary_path = write_csv(rows, PRESENTATION_DATA_DIR / "nonlinear_four_method_summary.csv")
    presentation_plot_path = plot_nonlinear_method_rolling(
        methods,
        config,
        first_valid_score_index,
        PRESENTATION_FIG_DIR / "nonlinear_rolling_metrics.png",
        slide_style=True,
    )
    return {
        "summary": summary_path,
        "presentation_summary": presentation_summary_path,
        "presentation_plot": presentation_plot_path,
    }


def main() -> None:

    nonlinear_paths = write_nonlinear_method_outputs()
    print(f"nonlinear method summary: {nonlinear_paths['summary']}")
    print(f"nonlinear method plot: {nonlinear_paths['presentation_plot']}")


if __name__ == "__main__":
    main()



























