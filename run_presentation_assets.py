
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import csv
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


ADVISOR_DIR = Path(__file__).resolve().parent
PRESENTATION_ASSET_DIR = ADVISOR_DIR / "results" / "presentation_assets"
FIG_DIR = PRESENTATION_ASSET_DIR / "figures"
DATA_DIR = PRESENTATION_ASSET_DIR / "data"
EMPIRICAL_RESULT_DIR = ADVISOR_DIR / "results" / "empirical"

sys.path.insert(0, str(ADVISOR_DIR))

from experiment_utils import (  # noqa: E402
    SCENARIOS,
    generate_mu,
    run_empirical_calibration_methods,
    summarize_by_group,
    trailing_mean,
    write_csv,
)
from forecast_models import (  # noqa: E402
    BIKESHARE_CONFIG,
    ENERGY_CONFIG,
    DatasetConfig,
    SeriesData,
    finite_start,
    load_energy_series,
)
from run_empirical_report import (  # noqa: E402
    ALPHA,
    BIKE_ONE_YEAR_END,
    BIKE_ONE_YEAR_EVAL_BURN_IN,
    BIKE_ONE_YEAR_START,
    DATA_DIR as EMPIRICAL_RAW_DATA_DIR,
    DEFAULT_FORECASTS,
    MODEL_LABELS,
    build_forecast_cache,
    default_forecast_choices,
    load_bikeshare_period_series,
    result_errors,
)
from run_gibbs_experiments import (  # noqa: E402
    CONFIG as GIBBS_CONFIG,
    METHOD_ORDER,
    local_smooth,
    mean_and_se,
    new_interval_moments,
    update_interval_moments,
    _run_one_trial,
)


PRESENTATION_COLORS = {
    "Original PID": "#111111",
    "PID-expert": "#d62728",
    "PID-expert aggregation": "#d62728",
    "DtACI": "#5f6368",
    "AgACI": "#aeb4bb",
}
PRESENTATION_LABELS = {
    "Original PID": "Conformal PID",
    "PID-expert": "PID-Expert",
    "PID-expert aggregation": "PID-Expert",
    "DtACI": "DtACI",
    "AgACI": "AgACI",
}
EMPIRICAL_METHOD_COLORS = {
    "Original PID": "#111111",
    "PID-expert": "#d62728",
    "DtACI": "#666666",
    "AgACI": "#b5b5b5",
}
EMPIRICAL_METHOD_LINESTYLES = {
    "Original PID": "-",
    "PID-expert": "-",
    "DtACI": "--",
    "AgACI": ":",
}
EMPIRICAL_DATASET_TITLES = {
    "energy": "Energy consumption",
    "bikeshare": "Capital Bikeshare",
}
BOXPLOT_FACET_LABELS = {
    "last_value": "Last value",
    "daily_naive": "Daily naive",
    "ewma_trend": "EWMA",
    "all_models_average": "All-model avg",
}


def set_presentation_style() -> None:

    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.titlesize": 18,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "lines.linewidth": 2.8,
            "figure.dpi": 140,
            "savefig.dpi": 300,
        }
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

def build_nonlinear_assets() -> None:

    sim_data = ADVISOR_DIR / "results" / "simulations" / "nonlinear_four_method_summary.csv"
    sim_plot = ADVISOR_DIR / "results" / "simulations" / "nonlinear_four_method_rolling_metrics.png"
    presentation_plot = FIG_DIR / "nonlinear_rolling_metrics.png"

    shutil.copy2(sim_data, DATA_DIR / "nonlinear_four_method_summary.csv")
    if not presentation_plot.exists() and sim_plot.exists():
        shutil.copy2(sim_plot, presentation_plot)


def build_nonlinear_scatter() -> None:

    all_path = ADVISOR_DIR / "results" / "simulations" / "expert_comparison" / "expert_oracle_all_experts_nonlinear_theta.csv"
    selected_path = ADVISOR_DIR / "results" / "simulations" / "expert_comparison" / "expert_oracle_selected_methods_nonlinear_theta.csv"
    if not all_path.exists() or not selected_path.exists():
        return

    experts: list[dict[str, str]] = []
    with all_path.open(newline="", encoding="utf-8") as f:
        experts = list(csv.DictReader(f))
    selected: list[dict[str, str]] = []
    with selected_path.open(newline="", encoding="utf-8") as f:
        selected = list(csv.DictReader(f))

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    ax.scatter(
        [float(row["mean_width"]) for row in experts],
        [float(row["coverage"]) for row in experts],
        color="#9aa0a6",
        alpha=0.45,
        s=42,
        label="PID controllers",
    )
    ax.axhline(0.9, color="#333333", linestyle="--", linewidth=1.4, label="Target coverage")

    markers = {
        "original_pid": ("D", "#111111"),
        "pid_expert_aggregation": ("*", "#d62728"),
        "best_feasible": ("o", "#2f9e44"),
        "best_evaluation_winkler": ("o", "#6c757d"),
        "worst_coverage": ("o", "#adb5bd"),
    }
    labels = {
        "original_pid": "Conformal PID",
        "pid_expert_aggregation": "PID-Expert",
        "best_feasible": "Best feasible expert",
        "best_evaluation_winkler": "Best MSIS expert",
        "worst_coverage": "Worst coverage expert",
    }
    for row in selected:
        role = row["role"]
        if role not in markers:
            continue
        marker, color = markers[role]
        size = 650 if role == "pid_expert_aggregation" else 120
        label = labels.get(role, role)
        ax.scatter(
            float(row["mean_width"]),
            float(row["coverage"]),
            marker=marker,
            color=color,
            edgecolor="black",
            linewidth=1.6 if role == "pid_expert_aggregation" else 0.7,
            s=size,
            label=label,
            zorder=5,
        )
        if role == "pid_expert_aggregation":
            ax.annotate(
                "PID-Expert",
                (float(row["mean_width"]), float(row["coverage"])),
                xytext=(10, -16),
                textcoords="offset points",
                fontsize=13,
                fontweight="bold",
                color="#d62728",
            )
        expert_id = row.get("expert", "")
        if expert_id:
            ax.annotate(
                f"E{expert_id}",
                (float(row["mean_width"]), float(row["coverage"])),
                xytext=(7, 6),
                textcoords="offset points",
                fontsize=12,
            )

    ax.set_xlabel("Mean width")
    ax.set_ylabel("Coverage")
    ax.set_title("Nonlinear: expert coverage-width geometry")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best", fontsize=11, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "nonlinear_expert_scatter.png", bbox_inches="tight")
    plt.close(fig)


def update_presentation_moments(accumulator: dict[str, np.ndarray | int], series: dict[str, np.ndarray]) -> None:

    update_interval_moments(accumulator, series)


def plot_presentation_mu(mu_by_scenario: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14, 3.9), squeeze=False)
    for ax, scenario in zip(axes[0], SCENARIOS):
        mu = mu_by_scenario[scenario]
        plotted = local_smooth(mu, 50) if scenario == "smooth" else mu
        ax.plot(np.arange(mu.size), plotted, color="#111111", linewidth=2.5)
        if scenario == "jump":
            for marker in (2000, 4000):
                ax.axvline(marker, color="#777777", linestyle="--", linewidth=1.2)
        ax.set_title(scenario)
        ax.set_xlabel("Time")
        ax.grid(True, alpha=0.22)
    axes[0, 0].set_ylabel(r"$\mu_t$")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "gibbs_mu_trajectories.png", bbox_inches="tight")
    plt.close(fig)


def add_gibbs_shift_markers(ax: plt.Axes, scenario: str) -> None:

    if scenario == "jump":
        for marker in (2000, 4000):
            ax.axvline(marker, color="#777777", linestyle="--", linewidth=1.1)


def plot_presentation_gibbs_scenario(
    scenario: str,
    moments: dict[str, dict[str, np.ndarray | int]],
) -> None:

    config = replace(GIBBS_CONFIG)
    x = np.arange(config.T)
    start = min(max(config.eval_burn_in + config.rolling_window - 1, 0), config.T - 1)
    target = 1.0 - config.alpha
    title_name = {
        "stationary": "stationary",
        "smooth": "smooth shift",
        "jump": "jump shift",
    }.get(scenario, scenario)

    def method_line(ax: plt.Axes, method: str, mean: np.ndarray, se: np.ndarray, start_idx: int) -> None:
        color = PRESENTATION_COLORS[method]
        width = 3.4 if method == "PID-expert" else 2.4
        zorder = 4 if method == "PID-expert" else 2
        ax.plot(
            x[start_idx:],
            mean[start_idx:],
            color=color,
            linewidth=width,
            label=PRESENTATION_LABELS.get(method, method),
            zorder=zorder,
        )
        ax.fill_between(
            x[start_idx:],
            mean[start_idx:] - 1.96 * se[start_idx:],
            mean[start_idx:] + 1.96 * se[start_idx:],
            color=color,
            alpha=0.10 if method == "PID-expert" else 0.08,
            linewidth=0,
        )

    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    coverage_series = []
    for method in METHOD_ORDER:
        n = int(moments[method]["n"])
        mean, se = mean_and_se(
            np.asarray(moments[method]["rolling_coverage"], dtype=float),
            np.asarray(moments[method]["rolling_coverage_sq"], dtype=float),
            n,
        )
        coverage_series.append(mean)
        method_line(ax, method, mean, se, start)
    ax.axhline(target, color="#333333", linestyle="--", linewidth=1.4)
    add_gibbs_shift_markers(ax, scenario)
    ax.set_ylim(auto_coverage_ylim(coverage_series, start, target))
    ax.set_title(f"Gibbs {title_name}: rolling coverage")
    ax.set_xlabel("Time")
    ax.set_ylabel("Rolling coverage")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"gibbs_rolling_coverage_{scenario}.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    for method in METHOD_ORDER:
        n = int(moments[method]["n"])
        mean, se = mean_and_se(
            np.asarray(moments[method]["rolling_mean_width"], dtype=float),
            np.asarray(moments[method]["rolling_mean_width_sq"], dtype=float),
            n,
        )
        method_line(ax, method, mean, se, start)
    add_gibbs_shift_markers(ax, scenario)
    ax.set_title(f"Gibbs {title_name}: rolling mean width")
    ax.set_xlabel("Time")
    ax.set_ylabel("Rolling mean width")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"gibbs_rolling_mean_width_{scenario}.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12.5, 4.6))
    gap_start = config.eval_burn_in
    for method in METHOD_ORDER:
        n = int(moments[method]["n"])
        mean, se = mean_and_se(
            np.asarray(moments[method]["instant_gap"], dtype=float),
            np.asarray(moments[method]["instant_gap_sq"], dtype=float),
            n,
        )
        mean = local_smooth(mean, 50)
        se = local_smooth(se, 50)
        method_line(ax, method, mean, se, gap_start)
    add_gibbs_shift_markers(ax, scenario)
    ax.set_title(f"Gibbs {title_name}: instant coverage gap")
    ax.set_xlabel("Time")
    ax.set_ylabel(r"$|\mathrm{coverage}_t - 0.9|$")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best", ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"gibbs_instant_coverage_gap_{scenario}.png", bbox_inches="tight")
    plt.close(fig)


def build_gibbs_assets() -> None:

    config = replace(GIBBS_CONFIG)
    interval_rows: list[dict[str, float | str | int]] = []
    mu_by_scenario: dict[str, np.ndarray] = {}
    interval_moments: dict[str, dict[str, dict[str, np.ndarray | int]]] = {}
    tasks: list[tuple[int, str, int, Any]] = []

    for scenario_index, scenario in enumerate(SCENARIOS):
        mu_rng = np.random.default_rng(config.seed + 10000 * scenario_index)
        mu_by_scenario[scenario] = generate_mu(scenario, config.T, mu_rng)
        interval_moments[scenario] = {method: new_interval_moments(config.T) for method in METHOD_ORDER}
        for trial in range(config.n_trials):
            tasks.append((scenario_index, scenario, trial, config))

    completed_by_scenario = {scenario: 0 for scenario in SCENARIOS}

    def consume_result(
        result: tuple[
            str,
            list[dict[str, float | str | int]],
            dict[str, dict[str, np.ndarray]],
        ]
    ) -> None:
        scenario, interval_part, series_by_method = result
        interval_rows.extend(interval_part)
        for method, series in series_by_method.items():
            update_presentation_moments(interval_moments[scenario][method], series)
        completed_by_scenario[scenario] += 1
        if completed_by_scenario[scenario] == config.n_trials:
            print(f"built Gibbs presentation assets for {scenario}", flush=True)

    print(
        f"building Gibbs presentation assets: scenarios={len(SCENARIOS)}, "
        f"trials={config.n_trials}, workers={config.n_workers}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=config.n_workers) as executor:
        futures = [executor.submit(_run_one_trial, task) for task in tasks]
        for future in futures:
            consume_result(future.result())

    summary = summarize_by_group(
        interval_rows,
        ["coverage", "mean_width", "median_width", "min_rolling_coverage", "mean_instant_gap"],
    )
    write_csv(summary, DATA_DIR / "gibbs_interval_summary.csv")
    plot_presentation_mu(mu_by_scenario)
    for scenario in SCENARIOS:
        plot_presentation_gibbs_scenario(scenario, interval_moments[scenario])


def build_real_data_timeseries() -> None:

    energy_path = ADVISOR_DIR / "data_raw" / "energy_data_sum_by_date.csv"
    bike_path = ADVISOR_DIR / "data_raw" / "capital_bikeshare_hourly_usage.csv"

    energy = pd.read_csv(energy_path)
    energy["DATE"] = pd.to_datetime(energy["DATE"])
    energy_start = pd.Timestamp("2025-09-24 00:00:00")
    energy_end = pd.Timestamp("2026-01-01 23:45:00")
    energy = energy[(energy["DATE"] >= energy_start) & (energy["DATE"] <= energy_end)].copy()
    energy_value = energy["Value(kWh)"].astype(float) / 1000.0

    fig, ax = plt.subplots(figsize=(12.8, 4.5))
    ax.plot(energy["DATE"], energy_value, color="#111111", linewidth=1.6)
    ax.set_title("Energy data: full experiment window")
    ax.set_xlabel("Date")
    ax.set_ylabel(r"Energy use ($10^3$ kWh)")
    ax.grid(True, alpha=0.22)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "energy_timeseries.png", bbox_inches="tight")
    plt.close(fig)

    bike = pd.read_csv(bike_path)
    bike["time_hour"] = pd.to_datetime(bike["time_hour"])
    bike_start = pd.Timestamp("2025-05-31 00:00:00")
    bike_end = pd.Timestamp("2026-05-31 23:00:00")
    bike = bike[(bike["time_hour"] >= bike_start) & (bike["time_hour"] <= bike_end)].copy()

    fig, ax = plt.subplots(figsize=(12.8, 4.5))
    ax.plot(bike["time_hour"], bike["usage_count"].astype(float), color="#111111", linewidth=1.25)
    ax.set_title("Capital Bikeshare: full experiment window")
    ax.set_xlabel("Date")
    ax.set_ylabel("Usage count (rides/hour)")
    ax.grid(True, alpha=0.22)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "bikeshare_timeseries.png", bbox_inches="tight")
    plt.close(fig)


def rolling_metric_frame(
    dataset: str,
    series: SeriesData,
    config: DatasetConfig,
) -> pd.DataFrame:
    """Recompute the reported methods and retain their rolling trajectories."""

    forecast_cache = build_forecast_cache(series, config)
    forecast_choices = default_forecast_choices(forecast_cache)
    frames: list[pd.DataFrame] = []

    for model_name in DEFAULT_FORECASTS:
        forecast, _ = forecast_choices[model_name]
        print(f"[{dataset}] rolling metrics: {model_name}")
        start = finite_start(forecast)
        y_aligned = np.asarray(series.y[start:], dtype=float)
        forecast_aligned = np.asarray(forecast[start:], dtype=float)
        timestamps = np.asarray(series.timestamps[start:])

        finite = np.isfinite(forecast_aligned)
        if not np.all(finite):
            first_bad = int(np.argmax(~finite))
            y_aligned = y_aligned[:first_bad]
            forecast_aligned = forecast_aligned[:first_bad]
            timestamps = timestamps[:first_bad]

        scores = np.abs(y_aligned - forecast_aligned)
        methods, _ = run_empirical_calibration_methods(
            scores,
            alpha=ALPHA,
            window_length=config.rolling_window,
            warmup_length=config.rolling_window,
            q0=0.0,
            clip_q_min=0.0,
        )
        display_start = min(
            config.eval_burn_in + config.rolling_window,
            scores.size - 1,
        )

        for method in METHOD_ORDER:
            result: dict[str, Any] = methods[method]
            errors = result_errors(result)
            q = np.maximum(np.asarray(result["q"], dtype=float), 0.0)
            rolling_coverage = trailing_mean(1.0 - errors, config.rolling_window)
            rolling_mean_width = trailing_mean(2.0 * q, config.rolling_window)
            selected = slice(display_start, scores.size)
            frames.append(
                pd.DataFrame(
                    {
                        "dataset": dataset,
                        "forecast_model": model_name,
                        "forecast_label": MODEL_LABELS[model_name],
                        "method": method,
                        "timestamp": pd.to_datetime(timestamps[selected]),
                        "rolling_coverage": rolling_coverage[selected],
                        "rolling_mean_width": rolling_mean_width[selected],
                        "rolling_window": int(config.rolling_window),
                        "eval_burn_in": int(config.eval_burn_in),
                    }
                )
            )

    return pd.concat(frames, ignore_index=True)


def empirical_width_scale(dataset: str) -> tuple[float, str]:
    """Return a readable scale and label for interval width."""

    if dataset == "energy":
        return 1000.0, r"Rolling mean width ($10^3$ kWh)"
    return 1.0, "Rolling mean width (rides/hour)"


def empirical_coverage_limits(values: np.ndarray) -> tuple[float, float]:
    """Choose a compact coverage range without clipping observed values."""

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    lower = min(float(np.min(finite)), 1.0 - ALPHA)
    upper = max(float(np.max(finite)), 1.0 - ALPHA)
    span = max(upper - lower, 0.04)
    pad = 0.08 * span
    return max(0.0, lower - pad), min(1.0, upper + pad)


def plot_rolling_boxplots(
    frame: pd.DataFrame,
    dataset: str,
    output_dir: Path,
) -> Path:
    """Draw compact Wang-style horizontal boxplots."""

    width_scale, width_label = empirical_width_scale(dataset)
    panel_height = 0.5
    row_spacing = 0.075
    bottom_margin = 0.115
    top_margin = 0.985
    figure_height = panel_height * (4 + 3 * row_spacing) / (top_margin - bottom_margin)
    fig, axes = plt.subplots(4, 2, figsize=(14.4, figure_height), sharex="col")
    method_spacing = 0.04
    box_height = 0.03
    positions = np.arange(len(METHOD_ORDER) - 1, -1, -1) * method_spacing
    coverage_limits = empirical_coverage_limits(frame["rolling_coverage"].to_numpy(dtype=float))

    for row_index, model_name in enumerate(DEFAULT_FORECASTS):
        model_frame = frame.loc[frame["forecast_model"] == model_name]
        coverage_data = [
            model_frame.loc[model_frame["method"] == method, "rolling_coverage"].to_numpy(dtype=float)
            for method in METHOD_ORDER
        ]
        width_data = [
            model_frame.loc[model_frame["method"] == method, "rolling_mean_width"].to_numpy(dtype=float)
            / width_scale
            for method in METHOD_ORDER
        ]

        for col_index, values in enumerate((coverage_data, width_data)):
            ax = axes[row_index, col_index]
            artists = ax.boxplot(
                values,
                positions=positions,
                vert=False,
                patch_artist=True,
                showfliers=False,
                widths=box_height,
                manage_ticks=False,
                medianprops={"color": "#333333", "linewidth": 1.65},
                whiskerprops={"color": "#4d4d4d", "linewidth": 0.9},
                capprops={"color": "#4d4d4d", "linewidth": 0.9},
            )
            for method_index, (box, method) in enumerate(zip(artists["boxes"], METHOD_ORDER)):
                is_pid_expert = method == "PID-expert"
                edge = "#d62728" if is_pid_expert else "#4d4d4d"
                box.set_facecolor("#fde0dd" if is_pid_expert else "#ffffff")
                box.set_edgecolor(edge)
                box.set_linewidth(1.4 if is_pid_expert else 1.0)
                artists["medians"][method_index].set_color(edge)
                artists["medians"][method_index].set_linewidth(1.8)
                for item in artists["whiskers"][2 * method_index : 2 * method_index + 2]:
                    item.set_color(edge)
                for item in artists["caps"][2 * method_index : 2 * method_index + 2]:
                    item.set_color(edge)

            ax.set_yticks(positions)
            ax.set_yticklabels(METHOD_ORDER, fontsize=8.8)
            y_padding = 0.02
            ax.set_ylim(-y_padding, positions[0] + y_padding)
            ax.set_facecolor("#f8f8f8")
            ax.grid(axis="x", color="#dddddd", linewidth=0.7)
            ax.grid(axis="y", color="#eeeeee", linewidth=0.55)
            ax.set_axisbelow(True)
            ax.tick_params(axis="x", labelsize=8.8, pad=2)
            ax.tick_params(axis="y", pad=2, length=2.5)
            for spine in ax.spines.values():
                spine.set_color("#555555")
                spine.set_linewidth(0.75)

            if col_index == 0:
                ax.axvline(1.0 - ALPHA, color="#d62728", linestyle="--", linewidth=1.2)
                ax.set_xlim(*coverage_limits)
            else:
                pid_median = float(np.median(width_data[METHOD_ORDER.index("PID-expert")]))
                ax.axvline(pid_median, color="#2455d6", linestyle="--", linewidth=1.2)
                strip = Rectangle(
                    (1.001, 0.0),
                    0.19,
                    1.0,
                    transform=ax.transAxes,
                    facecolor="#d9d9d9",
                    edgecolor="#555555",
                    linewidth=0.7,
                    clip_on=False,
                )
                ax.add_patch(strip)
                ax.text(
                    1.096,
                    0.5,
                    BOXPLOT_FACET_LABELS[model_name],
                    transform=ax.transAxes,
                    rotation=0,
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    clip_on=False,
                )

            if row_index < len(DEFAULT_FORECASTS) - 1:
                ax.tick_params(axis="x", labelbottom=False)

    axes[-1, 0].set_xlabel("Rolling coverage", fontsize=10.5)
    axes[-1, 1].set_xlabel(width_label, fontsize=10.5)
    fig.subplots_adjust(
        left=0.11,
        right=0.945,
        bottom=bottom_margin,
        top=top_margin,
        hspace=row_spacing,
        wspace=0.27,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{dataset}_rolling_boxplots.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return png_path


def plot_rolling_trajectories(
    frame: pd.DataFrame,
    dataset: str,
    output_dir: Path,
) -> Path:
    """Draw trajectories after the common forecast-model start time."""

    width_scale, width_label = empirical_width_scale(dataset)
    model_starts = frame.groupby("forecast_model", observed=True)["timestamp"].min()
    common_start = pd.Timestamp(model_starts.max())
    common_frame = frame.loc[pd.to_datetime(frame["timestamp"]) >= common_start].copy()
    common_end = pd.Timestamp(common_frame["timestamp"].max())

    fig, axes = plt.subplots(4, 2, figsize=(16.5, 14.0), sharex="col")
    fig.suptitle(
        f"{EMPIRICAL_DATASET_TITLES[dataset]}: rolling metric trajectories",
        fontsize=19,
        fontweight="bold",
        y=0.995,
    )

    for row_index, model_name in enumerate(DEFAULT_FORECASTS):
        model_frame = common_frame.loc[common_frame["forecast_model"] == model_name]
        coverage_ax = axes[row_index, 0]
        width_ax = axes[row_index, 1]

        for method in METHOD_ORDER:
            method_frame = model_frame.loc[model_frame["method"] == method]
            linewidth = 2.2 if method == "PID-expert" else 1.35
            zorder = 4 if method == "PID-expert" else 2
            coverage_ax.plot(
                method_frame["timestamp"],
                method_frame["rolling_coverage"],
                color=EMPIRICAL_METHOD_COLORS[method],
                linestyle=EMPIRICAL_METHOD_LINESTYLES[method],
                linewidth=linewidth,
                label=method,
                zorder=zorder,
            )
            width_ax.plot(
                method_frame["timestamp"],
                method_frame["rolling_mean_width"] / width_scale,
                color=EMPIRICAL_METHOD_COLORS[method],
                linestyle=EMPIRICAL_METHOD_LINESTYLES[method],
                linewidth=linewidth,
                label=method,
                zorder=zorder,
            )

        coverage_ax.axhline(1.0 - ALPHA, color="#d62728", linestyle="--", linewidth=1.2, alpha=0.9)
        coverage_ax.set_ylim(*empirical_coverage_limits(model_frame["rolling_coverage"].to_numpy(dtype=float)))
        coverage_ax.set_ylabel("Rolling coverage", fontsize=11.5)
        width_ax.set_ylabel(width_label, fontsize=11.5)
        coverage_ax.set_title(MODEL_LABELS[model_name], fontsize=14, fontweight="bold")
        width_ax.set_title(MODEL_LABELS[model_name], fontsize=14, fontweight="bold")

        for ax in (coverage_ax, width_ax):
            ax.set_xlim(common_start, common_end)
            ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.75)
            ax.tick_params(axis="both", labelsize=10)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_color("#777777")
                spine.set_linewidth(0.8)

    for ax in axes[-1, :]:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_xlabel("Time", fontsize=12)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        ncol=4,
        frameon=False,
        fontsize=11.5,
    )
    fig.text(
        0.5,
        0.007,
        f"All rows use the common start {common_start:%Y-%m-%d %H:%M}. "
        "PID-expert is red; the dashed horizontal line is the 0.9 target.",
        ha="center",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0.02, 0.025, 0.99, 0.942), h_pad=1.4, w_pad=1.8)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{dataset}_rolling_trajectories.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"{dataset} common trajectory start: {common_start}")
    return png_path


def build_empirical_rolling_frame(dataset: str) -> pd.DataFrame:
    """Recompute rolling metrics from the raw series and refresh the cache."""

    cache_path = EMPIRICAL_RESULT_DIR / f"{dataset}_rolling_metrics.csv"
    EMPIRICAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if dataset == "energy":
        series = load_energy_series(EMPIRICAL_RAW_DATA_DIR / "energy_data_sum_by_date.csv")
        frame = rolling_metric_frame(dataset, series, ENERGY_CONFIG)
    else:
        series = load_bikeshare_period_series(
            EMPIRICAL_RAW_DATA_DIR / "capital_bikeshare_hourly_usage.csv",
            BIKE_ONE_YEAR_START,
            BIKE_ONE_YEAR_END,
        )
        config = replace(
            BIKESHARE_CONFIG,
            display_name=f"Bikeshare {BIKE_ONE_YEAR_START} to {BIKE_ONE_YEAR_END}",
            eval_burn_in=BIKE_ONE_YEAR_EVAL_BURN_IN,
        )
        frame = rolling_metric_frame(dataset, series, config)

    frame.to_csv(cache_path, index=False)
    return frame


def build_empirical_metric_figures() -> None:
    """Build the Energy line figure and Bikeshare boxplot used in the paper."""

    energy_frame = build_empirical_rolling_frame("energy")
    bike_frame = build_empirical_rolling_frame("bikeshare")

    energy_path = plot_rolling_trajectories(energy_frame, "energy", FIG_DIR)
    bike_path = plot_rolling_boxplots(bike_frame, "bikeshare", FIG_DIR)

    energy_frame.to_csv(DATA_DIR / "energy_rolling_metrics.csv", index=False)
    bike_frame.to_csv(DATA_DIR / "bikeshare_rolling_metrics.csv", index=False)
    print(f"built Energy rolling trajectories: {energy_path}")
    print(f"built Bikeshare rolling boxplots: {bike_path}")

def copy_empirical_table() -> None:

    src = ADVISOR_DIR / "results" / "empirical" / "empirical_all_methods.csv"
    dst = DATA_DIR / "empirical_all_methods.csv"
    shutil.copy2(src, dst)


def main() -> None:
    set_presentation_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_nonlinear_assets()
    build_nonlinear_scatter()
    build_gibbs_assets()
    copy_empirical_table()
    build_real_data_timeseries()
    build_empirical_metric_figures()
    print(f"presentation assets written under {PRESENTATION_ASSET_DIR}")


if __name__ == "__main__":
    main()




















