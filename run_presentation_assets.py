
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
import numpy as np
import pandas as pd


ADVISOR_DIR = Path(__file__).resolve().parent
PRESENTATION_ASSET_DIR = ADVISOR_DIR / "results" / "presentation_assets"
FIG_DIR = PRESENTATION_ASSET_DIR / "figures"
DATA_DIR = PRESENTATION_ASSET_DIR / "data"

sys.path.insert(0, str(ADVISOR_DIR))

from experiment_utils import SCENARIOS, generate_mu, summarize_by_group, write_csv  # noqa: E402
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
    print(f"presentation assets written under {PRESENTATION_ASSET_DIR}")


if __name__ == "__main__":
    main()




















