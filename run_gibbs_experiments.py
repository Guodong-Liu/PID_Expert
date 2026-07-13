"""Run the four-method comparison on Gibbs/DtACI DGPs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

from baselines import agaci, dtaci, dtaci_reference_params, pid_csat, original_pid
from experiment_utils import SCENARIOS, generate_mu, summarize_by_group, trailing_mean, write_csv
from pid_expert import pid_expert_aggregation


METHOD_ORDER = ("Original PID", "PID-expert", "DtACI", "AgACI")
METHOD_COLORS = {
    "Original PID": "#1f77b4",
    "PID-expert": "#d62728",
    "DtACI": "#2ca02c",
    "AgACI": "#9467bd",
}


@dataclass(frozen=True)
class ExperimentConfig:

    T: int = 6000
    n_trials: int = 100
    alpha: float = 0.1
    rolling_window: int = 500
    eval_burn_in: int = 500
    seed: int = 1
    n_workers: int = 8
    output_dir: Path = Path(__file__).resolve().parent / "results" / "simulations"


CONFIG = ExperimentConfig()



def run_interval_methods(y: np.ndarray, config: ExperimentConfig) -> dict[str, np.ndarray]:
    """Run the four methods."""

    alpha = config.alpha
    scores = np.abs(y)
    q0 = float(norm.ppf(1.0 - alpha / 2.0))
    Csat = pid_csat(config.T)
    beta = np.clip(2.0 * norm.sf(scores), 1e-12, 1.0)

    original = original_pid(
        scores,
        alpha=alpha,
        eta=0.1,
        KI=2.0,
        Csat=Csat,
        window_length=config.rolling_window,
        q0=q0,
        clip_q_min=0.0,
    )
    expert = pid_expert_aggregation(
        scores,
        alpha=alpha,
        window_length=config.rolling_window,
        warmup_length=config.rolling_window,
        q0=q0,
        clip_q_min=0.0,
    )
    dtaci_eta, dtaci_sigma, _ = dtaci_reference_params(alpha, config.rolling_window)
    dtaci_result = dtaci(beta, alpha=alpha, eta=dtaci_eta, sigma=dtaci_sigma)
    agaci_result = agaci(beta, alpha=alpha)

    dtaci_q = norm.ppf(1.0 - np.clip(dtaci_result["alpha"], 1e-10, 1.0 - 1e-10) / 2.0)
    agaci_q = norm.ppf(1.0 - np.clip(agaci_result["alpha"], 1e-10, 1.0 - 1e-10) / 2.0)

    return {
        "Original PID": original["q"],
        "PID-expert": expert["q"],
        "DtACI": dtaci_q,
        "AgACI": agaci_q,
    }



def interval_metrics(
    scenario: str,
    trial: int,
    method: str,
    y: np.ndarray,
    mu: np.ndarray,
    q: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, float | str | int]:

    radius = np.maximum(q, 0.0)
    errors = (np.abs(y) > radius).astype(float)
    coverage = 1.0 - errors
    widths = 2.0 * radius
    rolling_coverage = trailing_mean(coverage, config.rolling_window)
    instant_coverage = norm.cdf(radius - mu) - norm.cdf(-radius - mu)
    instant_gap = np.abs(instant_coverage - (1.0 - config.alpha))
    rolling_start = min(config.eval_burn_in + config.rolling_window - 1, y.size - 1)
    eval_slice = slice(config.eval_burn_in, None)

    return {
        "experiment": "interval",
        "scenario": scenario,
        "trial": trial,
        "method": method,
        "coverage": float(np.mean(coverage[eval_slice])),
        "mean_width": float(np.mean(widths[eval_slice])),
        "median_width": float(np.median(widths[eval_slice])),
        "min_rolling_coverage": float(np.min(rolling_coverage[rolling_start:])),
        "mean_instant_gap": float(np.mean(instant_gap[eval_slice])),
    }



def local_smooth(values: np.ndarray, window: int = 50) -> np.ndarray:

    return trailing_mean(np.asarray(values, dtype=float), window)


def mean_and_se(sum_arr: np.ndarray, sq_sum_arr: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:

    mean = sum_arr / max(n, 1)
    var = np.maximum(sq_sum_arr / max(n, 1) - mean * mean, 0.0)
    return mean, np.sqrt(var / max(n, 1))


def new_interval_moments(T: int) -> dict[str, np.ndarray | int]:

    out: dict[str, np.ndarray | int] = {"n": 0}
    for key in ("rolling_coverage", "rolling_mean_width", "instant_gap"):
        out[key] = np.zeros(T, dtype=float)
        out[f"{key}_sq"] = np.zeros(T, dtype=float)
    return out


def interval_series(y: np.ndarray, mu: np.ndarray, q: np.ndarray, config: ExperimentConfig) -> dict[str, np.ndarray]:

    radius = np.maximum(np.asarray(q, dtype=float), 0.0)
    coverage = 1.0 - (np.abs(y) > radius).astype(float)
    widths = 2.0 * radius
    instant_coverage = norm.cdf(radius - mu) - norm.cdf(-radius - mu)
    instant_gap = np.abs(instant_coverage - (1.0 - config.alpha))
    return {
        "rolling_coverage": trailing_mean(coverage, config.rolling_window),
        "rolling_mean_width": trailing_mean(widths, config.rolling_window),
        "instant_gap": instant_gap,
    }


def update_interval_moments(accumulator: dict[str, np.ndarray | int], series: dict[str, np.ndarray]) -> None:

    accumulator["n"] = int(accumulator["n"]) + 1
    for key, values in series.items():
        arr = np.asarray(values, dtype=float)
        accumulator[key] = np.asarray(accumulator[key], dtype=float) + arr
        accumulator[f"{key}_sq"] = np.asarray(accumulator[f"{key}_sq"], dtype=float) + arr * arr


def plot_mu_trajectories(mu_by_scenario: dict[str, np.ndarray], output_path: Path) -> Path:

    scenarios = list(SCENARIOS)
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.4 * len(scenarios), 3.5), squeeze=False)
    for ax, scenario in zip(axes[0], scenarios):
        mu = mu_by_scenario[scenario]
        plotted = local_smooth(mu, 50) if scenario == "smooth" else mu
        ax.plot(np.arange(mu.size), plotted, color="#111827", linewidth=1.2)
        if scenario == "jump":
            for marker in (2000, 4000):
                if marker < mu.size:
                    ax.axvline(marker, color="gray", linestyle="--", linewidth=0.9)
        ax.set_title(scenario)
        ax.set_xlabel("Time")
        ax.grid(True, alpha=0.25)
    axes[0, 0].set_ylabel("mu_t")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_interval_scenario_lines(
    scenario: str,
    moments: dict[str, dict[str, np.ndarray | int]],
    config: ExperimentConfig,
    output_dir: Path,
) -> dict[str, Path]:

    paths: dict[str, Path] = {}
    T = config.T
    x = np.arange(T)
    start = min(max(config.eval_burn_in + config.rolling_window - 1, 0), T - 1)
    target = 1.0 - config.alpha
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11.5, 4.3))
    for method in METHOD_ORDER:
        n = int(moments[method]["n"])
        mean, se = mean_and_se(
            np.asarray(moments[method]["rolling_coverage"], dtype=float),
            np.asarray(moments[method]["rolling_coverage_sq"], dtype=float),
            n,
        )
        ax.plot(x[start:], mean[start:], color=METHOD_COLORS[method], linewidth=1.2, label=method)
        ax.fill_between(x[start:], mean[start:] - 1.96 * se[start:], mean[start:] + 1.96 * se[start:], color=METHOD_COLORS[method], alpha=0.12)
    ax.axhline(target, color="black", linestyle="--", linewidth=1.0)
    if scenario == "jump":
        for marker in (2000, 4000):
            if marker < T:
                ax.axvline(marker, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(f"Rolling coverage: {scenario}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Rolling coverage")
    ax.set_ylim(max(0.0, target - 0.25), min(1.02, target + 0.15))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = output_dir / f"rolling_coverage_{scenario}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["rolling_coverage"] = path

    fig, ax = plt.subplots(figsize=(11.5, 4.3))
    for method in METHOD_ORDER:
        n = int(moments[method]["n"])
        mean, se = mean_and_se(
            np.asarray(moments[method]["rolling_mean_width"], dtype=float),
            np.asarray(moments[method]["rolling_mean_width_sq"], dtype=float),
            n,
        )
        ax.plot(x[start:], mean[start:], color=METHOD_COLORS[method], linewidth=1.2, label=method)
        ax.fill_between(x[start:], mean[start:] - 1.96 * se[start:], mean[start:] + 1.96 * se[start:], color=METHOD_COLORS[method], alpha=0.12)
    if scenario == "jump":
        for marker in (2000, 4000):
            if marker < T:
                ax.axvline(marker, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(f"Rolling mean width: {scenario}")
    ax.set_xlabel("Time")
    ax.set_ylabel("Rolling mean width")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = output_dir / f"rolling_mean_width_{scenario}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["rolling_mean_width"] = path

    fig, ax = plt.subplots(figsize=(11.5, 4.3))
    for method in METHOD_ORDER:
        n = int(moments[method]["n"])
        mean, se = mean_and_se(
            np.asarray(moments[method]["instant_gap"], dtype=float),
            np.asarray(moments[method]["instant_gap_sq"], dtype=float),
            n,
        )
        mean = local_smooth(mean, 50)
        se = local_smooth(se, 50)
        ax.plot(x[config.eval_burn_in:], mean[config.eval_burn_in:], color=METHOD_COLORS[method], linewidth=1.2, label=method)
        ax.fill_between(
            x[config.eval_burn_in:],
            mean[config.eval_burn_in:] - 1.96 * se[config.eval_burn_in:],
            mean[config.eval_burn_in:] + 1.96 * se[config.eval_burn_in:],
            color=METHOD_COLORS[method],
            alpha=0.12,
        )
    if scenario == "jump":
        for marker in (2000, 4000):
            if marker < T:
                ax.axvline(marker, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title(f"Instant coverage gap: {scenario}")
    ax.set_xlabel("Time")
    ax.set_ylabel("|coverage_t - 0.9|")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = output_dir / f"instant_coverage_gap_{scenario}.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["instant_coverage_gap"] = path
    return paths


def plot_summary(summary_rows: list[dict[str, float | str | int]], output_path: Path, experiment: str) -> Path:

    metrics = ("coverage_mean", "mean_width_mean", "mean_instant_gap_mean")
    titles = ("Coverage", "Mean width", "Instant gap")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    x = np.arange(len(SCENARIOS))
    width = 0.18
    offsets = {
        "Original PID": -1.5 * width,
        "PID-expert": -0.5 * width,
        "DtACI": 0.5 * width,
        "AgACI": 1.5 * width,
    }

    for ax, metric, title in zip(axes, metrics, titles):
        for method in METHOD_ORDER:
            values = []
            for scenario in SCENARIOS:
                row = next(
                    item
                    for item in summary_rows
                    if item["scenario"] == scenario and item["method"] == method
                )
                values.append(float(row[metric]))
            ax.bar(x + offsets[method], values, width=width, color=METHOD_COLORS[method], label=method)
        if metric == "coverage_mean":
            ax.axhline(0.9, color="black", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(SCENARIOS, rotation=20)
        ax.grid(True, axis="y", alpha=0.25)

    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _run_one_trial(
    task: tuple[int, str, int, ExperimentConfig],
) -> tuple[str, list[dict[str, float | str | int]], dict[str, dict[str, np.ndarray]]]:

    scenario_index, scenario, trial, config = task
    mu_rng = np.random.default_rng(config.seed + 10000 * scenario_index)
    mu = generate_mu(scenario, config.T, mu_rng)
    trial_rng = np.random.default_rng(config.seed + 100000 * scenario_index + trial)
    y = trial_rng.normal(loc=mu, scale=1.0, size=config.T)

    interval_qs = run_interval_methods(y, config)
    interval_rows: list[dict[str, float | str | int]] = []
    interval_series_by_method: dict[str, dict[str, np.ndarray]] = {}
    for method in METHOD_ORDER:
        q = interval_qs[method]
        interval_rows.append(interval_metrics(scenario, trial, method, y, mu, q, config))
        interval_series_by_method[method] = interval_series(y, mu, q, config)

    return scenario, interval_rows, interval_series_by_method


def run_all(config: ExperimentConfig = CONFIG) -> None:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    interval_rows: list[dict[str, float | str | int]] = []
    mu_by_scenario: dict[str, np.ndarray] = {}
    interval_moments: dict[str, dict[str, dict[str, np.ndarray | int]]] = {}

    tasks: list[tuple[int, str, int, ExperimentConfig]] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        mu_rng = np.random.default_rng(config.seed + 10000 * scenario_index)
        mu_by_scenario[scenario] = generate_mu(scenario, config.T, mu_rng)
        interval_moments[scenario] = {method: new_interval_moments(config.T) for method in METHOD_ORDER}
        for trial in range(config.n_trials):
            tasks.append((scenario_index, scenario, trial, config))

    completed_by_scenario = {scenario: 0 for scenario in SCENARIOS}

    def consume_result(
        result: tuple[str, list[dict[str, float | str | int]], dict[str, dict[str, np.ndarray]]]
    ) -> None:
        scenario, interval_part, series_by_method = result
        interval_rows.extend(interval_part)
        for method, series in series_by_method.items():
            update_interval_moments(interval_moments[scenario][method], series)
        completed_by_scenario[scenario] += 1
        if completed_by_scenario[scenario] == config.n_trials:
            print(f"finished {scenario}: trials={config.n_trials}", flush=True)

    def run_serial_trials() -> None:
        for task in tasks:
            consume_result(_run_one_trial(task))

    n_workers = max(1, int(config.n_workers))
    if n_workers == 1 or len(tasks) <= 1:
        print("running Gibbs trials serially", flush=True)
        run_serial_trials()
    else:
        max_workers = min(n_workers, len(tasks))
        print(f"running Gibbs trials in parallel: workers={max_workers}, tasks={len(tasks)}", flush=True)
        executor = ProcessPoolExecutor(max_workers=max_workers)
        with executor:
            futures = [executor.submit(_run_one_trial, task) for task in tasks]
            for future in futures:
                consume_result(future.result())

    interval_summary = summarize_by_group(
        interval_rows,
        ["coverage", "mean_width", "median_width", "min_rolling_coverage", "mean_instant_gap"],
    )

    interval_csv = write_csv(interval_summary, output_dir / "gibbs_interval_summary.csv")
    plot_summary(interval_summary, output_dir / "gibbs_interval_summary.png", "interval")

    interval_line_dir = output_dir / "gibbs_dgp_interval_methods"
    plot_mu_trajectories(mu_by_scenario, interval_line_dir / "mu_trajectories.png")
    for scenario in SCENARIOS:
        plot_interval_scenario_lines(scenario, interval_moments[scenario], config, interval_line_dir)

    print(f"interval summary: {interval_csv}")

if __name__ == "__main__":
    run_all()















