"""Run the interval-method comparison on Gibbs/DtACI DGPs."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import norm

from baselines import agaci, dtaci, dtaci_reference_params, pid_csat, original_pid
from experiment_utils import METHOD_ORDER, SCENARIOS, generate_mu, summarize_by_group, trailing_mean, write_csv
from pid_expert import pid_expert_aggregation, pid_expert_aggregation_variants


@dataclass(frozen=True)
class ExperimentConfig:

    T: int = 6000
    n_trials: int = 100
    alpha: float = 0.1
    proportional_window: int = 500
    aggregation_horizon: int = 500
    bq_warmup_length: int = 500
    adaptive_calibration_window: int = 500
    evaluation_window: int = 500
    evaluation_burn_in: int = 500
    seed: int = 1
    n_workers: int = 8
    output_dir: Path = Path(__file__).resolve().parent / "results" / "simulations"


CONFIG = ExperimentConfig()



def run_interval_methods(y: np.ndarray, config: ExperimentConfig) -> dict[str, np.ndarray]:
    """Run the six interval methods."""

    alpha = config.alpha
    scores = np.abs(y)
    q0 = float(norm.ppf(1.0 - alpha / 2.0))
    Csat = pid_csat(config.T)
    beta = np.clip(2.0 * norm.sf(scores), 1e-12, 1.0)

    expert = pid_expert_aggregation(
        scores,
        alpha=alpha,
        aggregation_horizon=config.aggregation_horizon,
        proportional_window=config.proportional_window,
        bq_warmup_length=config.bq_warmup_length,
        q0=q0,
        clip_q_min=0.0,
    )
    variant_qs = {
        name: result["q"]
        for name, result in pid_expert_aggregation_variants(expert, scores).items()
        if name != "PID-expert"
    }
    original = original_pid(
        scores,
        alpha=alpha,
        eta=0.1,
        KI=2.0,
        Csat=Csat,
        proportional_window=config.proportional_window,
        q0=q0,
        clip_q_min=0.0,
    )
    dtaci_eta, dtaci_sigma, _ = dtaci_reference_params(
        alpha,
        config.adaptive_calibration_window,
    )
    dtaci_result = dtaci(beta, alpha=alpha, eta=dtaci_eta, sigma=dtaci_sigma)
    agaci_result = agaci(beta, alpha=alpha)

    dtaci_q = norm.ppf(1.0 - np.clip(dtaci_result["alpha"], 1e-10, 1.0 - 1e-10) / 2.0)
    agaci_q = norm.ppf(1.0 - np.clip(agaci_result["alpha"], 1e-10, 1.0 - 1e-10) / 2.0)

    return {
        "Original PID": original["q"],
        "PID-expert": expert["q"],
        "DtACI": dtaci_q,
        "AgACI": agaci_q,
        **variant_qs,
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
    rolling_coverage = trailing_mean(coverage, config.evaluation_window)
    instant_coverage = norm.cdf(radius - mu) - norm.cdf(-radius - mu)
    instant_gap = np.abs(instant_coverage - (1.0 - config.alpha))
    rolling_start = min(
        config.evaluation_burn_in + config.evaluation_window - 1,
        y.size - 1,
    )
    eval_slice = slice(config.evaluation_burn_in, None)
    eval_y = np.asarray(y[eval_slice], dtype=float)
    naive_differences = np.abs(np.diff(eval_y))
    msis_scale = float(max(np.mean(naive_differences), 1e-12))
    excess = np.maximum(np.abs(eval_y) - radius[eval_slice], 0.0)
    interval_score = float(
        np.mean(widths[eval_slice] + (2.0 / config.alpha) * excess)
    )

    return {
        "experiment": "interval",
        "scenario": scenario,
        "trial": trial,
        "method": method,
        "coverage": float(np.mean(coverage[eval_slice])),
        "mean_width": float(np.mean(widths[eval_slice])),
        "median_width": float(np.median(widths[eval_slice])),
        "interval_score": interval_score,
        "msis": float(interval_score / msis_scale),
        "msis_scale": msis_scale,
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
        "rolling_coverage": trailing_mean(coverage, config.evaluation_window),
        "rolling_mean_width": trailing_mean(widths, config.evaluation_window),
        "instant_gap": instant_gap,
    }


def update_interval_moments(accumulator: dict[str, np.ndarray | int], series: dict[str, np.ndarray]) -> None:

    accumulator["n"] = int(accumulator["n"]) + 1
    for key, values in series.items():
        arr = np.asarray(values, dtype=float)
        accumulator[key] = np.asarray(accumulator[key], dtype=float) + arr
        accumulator[f"{key}_sq"] = np.asarray(accumulator[f"{key}_sq"], dtype=float) + arr * arr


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

    tasks: list[tuple[int, str, int, ExperimentConfig]] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for trial in range(config.n_trials):
            tasks.append((scenario_index, scenario, trial, config))

    completed_by_scenario = {scenario: 0 for scenario in SCENARIOS}

    def consume_result(
        result: tuple[str, list[dict[str, float | str | int]], dict[str, dict[str, np.ndarray]]]
    ) -> None:
        scenario, interval_part, _series_by_method = result
        interval_rows.extend(interval_part)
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
        [
            "coverage",
            "mean_width",
            "median_width",
            "interval_score",
            "msis",
            "msis_scale",
            "min_rolling_coverage",
            "mean_instant_gap",
        ],
    )

    interval_csv = write_csv(interval_summary, output_dir / "gibbs_interval_summary.csv")

    print(f"interval summary: {interval_csv}")

if __name__ == "__main__":
    run_all()















